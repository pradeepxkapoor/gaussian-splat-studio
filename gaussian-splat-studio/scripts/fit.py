"""Small-scene full-image fitting on CPU. Only the train split updates weights."""

from pathlib import Path
import json
import math
import time
import numpy as np
import torch
from torch.nn import functional as F
from splats import Cloud, rotation, render, save_image
from plyio import write_ply


def ssim_map(x, y):
    """11-pixel, sigma 1.5, valid Gaussian windows, unit-range RGB."""
    if min(x.shape[:2]) < 11:
        raise ValueError("Need at least 11 pixels along each dimension")
    d = torch.arange(-5, 6, dtype=x.dtype)
    filt = torch.softmax(-0.5 * (d / 1.5).square(), 0)
    a = torch.cat([x, y, x * x, y * y, x * y], -1).permute(2, 0, 1)[None]
    f = filt.view(1, 1, 1, -1).expand(15, 1, 1, -1).contiguous()
    b = F.conv2d(F.conv2d(a, f, groups=15), f.transpose(2, 3), groups=15)
    u, v, xx, yy, xy = b[0].permute(1, 2, 0).chunk(5, dim=2)
    vu = (xx - u * u).clamp_min(0)
    vv = (yy - v * v).clamp_min(0)
    return (
        (2 * u * v + 0.01**2)
        * (2 * (xy - u * v) + 0.03**2)
        / ((u * u + v * v + 0.01**2) * (vu + vv + 0.03**2))
    )


def photo_loss(img, target, weight=None):
    a = (img - target).abs()
    b = 1 - ssim_map(img, target)
    if weight is None:
        return 0.8 * a.mean() + 0.2 * b.mean()
    # Invisible pixels in an uncertain reprojected view have no gradient.
    # Use the least reliable input pixel for each SSIM window.
    w = -F.max_pool2d(-weight.permute(2, 0, 1), 11, stride=1).permute(1, 2, 0)
    return 0.8 * (a * weight).sum() / (weight.sum() * 3).clamp_min(1) + 0.2 * (b * w).sum() / (
        w.sum() * 3
    ).clamp_min(1)


class Population:
    """Adam moments per field and statistics for split, clone and pruning."""

    def __init__(self, cloud):
        self.c = cloud
        self.m = {k: torch.zeros_like(p) for k, p in cloud.named_parameters()}
        self.v = {k: torch.zeros_like(p) for k, p in cloud.named_parameters()}
        self.size = max(1.0e-6, float(cloud.log_s.detach().exp().median()))
        self.origin = cloud.xyz.detach().clone()
        self.reset_stats()

    def reset_stats(self):
        self.score = torch.zeros(len(self.c))
        self.hits = torch.zeros_like(self.score)

    @torch.no_grad()
    def observe(self, packed):
        g = packed.grad
        xy = g[:, :2].square().sum(1).sqrt()
        colour = g[:, 6:].abs().sum(1)
        self.score += xy + 0.06 * colour
        self.hits += (xy + colour) > 1.0e-12

    @torch.no_grad()
    def step(self, num, total, strength=1.0):
        ratio = num / total
        smooth = 0.15 + 0.85 * (0.5 + 0.5 * math.cos(math.pi * ratio))
        # Scale the position step with scene units rather than assuming metres.
        rates = {
            "xyz": self.size * 0.115 * (0.065**ratio),
            "log_s": 0.019 * smooth,
            "alpha": 0.048 * smooth,
            "rot": 0.010 * smooth,
            "sh": 0.023 * smooth,
        }
        for key, param in self.c.named_parameters():
            g = param.grad
            if g is None or not torch.isfinite(g).all():
                raise FloatingPointError("Missing or invalid gradient " + key)
            a, b = self.m[key], self.v[key]
            a.mul_(0.9).add_(g, alpha=0.1)
            b.mul_(0.999).addcmul_(g, g, value=0.001)
            scale = strength * rates[key] * math.sqrt(1 - 0.999**num) / (1 - 0.9**num)
            step = a / (b.sqrt() + 1e-12)
            if key == "sh":
                step[:, 1:] *= 0.11
            param.add_(step, alpha=-scale)
            param.grad = None
        self.c.rot.copy_(F.normalize(self.c.rot, dim=1))
        self.c.log_s.clamp_(math.log(self.size * 0.046), math.log(self.size * 8))
        self.c.alpha.clamp_(-9.0, 6.0)
        self.c.sh[:, 0].clamp_(-1.78, 2.5)

    @torch.no_grad()
    def refine(self, budget, prune=0.055, remove_invisible=True):
        c = self.c
        alive = c.alpha[:, 0].sigmoid() >= prune
        if remove_invisible:
            alive &= self.hits > 0
        if alive.sum() < min(12, len(c)):
            raise ValueError("Too few visible Gaussians. Check camera units, axes and scale.")
        merit = self.score / self.hits.clamp_min(1).sqrt()
        candidates = torch.where(alive & (merit > 0))[0]
        n = max(0, min(len(candidates), int(budget - alive.sum())))
        choice = candidates[merit[candidates].topk(n).indices]
        broad = c.log_s[choice].exp().amax(1) > self.size * 0.98
        keep = alive.clone()
        keep[choice] = False
        index = torch.cat([torch.where(keep)[0], choice, choice])
        count = int(keep.sum())
        data = {k: p[index].clone() for k, p in c.named_parameters()}
        if n:
            axes = rotation(c.rot[choice])
            sizes = c.log_s[choice].exp()
            axis = sizes.argmax(1)
            span = sizes.amax(1)
            basis = axes[torch.arange(n), :, axis]
            # Large marks split across their longest axis. Small ones retain
            # their size and gain one slightly offset, independently fit copy.
            off = torch.where(broad, 0.55, 0.12)
            shrink = torch.where(broad, 0.68, 1.0)
            delta = basis * (span * off)[:, None]
            for j, sign in enumerate([-1, 1]):
                rows = torch.arange(n) + count + j * n
                data["xyz"][rows] += sign * delta
                data["log_s"][rows, axis] += shrink.log()
                # Approximate peak-preserving opacity for the two children.
                alpha = c.alpha[choice, 0].sigmoid()
                new = (1 - torch.sqrt(1 - alpha)) * torch.exp(0.5 * (off / shrink).square())
                data["alpha"][rows, 0] = torch.logit(new.clamp(0.02, 0.97))
        for slots in (self.m, self.v):
            for k, a in slots.items():
                slots[k] = a[index].contiguous()
                slots[k][count:] = 0.0
        self.origin = self.origin[index]
        self.c = Cloud(**data)
        self.reset_stats()
        return dict(
            before=len(c),
            pruned=int((~alive).sum()),
            split=int(broad.sum()),
            cloned=n - int(broad.sum()),
            after=len(self.c),
        )


@torch.no_grad()
def quality(c, views, bg, output=None, **opts):
    results = []
    for k, v in enumerate(views):
        im = render(c, v.cam, bg, **opts).clamp(0, 1)
        mse = float((im - v.rgb).square().mean())
        results.append([-10 * math.log10(max(1e-14, mse)), float(ssim_map(im, v.rgb).mean())])
        if k == len(views) // 2 and output:
            save_image(output, im)
    return np.mean(results, axis=0).tolist()


def fit(
    c,
    views,
    bg,
    out,
    *,
    steps=500,
    limit=None,
    seed=37,
    validation=None,
    interval=100,
    strength=1.0,
    anchor=0.0,
    blur=0.3,
    refine=True,
    progressive=True,
):
    if not views or steps < 1 or interval < 1:
        raise ValueError("Nonempty training split and positive steps required")
    limit = len(c) * 2 if limit is None else limit
    if limit < len(c):
        raise ValueError("Limit below initial count")
    if not all(0 < q.quality <= 1 for q in views):
        raise ValueError("Invalid training weights")
    rng = np.random.default_rng(seed)
    state = Population(c)
    start_n = len(c)
    dest = Path(out)
    dest.mkdir(exist_ok=True, parents=True)
    write_ply(dest / "before.ply", c)
    log = dict(
        steps=steps,
        initial=start_n,
        limit=limit,
        seed=seed,
        blur=blur,
        train=[v.name for v in views],
        validation=[v.name for v in validation or []],
        refine=[],
        progress=[],
    )
    if validation:
        log["initial_quality"] = quality(c, validation, bg, dest / "before.png", blur=blur)
        print("initial validation", log["initial_quality"], flush=True)
    first = max(1, int(steps * 0.12), len(views))
    events = sorted(
        {int(i) for i in np.linspace(first, int(0.70 * steps), 7) if first <= i < steps}
    )
    if not refine or steps < 32 or first > 0.7 * steps:
        events = []
    option = dict(blur=blur)
    small = [v.resized(0.5) for v in views] if progressive and steps >= 150 else None
    order = []
    batch = []
    tick = time.perf_counter()
    seconds = 0.0
    for i in range(1, steps + 1):
        if not order:
            order = rng.permutation(len(views)).tolist()
        frac = i / steps
        v = (small if small and frac < 0.10 else views)[order.pop()]
        active = 0 if frac < 0.085 else (1 if frac < 0.26 else state.c.degree)
        img, proj = render(state.c, v.cam, bg, trace=True, degree=active, **option)
        loss = v.quality * photo_loss(img, v.rgb, v.weight)
        if anchor:
            loss = loss + anchor * ((state.c.xyz - state.origin) / state.size).square().mean()
        if state.c.degree > 0:
            loss = loss + 1e-4 * state.c.sh[:, 1:].square().mean()
        loss.backward()
        state.observe(proj)
        state.step(i, steps, strength)
        batch.append(float(loss.detach()))
        if i in events:
            percent = (events.index(i) + 1) / len(events)
            budget = round(start_n * (limit / start_n) ** percent)
            rec = state.refine(
                budget,
                remove_invisible=i == events[0] or i - events[events.index(i) - 1] >= len(views),
            )
            log["refine"].append(dict(step=i, **rec))
        if i % interval == 0 or i == steps or i == 1:
            seconds += time.perf_counter() - tick
            report = dict(
                step=i,
                n=len(state.c),
                seconds=round(seconds, 3),
                avg_loss=round(float(np.mean(batch)), 8),
            )
            if validation and i > 1:
                report["val_psnr"], report["val_ssim"] = quality(
                    state.c, validation, bg, dest / "preview.png", **option
                )
            log["progress"].append(report)
            print(json.dumps(report), flush=True)
            (dest / "fit.json").write_text(json.dumps(log, indent=2) + "\n", encoding="utf8")
            batch.clear()
            tick = time.perf_counter()
    log["fit_seconds"] = seconds
    log["final"] = len(state.c)
    write_ply(dest / "after.ply", state.c)
    (dest / "fit.json").write_text(json.dumps(log, indent=2) + "\n", encoding="utf8")
    return state.c, log
