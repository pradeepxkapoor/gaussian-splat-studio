"""Independent finite-difference, pinhole and compositing checks. No downloads."""

# ruff: noqa: E402
from pathlib import Path
import os
import json
import tempfile
from runtime import configure

configure()
import numpy as np
from scipy.spatial.transform import Rotation
import torch
from splats import Cloud, Camera, render, project
from plyio import write_ply, read_ply


def run():
    torch.set_num_threads(3)
    torch.manual_seed(6)
    c = Camera(53, 45, 49, 46, 26.15, 22.6, np.eye(4).tolist())
    x = np.array([0.23, -0.19, 2.1])
    R = Rotation.from_rotvec([0.59, 0.8, 1.4])
    s = np.array([0.2, 0.068, 0.149])
    q = np.roll(R.as_quat(), 1)

    # The oracle uses SciPy for orientation and a numerical derivative of
    # exact division at the centre, outside the renderer.
    def pin(p):
        return p[:2] / p[2] * [49, 46] + [26.15, 22.6]

    J = np.stack([(pin(x + h) - pin(x - h)) / 2e-6 for h in np.eye(3) * 1e-6], axis=1)
    L = R.as_matrix() @ np.diag(s)
    cov = (J @ L) @ (J @ L).T + 0.3 * np.eye(2)
    cloud = Cloud(x[None], np.log(s)[None], q[None], [[0.0]], np.zeros((1, 1, 3))).double()
    yx = np.indices((c.height, c.width))[::-1].transpose(1, 2, 0) + 0.5 - pin(x)
    ref = 0.25 * np.exp(-0.5 * np.einsum("...i,ij,...j->...", yx, np.linalg.inv(cov), yx))
    img = render(cloud, c, cutoff=1.0e-13, stop=0.0)[:, :, 0]
    projected = project(cloud, c)[0][0].detach().numpy()
    err = float(np.abs(img.detach().numpy() - ref).max())
    assert err < 2e-9
    # Two samples, both at the exact centre of a pixel, farther one stored first.
    view = Camera(31, 31, 24, 24, 15.5, 15.5, np.eye(4).tolist())
    pair = Cloud.rgb([[0, 0, 2], [0, 0, 1]], 0.15, [[0, 0, 1], [1, 0, 0]], [[0.7], [0.4]])
    centre = render(pair, view, (0.2, 0.3, 0.4))[15, 15].detach().numpy()
    truth = np.array([0.4, 0, 0.6 * 0.7]) + 0.6 * 0.3 * np.array([0.2, 0.3, 0.4])
    over = float(abs(centre - truth).max())
    assert over < 1e-6
    # Differentiate all parameters through three overlapping marks.
    p = Cloud.rgb(
        [[0, 0, 1.3], [0.12, -0.06, 1.55], [-0.21, 0.12, 1.76]],
        [0.12, 0.16, 0.08],
        [[0.55, 0.4, 0.62], [0.45, 0.7, 0.48], [0.33, 0.4, 0.69]],
        0.5,
        q,
        degree=1,
    ).double()
    with torch.no_grad():
        p.sh[:, 1:] = torch.randn_like(p.sh[:, 1:]) * 0.04
    weight = torch.randn(view.height, view.width, 3, dtype=torch.float64)

    def score():
        return (render(p, view, (0.04, 0.09, 0.02), cutoff=1e-13, stop=0.0) * weight).sum()

    score().backward()
    errors = {}
    with torch.no_grad():
        for key, param in p.named_parameters():
            g = param.grad.ravel()
            assert torch.isfinite(g).all() and g.norm() > 1e-6
            diff = []
            for i in range(param.numel()):
                z = param.view(-1)
                t = z[i].item()
                z[i] = t + 1.0e-6
                upper = float(score())
                z[i] = t - 1.0e-6
                lower = float(score())
                z[i] = t
                diff.append(abs((upper - lower) / 2.0e-6 - g[i].item()))
            errors[key] = max(diff)
            assert max(diff) < 2.0e-5, (key, max(diff))
    with tempfile.TemporaryDirectory(dir=os.environ.get("GS_WORKDIR", ".")) as tmp:
        dest = Path(tmp) / "roundtrip.ply"
        write_ply(dest, p.float())
        reloaded = read_ply(dest)
        ply = float((render(reloaded, view) - render(p, view)).abs().max().detach())
        assert ply < 2e-6
    return dict(
        footprint_max_abs=err,
        analytic_covariance=cov.tolist(),
        analytic_uv=pin(x).tolist(),
        footprint_conic=projected[2:5].tolist(),
        over_max_abs=over,
        centre_rgb=centre.tolist(),
        derivatives_checked=sum(x.numel() for x in p.parameters()),
        gradient_max_abs=errors,
        ply_max_abs=ply,
    )


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
