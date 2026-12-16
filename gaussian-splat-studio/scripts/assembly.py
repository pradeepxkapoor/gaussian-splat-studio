"""Compose Gaussian clouds, preserve provenance and rebase joint indices atomically."""

from dataclasses import replace
import numpy as np
import torch
from splats import Cloud
from motion import Joint


def subset(cloud, index):
    return Cloud(**{key: getattr(cloud, key)[index] for key in Cloud.names})


def check_rig(rig, count):
    joints, ids, weights = rig
    raw = np.asarray(ids)
    if (
        raw.ndim not in (1, 2)
        or len(raw) != count
        or raw.size == 0
        or not np.issubdtype(raw.dtype, np.integer)
    ):
        raise ValueError("Need one integer binding row per Gaussian")
    ids = raw.reshape(count, -1)
    if ids.min() < 0 or ids.max() > len(joints):
        raise ValueError("Out-of-range joint")
    if weights is None and ids.shape[1] != 1:
        raise ValueError("Blended bindings require weights")
    w = (
        np.ones_like(ids, dtype="f")
        if weights is None
        else np.asarray(weights, dtype="f").reshape(count, -1)
    )
    if (
        w.shape != ids.shape
        or np.any(w < 0)
        or not np.isfinite(w).all()
        or not np.allclose(w.sum(1), 1, atol=1e-5)
    ):
        raise ValueError("Need normalized, nonnegative weights")
    for i, j in enumerate(joints):
        if not 0 <= j.parent <= i:
            raise ValueError("Parents must precede children")
        if not np.isfinite(j.matrix(0.127)).all():
            raise ValueError("Nonfinite joint")
    return ids, w


class Assembly:
    """All added rig IDs are local. World 0 stays fixed. bind refers to the combined table."""

    def __init__(self):
        self.joints = []
        self.blocks = []
        self.parts = []
        self.count = 0

    def joint(self, pivot, axis, **settings):
        self.joints.append(
            Joint(tuple(float(x) for x in pivot), tuple(float(x) for x in axis), **settings)
        )
        return len(self.joints)

    def add(self, cloud, *, name, rig=None, bind=0, kind=0, pixels=-1):
        n = len(cloud)
        if self.blocks and self.blocks[0][0].degree != cloud.degree:
            raise ValueError("Use matching SH degrees for composition")
        new = []
        if rig is not None:
            ids, weights = check_rig(rig, n)
            offset = len(self.joints)
            ids = np.where(ids == 0, 0, ids + offset)
            new = [replace(j, parent=j.parent + offset if j.parent else 0) for j in rig[0]]
        else:
            a, b, t = bind if isinstance(bind, tuple) else (bind, 0, 0.0)

            def col(v):
                return np.broadcast_to(np.asarray(v), (n,))

            ids = np.stack([col(a), col(b)], 1)
            weights = np.stack([1 - col(t), col(t)], 1)
            ids, weights = check_rig((self.joints, ids, weights), n)
        label = np.broadcast_to(np.asarray(kind), (n,)).astype("u1")
        px = np.broadcast_to(np.asarray(pixels), (n,)).astype("i")
        entry = dict(name=str(name), start=self.count, end=self.count + n)
        self.blocks.append((cloud, ids.astype("i"), weights.astype("f"), label, px))
        self.joints += new
        self.parts.append(entry)
        self.count += n
        return entry

    @torch.no_grad()
    def finish(self):
        if not self.blocks:
            raise ValueError("Empty scene")
        width = max(block[1].shape[1] for block in self.blocks)

        def matrix(k):
            return np.concatenate(
                [np.pad(b[k], ((0, 0), (0, width - b[k].shape[1]))) for b in self.blocks]
            )

        c = Cloud(
            **{key: torch.cat([getattr(b[0], key) for b in self.blocks]) for key in Cloud.names}
        )
        ids, w = matrix(1), matrix(2)
        meta = dict(
            part=np.concatenate([np.full(len(b[0]), i, "i") for i, b in enumerate(self.blocks)]),
            kind=np.concatenate([b[3] for b in self.blocks]),
            pixel=np.concatenate([b[4] for b in self.blocks]),
        )
        return c, (self.joints, torch.from_numpy(ids).long(), torch.from_numpy(w)), meta
