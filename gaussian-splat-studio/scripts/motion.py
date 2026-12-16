"""Kinematic 3D Gaussian motion. Pivots and axes use rest-world coordinates."""

from dataclasses import dataclass
import math
import numpy as np
from scipy.spatial.transform import Rotation
import torch
from splats import Cloud


@dataclass
class Joint:
    pivot: tuple
    axis: tuple
    parent: int = 0  # 0 is an implicit, stationary world joint
    swing: float = 0.0  # degrees
    cycles: int = 1
    phase: float = 0.0  # radians
    turns: int = 0
    travel: tuple = (0.0, 0.0, 0.0)  # translation amplitude
    bias: float = 0.0
    rest_at_zero: bool = False

    def matrix(self, phase):
        if not float(self.cycles).is_integer() or not float(self.turns).is_integer():
            raise ValueError("Each loop needs whole cycles and turns")
        u = np.asarray(self.axis, float)
        if np.linalg.norm(u) < 1.0e-7:
            raise ValueError("A joint axis must be nonzero")
        t = 2 * math.pi * (phase % 1.0)
        k = math.sin(t * self.cycles + self.phase)
        if self.rest_at_zero:
            k -= math.sin(self.phase)
        angle = t * self.turns + math.radians(self.bias + self.swing * k)
        R = Rotation.from_rotvec(angle * u / np.linalg.norm(u)).as_matrix()
        M = np.eye(4)
        M[:3, :3] = R
        M[:3, 3] = self.pivot - R @ self.pivot + np.asarray(self.travel) * k
        return M


def transforms(joints, phase):
    world = [np.eye(4)]
    for j in joints:
        if j.parent < 0 or j.parent >= len(world):
            raise ValueError("Parents must precede their children")
        world.append(world[j.parent] @ j.matrix(phase))
    return torch.as_tensor(np.stack(world), dtype=torch.float32)


def affine_pose(cloud, A, b):
    """Push-forward of an entire Gaussian. A may be a shear, not just a rotation."""
    A = torch.as_tensor(A, dtype=cloud.xyz.dtype)
    b = torch.as_tensor(b, dtype=cloud.xyz.dtype)
    return (A @ cloud.xyz.unsqueeze(-1)).squeeze(-1) + b, A @ cloud.factors()


def skin(cloud, matrices, ids, weights=None):
    """ids[i,j] selects the jth influence on Gaussian i. Weights are frozen
    over each ellipsoid. For a truly continuous warp use its full Jacobian.
    """
    ids = torch.as_tensor(ids, dtype=torch.long).reshape(len(cloud), -1)
    M = torch.as_tensor(matrices, dtype=cloud.xyz.dtype)
    if ids.min() < 0 or ids.max() >= len(M) or M.shape[1:] not in ((4, 4), (3, 4)):
        raise ValueError("Invalid joint table or index")
    if weights is None:
        if ids.shape[1] != 1:
            raise ValueError("Supply normalized weights for more than one joint")
        blend = M[ids[:, 0], :3, :]
    else:
        w = torch.as_tensor(weights, dtype=M.dtype).reshape(ids.shape)
        if (w < 0).any() or not torch.allclose(w.sum(1), torch.ones_like(w[:, 0]), atol=1.0e-5):
            raise ValueError("Skin weights must be nonnegative and sum to one")
        blend = (M[ids, :, :][:, :, :3] * w[..., None, None]).sum(1)
    return affine_pose(cloud, blend[:, :, :3], blend[:, :, 3])


@torch.no_grad()
def snapshot(cloud, pose):
    """Factor the posed covariance back to a rotation + log radii for PLY.
    SH colours remain in the same world-direction convention as render().
    """
    xyz, factors = pose
    U, S, _ = np.linalg.svd(factors.detach().numpy().astype(float))
    U[:, :, 2] *= np.where(np.linalg.det(U) < 0, -1.0, 1.0)[:, None]
    q = np.roll(Rotation.from_matrix(U).as_quat(), 1, axis=1)
    return Cloud(
        xyz.clone(),
        np.log(S.clip(1e-9)).astype("f"),
        q.astype("f"),
        cloud.alpha.clone(),
        cloud.sh.clone(),
    )
