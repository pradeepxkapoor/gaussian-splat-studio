"""Strict, uncompressed binary little-endian INRIA 3DGS PLY reader and writer.
SH rest is channel-major. Scales are logs, opacity is a logit, rot_0 is w.
"""

from pathlib import Path
import numpy as np
import torch
from splats import Cloud


def names(degree):
    return (
        ["x", "y", "z", "nx", "ny", "nz"]
        + ["f_dc_" + str(i) for i in range(3)]
        + ["f_rest_" + str(i) for i in range(3 * ((degree + 1) ** 2 - 1))]
        + ["opacity"]
        + ["scale_" + str(i) for i in range(3)]
        + ["rot_" + str(i) for i in range(4)]
    )


@torch.no_grad()
def write_ply(path, cloud):
    dest = Path(path)
    dest.parent.mkdir(exist_ok=True, parents=True)
    columns = names(cloud.degree)
    lines = ["ply", "format binary_little_endian 1.0", "element vertex " + str(len(cloud))]
    lines += ["property float " + name for name in columns] + ["end_header", ""]
    for p in cloud.parameters():
        if not torch.isfinite(p).all():
            raise ValueError("Nonfinite Gaussian parameters")
    if torch.any(cloud.rot.norm(dim=1) < 1e-10):
        raise ValueError("Degenerate rotation")
    with dest.open("wb") as f:
        f.write("\n".join(lines).encode("ascii"))
        for start in range(0, len(cloud), 65536):
            s = slice(start, start + 65536)
            sh = cloud.sh[s]
            a = torch.cat(
                [
                    cloud.xyz[s],
                    torch.zeros_like(cloud.xyz[s]),
                    sh[:, 0],
                    sh[:, 1:].transpose(1, 2).flatten(1),
                    cloud.alpha[s],
                    cloud.log_s[s],
                    torch.nn.functional.normalize(cloud.rot[s], dim=1),
                ],
                1,
            )
            f.write(a.detach().cpu().numpy().astype("<f4", copy=False).tobytes())


def read_ply(path):
    path = Path(path)
    columns = []
    count = None
    with path.open("rb") as f:
        if (
            f.readline(64).strip() != b"ply"
            or f.readline(96).strip() != b"format binary_little_endian 1.0"
        ):
            raise ValueError("Expected binary little-endian Gaussian PLY 1.0")
        while True:
            parts = f.readline(1024).decode("ascii").strip().split()
            if not parts or f.tell() > 65536:
                raise ValueError("Missing end_header")
            if parts[0] in ("comment", "obj_info"):
                continue
            if parts == ["end_header"]:
                break
            if parts[:2] == ["element", "vertex"] and count is None:
                count = int(parts[2])
            elif len(parts) == 3 and parts[0] == "property" and parts[1] in ("float", "float32"):
                columns.append(parts[2])
            else:
                raise ValueError("Expected one float32 vertex element, no meshes or compression")
        degree = next(
            (
                k
                for k in range(4)
                if set(names(k)) <= set(columns)
                and sum(x.startswith("f_rest_") for x in columns) == 3 * ((k + 1) ** 2 - 1)
            ),
            None,
        )
        if degree is None or len(set(columns)) != len(columns) or not count or count < 0:
            raise ValueError("Missing 3DGS fields or unsupported SH degree")
        size = count * len(columns) * 4
        if path.stat().st_size != f.tell() + size:
            raise ValueError("PLY payload length mismatch")
        a = np.fromfile(f, dtype="<f4", count=count * len(columns)).reshape(count, -1)

    def grab(prefix, n):
        return a[:, [columns.index(prefix + str(i)) for i in range(n)]]

    xyz = a[:, [columns.index(x) for x in "xyz"]]
    sh = np.concatenate(
        [
            grab("f_dc_", 3)[:, None],
            grab("f_rest_", 3 * ((degree + 1) ** 2 - 1)).reshape(count, 3, -1).transpose(0, 2, 1),
        ],
        1,
    )
    return Cloud(xyz, grab("scale_", 3), grab("rot_", 4), a[:, columns.index("opacity")], sh)
