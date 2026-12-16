"""Looping camera, optional portable joint table and streaming H.264 delivery."""

from dataclasses import asdict, replace
import json
import math
import os
from pathlib import Path
import subprocess
import tempfile
import numpy as np
from scipy.spatial.transform import Rotation
import torch
from motion import Joint, transforms, skin
from splats import Camera, render, pixels
from runtime import encoder as ffmpeg


def save_camera(path, cam, bg, *, target=(0.0, 0.0, 0.0), up=(0.0, 1.0, 0.0), blur=0.3, arc=20.0):
    data = dict(
        **asdict(cam), background=list(bg), target=list(target), up=list(up), blur=blur, arc=arc
    )
    Path(path).write_text(json.dumps(data, indent=2) + "\n", encoding="utf8")


def read_camera(path):
    config = json.loads(Path(path).read_text(encoding="utf8"))
    return Camera.from_dict(config), config


def orbit(cam, phase, *, target=(0, 0, 0), up=(0, 1, 0), arc=None, tilt=0.0):
    """Rigidly turn the calibrated camera about target. arc=None is one full turn.
    arc in degrees gives a gentle left/right sweep of ±arc. No duplicated endpoint.
    """
    t = 2 * math.pi * (phase % 1.0)
    yaw = t if arc is None else math.radians(arc) * math.sin(t)
    pitch = math.radians(tilt) * math.sin(2 * t)
    return turn(cam, yaw, pitch, target, up)


def turn(cam, yaw, pitch=0.0, target=(0, 0, 0), up=(0, 1, 0)):
    """Relative yaw and pitch in radians, applied to the initial camera frame."""
    m = np.asarray(cam.world_to_camera, dtype=float)
    R = m[:3, :3]
    eye = -R.T @ m[:3, 3]
    a = np.asarray(up, dtype=float)
    target = np.asarray(target, dtype=float)
    if np.linalg.norm(a) < 1e-9:
        raise ValueError("Camera up is zero")
    Q = (
        Rotation.from_rotvec(a * (yaw / np.linalg.norm(a))) * Rotation.from_rotvec(-pitch * R[0])
    ).as_matrix()
    new = np.eye(4)
    new[:3, :3] = R @ Q.T
    new[:3, 3] = -new[:3, :3] @ (Q @ (eye - target) + target)
    return replace(cam, world_to_camera=new.tolist())


def save_rig(path, joints, ids, weights=None):
    """Portable numeric archive. Row i corresponds to vertex i of the matching PLY."""
    table = dict(joints=json.dumps([asdict(j) for j in joints]), ids=np.asarray(ids, dtype="int32"))
    if weights is not None:
        table["weights"] = np.asarray(weights, dtype="float32")
    np.savez_compressed(path, **table)


def read_rig(path, count):
    with np.load(path, allow_pickle=False) as archive:
        joints = [Joint(**x) for x in json.loads(str(archive["joints"]))]
        ids = torch.tensor(archive["ids"], dtype=torch.long)
        weights = (
            torch.tensor(archive["weights"], dtype=torch.float32) if "weights" in archive else None
        )
    if ids.shape[0] != count or (weights is not None and weights.shape != ids.shape):
        raise ValueError("Rig does not fit this PLY. Refinement changes row count and order.")
    return joints, ids, weights


def pose_at(cloud, rig, phase):
    if rig is None:
        return None
    joints, ids, weights = rig
    return skin(cloud, transforms(joints, phase), ids, weights)


def encode(path, frame, seconds=4.0, fps=24, crf=16, check=True, *, qp=None):
    """frame(t) yields RGB bytes for 0 <= t <= 1. Test the analytical seam first."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix.lower() != ".mp4" or not 0 <= crf <= 51 or not 1 <= fps <= 120:
        raise ValueError("Expected MP4, CRF 0–51, fps 1–120")
    if qp is not None and (type(qp) is not int or not 1 <= qp <= 51):
        raise ValueError("Use an integer H.264 quantizer from 1 to 51")
    count = round(seconds * fps)
    if count < 2 or abs(count - seconds * fps) > 1.0e-6:
        raise ValueError("Duration must give a whole number of frames (at least two)")

    def get(t):
        a = np.asarray(frame(t))
        if a.dtype != np.uint8 or a.ndim != 3 or a.shape[-1] != 3:
            raise ValueError("frame(t) must return H x W x 3 uint8")
        return np.ascontiguousarray(a)

    start = get(0.0)
    h, w, _ = start.shape
    if w % 2 or h % 2:
        raise ValueError("H.264 4:2:0 needs even width and height")
    if check and not np.array_equal(start, get(1.0)):
        raise ValueError("Seam test failed at phase 1. Check the rig and the camera.")
    cmd = [
        ffmpeg(),
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-n",
        "-f",
        "rawvideo",
        "-pixel_format",
        "rgb24",
        "-video_size",
        f"{w}x{h}",
        "-framerate",
        str(fps),
        "-i",
        "pipe:0",
        "-an",
        "-threads",
        "3",
        "-vf",
        "scale=in_range=full:out_range=tv:out_color_matrix=bt709",
        "-c:v",
        "libx264",
        "-preset",
        "medium",
        "-crf",
        str(crf),
        "-pix_fmt",
        "yuv420p",
        "-colorspace",
        "bt709",
        "-color_primaries",
        "bt709",
        "-color_trc",
        "bt709",
        "-movflags",
        "+faststart",
        "out.mp4",
    ]

    if qp is not None:
        # Keep I, B and P frames on the same quantizer. A constant level can avoid a
        # visible change at frame zero without switching to the lossless 4:4:4 profile.
        pos = cmd.index("-crf")
        cmd[pos : pos + 2] = [
            "-qp",
            str(qp),
            "-profile:v",
            "high",
            "-x264-params",
            "ipratio=1:pbratio=1:aq-mode=0:mbtree=0",
        ]

    def difference(a, b):
        return float(np.abs(a.astype("i2") - b).mean())

    prev = start
    diffs = []

    # One directory per encode, on the destination filesystem. No open temp
    # file is shared with FFmpeg. Replacing a completed movie works on Windows too.
    stage = path.parent.resolve()
    if os.name == "nt" and len(str(stage)) > 220:
        # CreateProcess and older Windows native tools have shorter path limits than Python.
        # Keep atomic replacement by staging on the destination drive.
        def drive(folder):
            return folder.drive.casefold().removeprefix("\\\\?\\")

        for short in (
            Path(os.environ.get("GS_WORKDIR", ".")).resolve(),
            Path.cwd(),
            Path(tempfile.gettempdir()),
        ):
            if (
                drive(short) == drive(stage)
                and len(str(short)) <= 220
                and short.is_dir()
            ):
                stage = short
                break
        else:
            raise ValueError("Set GS_WORKDIR to a short writable directory on the output drive")
    with tempfile.TemporaryDirectory(dir=stage, prefix=".gs-") as work:
        with subprocess.Popen(cmd, cwd=work, stdin=subprocess.PIPE) as proc:
            try:
                for i in range(count):
                    img = start if not i else get(i / count)
                    if img.shape != start.shape:
                        raise ValueError("Inconsistent movie frame shape")
                    proc.stdin.write(memoryview(img).cast("B"))
                    if i:
                        diffs.append(difference(img, prev))
                    prev = img
                    if (i + 1) % fps == 0 or i + 1 == count:
                        import sys

                        print("frame", i + 1, "/", count, file=sys.stderr, flush=True)
                proc.stdin.close()
                if proc.wait():
                    raise RuntimeError("FFmpeg could not encode the video")
            except BaseException:
                if proc.poll() is None:
                    proc.kill()
                raise
        (Path(work) / "out.mp4").replace(path)
    stats = dict(
        width=w,
        height=h,
        frames=count,
        seconds=count / fps,
        fps=fps,
        phase_check=check,
        same_adjacent=int(np.count_nonzero(np.asarray(diffs) == 0)),
        adjacent_median=float(np.median(diffs)),
        adjacent_peak=max(diffs),
        wrap=difference(prev, start),
        first_steps=diffs[:3],
        last_steps=diffs[-3:],
        bytes=path.stat().st_size,
    )
    path.with_suffix(".video.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf8")
    return stats


@torch.no_grad()
def turntable(
    cloud, cam, config, path, *, rig=None, seconds=4.0, fps=24, crf=16, arc=None, tilt=0.0
):
    def frame(t):
        angle = orbit(
            cam,
            t,
            target=config.get("target", [0, 0, 0]),
            up=config.get("up", [0, 1, 0]),
            arc=arc,
            tilt=tilt,
        )
        return pixels(
            render(
                cloud,
                angle,
                config.get("background", [0, 0, 0]),
                blur=config.get("blur", 0.3),
                pose=pose_at(cloud, rig, t),
            )
        )

    return encode(path, frame, seconds, fps, crf)
