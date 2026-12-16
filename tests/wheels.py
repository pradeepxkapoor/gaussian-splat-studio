"""Check direct pins against live wheel metadata. No installs and no model downloads."""

from functools import lru_cache
import json
from pathlib import Path
import re
from urllib.parse import unquote
from urllib.request import urlopen

from packaging import tags
from packaging.requirements import Requirement
from packaging.specifiers import SpecifierSet
from packaging.utils import parse_wheel_filename

SCRIPTS = Path(__file__).resolve().parents[1] / "gaussian-splat-studio" / "scripts"
TARGETS = {
    ("darwin", "arm64"): list(tags.mac_platforms((15, 0), "arm64")),
    ("darwin", "x86_64"): list(tags.mac_platforms((15, 0), "x86_64")),
    ("win32", "AMD64"): ["win_amd64"],
    ("linux", "x86_64"): [f"manylinux_2_{n}_x86_64" for n in range(39, 4, -1)]
    + ["manylinux2014_x86_64", "manylinux2010_x86_64", "manylinux1_x86_64"],
}


def pins():
    for filename in ("requirements.txt", "depth.txt", "metrics.txt", "gpu.txt"):
        for line in (SCRIPTS / filename).read_text(encoding="utf8").splitlines():
            if line.strip() and not line.startswith(("#", "-r ")):
                yield Requirement(line)


@lru_cache
def available(name, version):
    url = f"https://pypi.org/pypi/{name}/{version}/json"
    with urlopen(url, timeout=45) as response:
        release = json.load(response)
    return [
        (parse_wheel_filename(f["filename"])[3], SpecifierSet(f["requires_python"] or ""))
        for f in release["urls"]
        if f["packagetype"] == "bdist_wheel" and not f["yanked"]
    ]


@lru_cache
def cpu_index(name):
    with urlopen(f"https://download.pytorch.org/whl/cpu/{name}/", timeout=45) as response:
        return unquote(response.read().decode("utf8"))


def check(system, arch, platforms, minor):
    py = (3, minor)
    abi = f"cp3{minor}"
    usable = set(tags.cpython_tags(py, [abi], platforms))
    usable.update(tags.compatible_tags(py, abi, platforms))
    env = {"sys_platform": system, "platform_machine": arch, "python_version": f"3.{minor}"}
    wanted = {}
    for package in pins():
        if package.marker and not package.marker.evaluate(env):
            continue
        name = package.name
        match = re.fullmatch(r"==([\d.]+)", str(package.specifier))
        if not match or name in wanted:
            raise ValueError(f"Expected exactly one pin for {package}")
        version = wanted[name] = match[1]
        if not any(
            usable.intersection(wheel) and spec.contains(f"3.{minor}.0")
            for wheel, spec in available(name, version)
        ):
            raise ValueError(f"No matching PyPI wheel for {package} on {env}")
    if system == "linux":
        for name in ("torch", "torchvision"):
            cpu = f"{name}-{wanted[name]}+cpu-{abi}-{abi}-manylinux_2_28_x86_64.whl"
            if cpu not in cpu_index(name):
                raise ValueError(f"Missing Linux CPU wheel {cpu}")
    print(system, arch, abi, len(wanted), "direct pins covered")
    return set(wanted)


def main():
    names = {req.name for req in pins()}
    for (system, arch), platforms in TARGETS.items():
        for minor in (10, 11, 12):
            matched = check(system, arch, platforms, minor)
            if matched != names:
                raise ValueError(f"Missing platform pins for {names - matched}")


if __name__ == "__main__":
    main()
