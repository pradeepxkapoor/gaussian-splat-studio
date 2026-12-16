"""Opt-in public Depth Anything V2 Small weights. No login or executable model code."""

from hashlib import sha256
import os
from pathlib import Path
import ssl
import tempfile
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, HTTPSHandler, build_opener
from urllib.error import URLError

from runtime import native

MODEL = "depth-anything/Depth-Anything-V2-Small-hf"
REVISION = "5426e4f0f36572d16453bbda7a8389317b1bef99"
FILES = {
    "config.json": (950, "c56698d3643dde1f83ea2212759e6b31a22b8f827246a36dd007ee8a22b3ff75"),
    "preprocessor_config.json": (
        775,
        "d41175c0d889477ca8fc67191e540faef14baf6275157b3fdecf78469e6bbf84",
    ),
    "model.safetensors": (
        99173660,
        "3152477ce0d8d6978d76b995120de97cb5b928701fd0f817769f59e249a16b70",
    ),
}


class _PublicRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        url = urlsplit(newurl)
        host = url.hostname or ""
        if url.scheme != "https" or not (
            host == "huggingface.co" or host.endswith((".huggingface.co", ".hf.co"))
        ):
            raise ValueError("Unexpected depth model redirect")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _valid(path, size, digest):
    if not path.is_file() or path.stat().st_size != size:
        return False
    h = sha256()
    with path.open("rb") as stream:
        for part in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(part)
    return h.hexdigest() == digest


def cache_dir(kind, revision):
    root = Path(os.environ.get("HF_HOME", Path(os.environ.get("GS_WORKDIR", ".")) / ".gs-cache"))
    return native(root / ("splat-" + kind) / revision[:12])


def download(model=MODEL, revision=REVISION, files=FILES, kind="depth"):
    """Verify both fresh and cached bytes. Publish each only after closing all handles."""
    folder = cache_dir(kind, revision)
    folder.mkdir(parents=True, exist_ok=True)
    offline = any(
        os.environ.get(k, "").upper() in {"1", "YES", "TRUE", "ON"}
        for k in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE")
    )
    for name, (size, digest) in files.items():
        dest = folder / name
        if _valid(dest, size, digest):
            continue
        if offline:
            raise FileNotFoundError(f"Offline mode needs a verified {kind} cache or local folder")
        # Keep OS trust roots, including Windows enterprise roots. Python installers
        # on macOS may also need the CA bundle that comes with the depth dependencies.
        import certifi

        tls = ssl.create_default_context()
        tls.load_verify_locations(cafile=certifi.where())
        opener = build_opener(_PublicRedirect(), HTTPSHandler(context=tls))
        url = f"https://huggingface.co/{model}/resolve/{revision}/{name}"
        with tempfile.TemporaryDirectory(dir=folder, prefix=".part-") as work:
            pending = Path(work) / name
            try:
                with opener.open(url, timeout=90) as response, pending.open("xb") as f:
                    while block := response.read(1024 * 1024):
                        if f.tell() + len(block) > size:
                            raise ValueError("Unexpected depth file size")
                        f.write(block)
            except (URLError, TimeoutError) as error:
                raise ValueError(
                    f"Could not fetch {name} securely. Check connectivity and CA certificates "
                    "or pass a local model directory."
                ) from error
            if not _valid(pending, size, digest):
                raise ValueError(f"Depth file failed SHA-256 verification: {name}")
            pending.replace(dest)
    return folder
