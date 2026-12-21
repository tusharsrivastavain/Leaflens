"""Fetch the optional CPU agent bundle at Docker build time on Linux."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import os
from pathlib import Path
import platform
import shutil
import time
import tarfile

HOME = Path(__file__).resolve().parents[1] / ".leaflens"
MODEL = "Qwen3VL-2B-Instruct-Q4_K_M.gguf"
VISION = "mmproj-Qwen3VL-2B-Instruct-Q8_0.gguf"
HF = "https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct-GGUF/resolve/52d6c8ffea26cc873ac5ad116f8631268d7eb503/"
BUILD = "https://github.com/ggml-org/llama.cpp/releases/download/b13565/llama-b13565-bin-ubuntu-"
ARM = platform.machine().lower() in ("aarch64", "arm64")
FILES = {
    "linux.tar.gz": (BUILD + "arm64.tar.gz", "a1d8b3f3ddb4be1962f64593b15252d32523d30319bbb1e0347134751bbab05c")
    if ARM else (BUILD + "x64.tar.gz", "154966e1b5e4378993fdf7d5258cff0c113943986776b8c982ce8ac3c25dca1b"),
    MODEL: (HF + MODEL, "089d75c52f4b7ffc56ba998ffc50aae89fcafc755f9e7208aacca281dca6c2ae"),
    VISION: (HF + VISION, "f9a68fabba69c3b81e153367b2c7521030b0fa8bb0de400c9599c8e6725f9c82"),
}


def verified(path, expected):
    if not path.is_file():
        return False
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest() == expected


def fetch_verified(output, url, expected):
    """Resume an interrupted file, checking the complete hash before use."""
    import requests

    if verified(output, expected):
        return
    output.parent.mkdir(parents=True, exist_ok=True)
    cache = Path(os.environ.get("LEAFLENS_BUILD_CACHE", output.parent))
    cache.mkdir(parents=True, exist_ok=True)
    part = cache / (expected + ".part")
    for attempt in range(6):
        if verified(part, expected):
            break
        start = part.stat().st_size if part.exists() else 0
        try:
            headers = {"Range": f"bytes={start}-"} if start else {}
            with requests.get(url, headers=headers, stream=True, timeout=(15, 90)) as r:
                if r.status_code == 416:
                    part.write_bytes(b"")
                    continue
                r.raise_for_status()
                if r.status_code == 206 and not r.headers.get("Content-Range", "").startswith(f"bytes {start}-"):
                    part.write_bytes(b"")
                    continue
                with part.open("ab" if r.status_code == 206 else "wb") as f:
                    for chunk in r.iter_content(1024 * 1024):
                        f.write(chunk)
            if verified(part, expected):
                break
        except requests.RequestException as exc:
            print(output.name, type(exc).__name__, "retrying", flush=True)
            time.sleep(min(2 ** attempt, 10))
    else:
        raise RuntimeError(f"Could not download and verify {output.name}")
    if cache == output.parent:
        part.replace(output)
    else:
        shutil.copyfile(part, output)
    print("Verified", output.name, flush=True)


if __name__ == "__main__":
    HOME.mkdir(exist_ok=True)
    with ThreadPoolExecutor(max_workers=3) as pool:
        jobs = [pool.submit(fetch_verified, HOME / name, *spec) for name, spec in FILES.items()]
        jobs[0].result()
        with tarfile.open(HOME / "linux.tar.gz") as archive:
            archive.extractall(HOME / "runtime", filter="data")
        (HOME / "linux.tar.gz").unlink()
        for job in jobs[1:]:
            job.result()
    print("Local agent setup complete")
