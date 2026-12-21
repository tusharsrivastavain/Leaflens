"""Short-lived, CPU-only vision inference inside the app container."""
import base64
from contextlib import contextmanager
from io import BytesIO
import json
import os
from pathlib import Path
import secrets
import socket
import subprocess
from threading import Lock
import time

from PIL import Image

from setup_agents import HOME, MODEL, VISION

_LOCK = Lock()
MIN_FREE = 2560 * 1024**2


def free_memory(proc=Path("/proc"), cgroup=Path("/sys/fs/cgroup")):
    """Return the smallest reported host or container headroom, in bytes."""
    limits = []
    try:
        for line in (proc / "meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                limits.append(int(line.split()[1]) * 1024)
    except (OSError, ValueError, IndexError):
        pass
    for maximum, current in (("memory.max", "memory.current"),
                             ("memory/memory.limit_in_bytes", "memory/memory.usage_in_bytes")):
        try:
            cap = int((cgroup / maximum).read_text())
            used = int((cgroup / current).read_text())
        except (OSError, ValueError):
            continue
        # Reclaimable file cache includes weights from a previous review.
        reserve = cap - used
        try:
            stats = (cgroup / current).with_name("memory.stat").read_text().splitlines()
            key = "inactive_file" if current == "memory.current" else "total_inactive_file"
            reclaimable = int(dict(line.split() for line in stats).get(key, 0))
            reserve += min(used, reclaimable)
        except (OSError, ValueError):
            pass
        limits.append(reserve)
    return min(limits) if limits else None


def has_room():
    free = free_memory()
    return free is None or free >= MIN_FREE


def executable():
    filename = "llama-server.exe" if os.name == "nt" else "llama-server"
    return next((HOME / "runtime").rglob(filename), None)


def backend():
    if executable() and all((HOME / x).is_file() for x in (MODEL, VISION)):
        return "cpu"
    return None


def pixels(image):
    thumb = image.convert("RGB")
    thumb.thumbnail((448, 448), Image.Resampling.LANCZOS)
    buf = BytesIO()
    thumb.save(buf, "JPEG", quality=92, exif=b"", icc_profile=None)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


class VisionModel:
    def __init__(self, client, url):
        self.client, self.url = client, url

    def choose(self, prompt, options, image=None):
        """Constrain every generated field to an explicit, app-owned vocabulary."""
        schema = {"type": "object", "additionalProperties": False, "required": list(options),
                  "properties": {k: {"type": "string", "enum": list(v)} for k, v in options.items()}}
        content = [{"type": "text", "text": prompt + "\nReturn a JSON object. Allowed values: " + json.dumps(options)}]
        if image is not None:
            content.append({"type": "image_url", "image_url": {"url": pixels(image)}})
        payload = {"messages": [{"role": "user", "content": content}], "temperature": 0,
                   "max_tokens": 128, "seed": 42, "json_schema": schema}
        response = self.client.post(self.url + "/v1/chat/completions", json=payload,
                                    timeout=(3, 75), allow_redirects=False)
        response.raise_for_status()
        try:
            answer = json.loads(response.json()["choices"][0]["message"]["content"])
            if not isinstance(answer, dict) or answer.keys() != options.keys() or any(
                    answer[k] not in choices for k, choices in options.items()):
                raise ValueError("Unexpected agent response")
            return answer
        except (IndexError, KeyError, TypeError) as exc:
            raise ValueError("Incomplete agent response") from exc


@contextmanager
def agent_model(provider):
    import requests

    if not provider or provider != backend():
        raise RuntimeError("Agent backend unavailable")
    with _LOCK, requests.Session() as client:
        if not has_room():
            raise RuntimeError("Not enough free memory for agent review")
        client.trust_env = False
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        url = f"http://127.0.0.1:{port}"
        key = secrets.token_hex(24)
        client.headers["Authorization"] = "Bearer " + key
        args = [str(executable()), "-m", str(HOME / MODEL), "--mmproj", str(HOME / VISION),
                "--host", "127.0.0.1", "--port", str(port), "--api-key", key,
                "--no-webui", "--parallel", "1", "-c", "4096", "-ngl", "0", "--no-mmproj-offload",
                "--threads", "2", "--threads-batch", "2"]
        with subprocess.Popen(args, cwd=HOME, stdout=subprocess.DEVNULL,
                              stderr=subprocess.DEVNULL, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)) as proc:
            try:
                until = time.monotonic() + 75
                while proc.poll() is None and time.monotonic() < until:
                    try:
                        r = client.get(url + "/health", timeout=1, allow_redirects=False)
                        if r.status_code == 200:
                            break
                    except requests.RequestException:
                        pass
                    time.sleep(.2)
                else:
                    raise RuntimeError("Local vision engine could not start")
                yield VisionModel(client, url)
            finally:
                if proc.poll() is None:
                    proc.terminate()
