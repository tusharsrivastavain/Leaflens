"""Fetch a reproducible small crop recognition sample. No user photos are used."""
import hashlib
import json
import threading
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import quote

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from fetch_field import REV, REPO, ROOT, blob_id
from fetch_training import FOLDER

HF = "jeffbrian/Food_and_Vegetables"
VERSION = "34184e7c3d0d15d9a155132f0a1634184b3c439a"
DEST = ROOT / "data/plantdoc/produce"
LOCAL = threading.local()
ALIASES = {"sweetcorn": "corn", "capsicum": "bell pepper", "paprika": "bell pepper",
           "jalepeno": "chilli pepper", "raddish": "radish", "sweetpotato": "sweet potato",
           "soyabean": "soy beans", "bell_pepper": "bell pepper", "grape": "grapes"}


def index(path, url):
    if not path.exists():
        r = requests.get(url, timeout=30)
        r.raise_for_status()
        path.write_bytes(r.content)
    return json.loads(path.read_bytes())


def sample():
    trees = index(DEST.parent / "tree.json", f"https://api.github.com/repos/{REPO}/git/trees/{REV}?recursive=1")
    foods = index(DEST / "tree.json", f"https://huggingface.co/api/datasets/{HF}/revision/{VERSION}?blobs=true")
    if trees["sha"] != REV or foods["sha"] != VERSION:
        raise ValueError("Incorrect data revision")
    groups = defaultdict(list)
    for item in trees["tree"]:
        parts = item["path"].split("/")
        if len(parts) != 3 or item["type"] != "blob" or item["size"] > 650000:
            continue
        name = parts[1].split()[0].lower()
        label = "leaf/" + ALIASES.get(name, name)
        url = f"https://raw.githubusercontent.com/{REPO}/{REV}/" + quote(item["path"])
        groups[parts[0], label].append((item["sha"], url))
    for item in foods["siblings"]:
        parts = item["rfilename"].split("/")
        if len(parts) != 3 or item["size"] > 450000 or "lfs" not in item:
            continue
        label = "produce/" + ALIASES.get(parts[1], parts[1])
        url = f"https://huggingface.co/datasets/{HF}/resolve/{VERSION}/" + quote(item["rfilename"])
        groups["train" if parts[0] == "train" else "test", label].append((item["lfs"]["sha256"], url))
    rows = []
    for (split, label), items in sorted(groups.items()):
        count = (24 if label.startswith("leaf/") else 13) if split == "train" else 5
        for key, url in sorted(items)[:count]:
            rows.append(dict(split=split, label=label, key=key, url=url))
    return rows


def fetch(item):
    key = item["key"]
    dest = DEST / (key + ".jpg")
    if dest.exists():
        return
    cached = FOLDER / dest.name
    if cached.exists():
        raw = cached.read_bytes()
    else:
        if not hasattr(LOCAL, "client"):
            LOCAL.client = requests.Session()
            retry = Retry(total=2, backoff_factor=1, status_forcelist=[429, 502, 503, 504])
            LOCAL.client.mount("https://", HTTPAdapter(max_retries=retry))
        response = LOCAL.client.get(item["url"], timeout=30)
        response.raise_for_status()
        raw = response.content
    if (blob_id(raw) if len(key) == 40 else hashlib.sha256(raw).hexdigest()) != key:
        raise ValueError("Image checksum mismatch")
    dest.write_bytes(raw)


if __name__ == "__main__":
    DEST.mkdir(parents=True, exist_ok=True)
    rows = sample()
    (DEST / "samples.json").write_text(json.dumps(rows), encoding="utf-8")
    print(len(rows), "selected", flush=True)
    with ThreadPoolExecutor(max_workers=8) as pool:
        jobs = [pool.submit(fetch, row) for row in rows]
        errors = [j.exception() for j in jobs if j.exception()]
    if errors:
        print(len(errors), "failed")
        raise errors[0]
    print("Finished")
