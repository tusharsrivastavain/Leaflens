"""Prepare a separate PlantDoc evaluation split without training or demo duplicates."""
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote
from urllib.request import urlopen

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
REV = "5467f6012d78d1c446145d5f582da6096f852ae8"
REPO = "pratikkayal/PlantDoc-Dataset"
DEST = ROOT / "data" / "plantdoc" / "additional"
DEMO = ROOT / "tests" / "field_photos"


def blob_id(data):
    return hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()


def select_images(tree, demo):
    mapping = {row["plantdoc_class"]: row["true_label"] for row in demo}
    seen = {row["sha"] for row in tree if row["path"].startswith("train/")}
    seen.update(blob_id((DEMO / row["file"]).read_bytes()) for row in demo)
    rows = []
    for item in tree:
        path = item["path"]
        if item["type"] != "blob" or not path.startswith("test/"):
            continue
        group = path.split("/")[1]
        if group not in mapping or item["sha"] in seen:
            continue
        seen.add(item["sha"])
        rows.append({
            "file": item["sha"] + ".jpg",
            "true_label": mapping[group],
            "source": path,
            "download_url": f"https://raw.githubusercontent.com/{REPO}/{REV}/{quote(path)}",
        })
    return rows


def fetch(row):
    path = DEST / row["file"]
    if path.exists() and blob_id(path.read_bytes()) == path.stem:
        return
    with urlopen(row["download_url"], timeout=45) as response:
        data = response.read()
    if blob_id(data) != path.stem:
        raise ValueError(f"Unexpected file contents for {row['source']}")
    path.write_bytes(data)
    with Image.open(path) as image:
        image.verify()


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    with urlopen(f"https://api.github.com/repos/{REPO}/git/trees/{REV}?recursive=1", timeout=30) as response:
        tree = json.load(response)
    if tree["truncated"] or tree["sha"] != REV:
        raise ValueError("Unexpected PlantDoc index")
    demo = json.loads((DEMO / "manifest.json").read_text(encoding="utf-8"))["images"]
    rows = select_images(tree["tree"], demo)
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(fetch, rows))
    manifest = {"revision": REV, "license": "CC BY 4.0", "images": rows}
    (DEST / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Verified {len(rows)} additional PlantDoc photos in {DEST}")


if __name__ == "__main__":
    main()
