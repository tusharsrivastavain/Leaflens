"""Download only mapped PlantDoc training photos. Do not mix in test examples."""
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from urllib.parse import quote

import requests

from fetch_field import DEMO, REPO, REV, ROOT, blob_id

FOLDER = ROOT / "data" / "plantdoc" / "field_training"
LOCAL = threading.local()


def records(tree, mapping):
    test = {item["sha"] for item in tree if item["path"].startswith("test/")}
    groups = {}
    for item in tree:
        path = item["path"]
        if not path.startswith("train/") or item["type"] != "blob":
            continue
        group, key = path.split("/")[1], item["sha"]
        if group not in mapping or key in test:
            continue
        groups.setdefault(key, {})[mapping[group]] = path
    # Drop exact duplicates with conflicting labels rather than picking one.
    return [{"file": key + ".jpg", "label": label, "source": path}
            for key, labels in sorted(groups.items()) if len(labels) == 1
            for label, path in labels.items()]


def fetch(row):
    path = FOLDER / row["file"]
    if path.exists() and blob_id(path.read_bytes()) == path.stem:
        return
    if not hasattr(LOCAL, "session"):
        LOCAL.session = requests.Session()
    url = f"https://raw.githubusercontent.com/{REPO}/{REV}/" + quote(row["source"])
    for attempt in range(3):
        try:
            response = LOCAL.session.get(url, timeout=40)
            response.raise_for_status()
            if blob_id(response.content) != path.stem:
                raise ValueError("Unexpected image contents")
            path.write_bytes(response.content)
            return
        except (ValueError, requests.RequestException):
            if attempt == 2:
                raise
            time.sleep(2 ** attempt)


def main():
    FOLDER.mkdir(exist_ok=True, parents=True)
    index = FOLDER.parent / "tree.json"
    if not index.exists():
        response = requests.get(f"https://api.github.com/repos/{REPO}/git/trees/{REV}?recursive=1", timeout=30)
        response.raise_for_status()
        index.write_bytes(response.content)
    tree = json.loads(index.read_bytes())
    if tree["sha"] != REV or tree["truncated"]:
        raise ValueError("Wrong PlantDoc revision or incomplete index")
    examples = json.loads((DEMO / "manifest.json").read_bytes())["images"]
    rows = records(tree["tree"], {e["plantdoc_class"]: e["true_label"] for e in examples})
    print(f"Checking {len(rows)} training files", flush=True)
    errors = []
    with ThreadPoolExecutor(max_workers=6) as pool:
        tasks = {pool.submit(fetch, row): row for row in rows}
        for i, task in enumerate(as_completed(tasks), 1):
            if task.exception():
                errors.append(tasks[task]["file"])
            if i % 100 == 0:
                print(f"{i} checked, {len(errors)} failed", flush=True)
    if errors:
        raise RuntimeError(f"{len(errors)} files missing. Retry to resume. First file: {errors[0]}")
    (FOLDER / "manifest.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
