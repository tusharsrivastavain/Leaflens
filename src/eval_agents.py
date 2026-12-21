"""Evaluate inspect-first suggestions on weak PlantDoc development cases."""
import argparse
import json
from time import perf_counter

from agent_runtime import agent_model
from fetch_field import DEST, ROOT
from field_model import FieldClassifier
from field_note import read_photo
from infer import LeafClassifier
from leaf_agents import review_leaf
from second_look import investigate
from setup_agents import MODEL, VISION
from triage import screen


def summarize(rows):
    selected = [r for r in rows if r["priority"]]
    return {
        "weak": len(rows),
        "shortlist_shown": sum(bool(r["leads"]) for r in rows),
        "truth_in_shortlist": sum(r["truth"] in r["leads"] for r in rows),
        "agent_prioritized": len(selected),
        "agent_withheld": len(rows) - len(selected),
        "priority_correct": sum(r["truth"] == r["priority"] for r in selected),
        "first_lead_correct_on_same_cases": sum(r["truth"] == r["leads"][0] for r in selected),
        "mobile_top_correct_on_same_cases": sum(r["truth"] == r["mobile"] for r in selected),
    }


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--one-per-crop", action="store_true", help="Smoke test on the first weak case per crop")
    args = cli.parse_args()
    mobile, field = LeafClassifier(), FieldClassifier()
    rows = []
    reports = {}
    seen = set()
    for row in json.loads((DEST / "manifest.json").read_bytes())["images"]:
        crop = row["true_label"].partition("___")[0]
        if args.one_per_crop and crop in seen:
            continue
        image = read_photo((DEST / row["file"]).read_bytes())
        if screen(mobile, image, crop).reason != "weak":
            continue
        report = investigate(image, crop, mobile, field)
        reports[row["file"]] = report
        seen.add(crop)
        rows.append(dict(photo=row["file"], truth=row["true_label"], mobile=mobile.predict(image)[0][0],
                         leads=report.leads if report else (), priority=None, status="no_leads"))
    print("Weak cases", len(rows), flush=True)
    with agent_model("cpu") as model:
        for i, row in enumerate(rows, 1):
            if not row["leads"]:
                continue
            crop = row["truth"].partition("___")[0]
            image = read_photo((DEST / row["photo"]).read_bytes())
            report = reports[row["photo"]]
            start = perf_counter()
            result = review_leaf(model, image, crop, report)
            row.update(priority=result.priority, status=result.status)
            print(i, result.status, round(perf_counter()-start, 2), flush=True)
    summary = summarize(rows)
    print(summary)
    if args.one_per_crop:
        return
    data = {"model": MODEL, "vision": VISION,
            "scope": "PlantDoc development photos. Correct crop supplied. No user observations.",
            "summary": summary, "cases": rows}
    (ROOT / "docs/agent_review.json").write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
