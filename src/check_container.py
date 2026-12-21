"""Network-free smoke check for the EC2 Docker image. No AWS access."""
import argparse
from pathlib import Path

from agent_runtime import agent_model, backend, has_room
from field_model import FieldClassifier, IDENTIFICATION
from field_note import read_photo
from generate_audio import audio_path
from infer import LeafClassifier
from leaf_agents import review_leaf
from review import load_replay
from second_look import investigate
from triage import screen


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--agents", action="store_true")
    args = cli.parse_args()
    root = Path(__file__).resolve().parents[1]
    image = read_photo(next((root / "tests/field_photos").glob("06_*.jpg")).read_bytes())
    mobile, field = LeafClassifier(), FieldClassifier()
    for label in ["_default", *mobile.labels]:
        for lang in ("hi", "en"):
            if not audio_path(label, lang).stat().st_size:
                raise RuntimeError("Missing voice guidance")
    identifier = FieldClassifier(IDENTIFICATION, field.encoder)
    if not load_replay()[0] or len(identifier.predict(image)) != 45:
        raise RuntimeError("Missing review or identification data")
    result = screen(mobile, image, "Tomato")
    report = investigate(image, "Tomato", mobile, field)
    if not report or not result.accepted or report.pairs[0][0][0] == report.pairs[0][1][0]:
        raise RuntimeError("Unexpected Tomato D scan")
    print("Scanner, crop recognition, replay and model disagreement passed.", flush=True)
    print("Agent backend:", backend(), "memory check:", has_room(), flush=True)
    if args.agents:
        with agent_model("cpu") as model:
            review = review_leaf(model, image, "Tomato", report)
        if not review or (review.priority and review.priority not in report.leads):
            raise RuntimeError("Invalid agent review")
        print("Agent review completed:", review.status)


if __name__ == "__main__":
    main()
