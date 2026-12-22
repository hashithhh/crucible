"""Refresh the static assets with python site/build.py from the repository."""

import json
import unicodedata
from itertools import groupby
from pathlib import Path

SITE = Path(__file__).resolve().parent
ROOT = SITE.parent
RESULTS = ROOT / "results"


def categories():
    # Browsers can use a different Unicode version than the Python encoder.
    classes = {"L": [], "N": []}
    for kind, group in groupby(
        map(chr, range(0x110000)), lambda c: unicodedata.category(c)[0]
    ):
        if kind in classes:
            chars = list(group)
            classes[kind].append(chars[0] + ("-" + chars[-1] if len(chars) > 1 else ""))
    return {key: "".join(parts) for key, parts in classes.items()}


def assets():
    def read(name):
        return json.loads((RESULTS / name).read_bytes())

    study = read("phase4_ablations.json")
    scaling = read("phase5_scaling.json")
    runs = []
    for name in ["baseline", *study["variants"]]:
        log = RESULTS / "phase4" / f"{name}.jsonl"
        rows = list(map(json.loads, log.read_bytes().splitlines()))
        curve = [[r["step"], r["loss"]] for r in rows if r["kind"] == "step"]
        loss = (
            study["baseline"]
            if name == "baseline"
            else study["variants"][name]["val_loss"]
        )
        assert round(rows[-1]["val_loss"], 4) == loss
        runs.append(dict(name=name, loss=loss, steps=rows[-1]["step"], curve=curve))

    data = dict(
        samples=read("c4_samples.json")["samples"],
        runs=runs,
        points=scaling["points"],
        caveat=scaling["caveat"],
        categories=categories(),
    )
    model = ROOT / "models/tinystories-2048.model"
    return {
        model.name: model.read_bytes(),
        "study.json": json.dumps(data, ensure_ascii=False).encode(),
    }


if __name__ == "__main__":
    (SITE / "data").mkdir(exist_ok=True)
    for name, content in assets().items():
        (SITE / "data" / name).write_bytes(content)
