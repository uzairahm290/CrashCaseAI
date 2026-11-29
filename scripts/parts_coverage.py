"""How often does the parts model name the part under a CarDD damage detection?

    python scripts/parts_coverage.py --images datasets/CarDD_COCO/test2017 \
        --damage models/damage-seg.pt --parts models/parts-seg.pt --out reports/parts_coverage.json

The parts model is trained on carparts-seg (mostly whole-car photos) and CarDD has no part labels,
so there is no ground truth to score it against on claim photos. What can be measured is how
often a damage mask lands on a detected part at all; the rest stay `unknown` and are priced at
the cost table's generic part price. The report gives that share, overall and per damage type,
and which parts the damage was put on, so a reader can judge whether the assignments are plausible
(lamp damage on lights, glass damage on windshields, tyre damage on tyres).
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image

from crashcase.pipeline.detector import YoloDetector

# Where each damage type can physically be. A part outside this set is a likely mistake.
PLAUSIBLE = {
    "glass_shatter": {"windshield", "rear_glass", "door", "mirror"},  # door: side windows
    "lamp_broken": {"headlight", "taillight"},
    "tire_flat": {"tire"},
}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--images", required=True)
    p.add_argument("--damage", default="models/damage-seg.pt")
    p.add_argument("--parts", default="models/parts-seg.pt")
    p.add_argument("--out", default="reports/parts_coverage.json")
    p.add_argument("--limit", type=int, default=0, help="only the first N images (0 = all)")
    args = p.parse_args()

    det = YoloDetector(args.damage, args.parts)
    files = sorted(f for f in Path(args.images).iterdir() if f.suffix.lower() in {".jpg", ".jpeg", ".png"})
    if args.limit:
        files = files[: args.limit]

    per_damage: dict[str, Counter] = defaultdict(Counter)
    for f in files:
        for d in det.detect(Image.open(f).convert("RGB")):
            per_damage[d.damage_type][d.part] += 1

    total = sum(sum(c.values()) for c in per_damage.values())
    known = sum(n for c in per_damage.values() for part, n in c.items() if part != "unknown")
    report = {
        "images": len(files),
        "detections": total,
        "with_part": known,
        "with_part_share": round(known / total, 3) if total else 0.0,
        "per_damage": {},
    }
    for damage, c in sorted(per_damage.items()):
        n = sum(c.values())
        entry = {
            "detections": n,
            "with_part_share": round(1 - c["unknown"] / n, 3),
            "parts": dict(c.most_common()),
        }
        if damage in PLAUSIBLE:
            assigned = n - c["unknown"]
            ok = sum(v for k, v in c.items() if k in PLAUSIBLE[damage])
            entry["plausible_share"] = round(ok / assigned, 3) if assigned else None
        report["per_damage"][damage] = entry

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
