"""Build the car-parts training set from Ultralytics' carparts-seg, in CrashCase's part names.

    python training/prepare_parts.py --out datasets/parts_yolo      # normally run by `dvc repro`

carparts-seg (3156 train / 401 val / 276 test photos, 23 classes) labels each door, light and
mirror by side. Pricing only cares which part it is, so the classes are merged into the names in
`crashcase.schemas.PARTS` and `configs/cost_table.yaml`: every door becomes `door`, the front
lights `headlight`, and so on. Class 18 (`object`) is not a car part and is dropped. It has no
fender class, so a parts model trained on it never says `fender`.

Labels are rewritten with the new class ids; images are copied unchanged. A class name this
script doesn't know stops it, so an upstream relabelling can't slip through silently.
"""

from __future__ import annotations

import argparse
import shutil
from collections import Counter
from pathlib import Path

import yaml

# carparts-seg name -> CrashCase part (None = drop)
PART_MAP: dict[str, str | None] = {
    "front_bumper": "front_bumper",
    "back_bumper": "rear_bumper",
    "front_door": "door",
    "front_left_door": "door",
    "front_right_door": "door",
    "back_door": "door",
    "back_left_door": "door",
    "back_right_door": "door",
    "hood": "hood",
    "front_light": "headlight",
    "front_left_light": "headlight",
    "front_right_light": "headlight",
    "back_light": "taillight",
    "back_left_light": "taillight",
    "back_right_light": "taillight",
    "front_glass": "windshield",
    "back_glass": "rear_glass",
    "left_mirror": "mirror",
    "right_mirror": "mirror",
    "trunk": "trunk",
    "tailgate": "trunk",
    "wheel": "tire",
    "object": None,
}
OUT_NAMES = sorted({v for v in PART_MAP.values() if v})
SPLITS = ("train", "val", "test")


def download() -> dict:
    """Fetch carparts-seg (133 MB) into Ultralytics' datasets dir; return its resolved yaml."""
    from ultralytics.data.utils import check_det_dataset

    return check_det_dataset("carparts-seg.yaml")


def remap_labels(text: str, src_names: dict[int, str]) -> tuple[str, Counter]:
    """Rewrite one YOLO label file: map each line's class id, drop unmapped classes."""
    unknown = {n for n in src_names.values() if n not in PART_MAP}
    if unknown:
        raise SystemExit(f"carparts-seg has classes this script doesn't map: {sorted(unknown)}")
    out, counts = [], Counter()
    for line in text.splitlines():
        if not line.strip():
            continue
        cls, *coords = line.split()
        part = PART_MAP[src_names[int(cls)]]
        if part is None:
            continue
        out.append(" ".join([str(OUT_NAMES.index(part)), *coords]))
        counts[part] += 1
    return "\n".join(out) + ("\n" if out else ""), counts


def build(src: dict, out: Path) -> dict:
    names = {int(k): v for k, v in src["names"].items()}
    root = Path(src["path"])
    if out.exists():
        shutil.rmtree(out)
    stats = {}
    for split in SPLITS:
        img_dir = Path(src[split]) if Path(src[split]).is_absolute() else root / src[split]
        lbl_dir = Path(*[("labels" if p == "images" else p) for p in img_dir.parts])
        (out / "images" / split).mkdir(parents=True)
        (out / "labels" / split).mkdir(parents=True)
        counts, n = Counter(), 0
        for img in sorted(img_dir.iterdir()):
            if img.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                continue
            shutil.copy2(img, out / "images" / split / img.name)
            lbl = lbl_dir / f"{img.stem}.txt"
            text, c = remap_labels(lbl.read_text() if lbl.exists() else "", names)
            (out / "labels" / split / f"{img.stem}.txt").write_text(text)
            counts += c
            n += 1
        if n == 0:
            raise SystemExit(f"no images in {img_dir}")
        stats[split] = {"images": n, "instances": dict(sorted(counts.items()))}
    data = {
        "path": str(out.resolve()),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": dict(enumerate(OUT_NAMES)),
    }
    (out / "data.yaml").write_text(yaml.safe_dump(data, sort_keys=False))
    return stats


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="datasets/parts_yolo")
    args = p.parse_args()
    stats = build(download(), Path(args.out))
    for split, s in stats.items():
        print(f"{split}: {s['images']} images, {sum(s['instances'].values())} part masks")


if __name__ == "__main__":
    main()
