"""The car-parts model: its training labels, and how its masks are fused with the damage masks."""

import sys
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

sys.path.insert(0, str(Path(__file__).parents[1] / "training"))

from prepare_parts import OUT_NAMES, PART_MAP, build, remap_labels  # noqa: E402

from crashcase.pipeline.costing import load_cost_table  # noqa: E402
from crashcase.pipeline.detector import YoloDetector  # noqa: E402
from crashcase.schemas import PARTS  # noqa: E402
from crashcase.seed import PARTS_FOR_DAMAGE  # noqa: E402

ROOT = Path(__file__).parents[1]
SRC_NAMES = dict(enumerate(PART_MAP))  # every carparts-seg class, in some order


# --- the training set -------------------------------------------------------------------------


def test_every_trained_part_is_known_and_priced():
    prices = load_cost_table(ROOT / "configs/cost_table.yaml").replace_part_pkr
    for part in set(OUT_NAMES) | {p for ps in PARTS_FOR_DAMAGE.values() for p in ps}:
        assert part in PARTS, part
        assert part in prices, part
    assert PARTS[-1] == "unknown"


def test_labels_are_merged_and_object_dropped():
    ids = {name: i for i, name in SRC_NAMES.items()}
    text = "\n".join(
        [
            f"{ids['front_left_door']} 0.1 0.1 0.2 0.2 0.3 0.1",
            f"{ids['back_right_door']} 0.5 0.5 0.6 0.6 0.7 0.5",
            f"{ids['object']} 0.1 0.1 0.2 0.2 0.3 0.1",
            f"{ids['wheel']} 0.4 0.4 0.5 0.5 0.6 0.4",
        ]
    )
    out, counts = remap_labels(text, SRC_NAMES)
    lines = out.splitlines()
    assert len(lines) == 3
    assert [OUT_NAMES[int(line.split()[0])] for line in lines] == ["door", "door", "tire"]
    assert lines[0].split()[1:] == ["0.1", "0.1", "0.2", "0.2", "0.3", "0.1"]  # polygon untouched
    assert counts == {"door": 2, "tire": 1}


def test_unmapped_upstream_class_stops_the_build():
    with pytest.raises(SystemExit, match="spoiler"):
        remap_labels("0 0.1 0.1 0.2 0.2 0.3 0.1", {0: "spoiler"})


def test_build_writes_a_yolo_dataset(tmp_path):
    src = tmp_path / "carparts-seg"
    hood = list(PART_MAP).index("hood")
    for split in ("train", "val", "test"):
        (src / "images" / split).mkdir(parents=True)
        (src / "labels" / split).mkdir(parents=True)
        Image.new("RGB", (8, 8)).save(src / "images" / split / "a.jpg")
        (src / "labels" / split / "a.txt").write_text(f"{hood} 0.1 0.1 0.5 0.1 0.5 0.5\n")
    cfg = {
        "path": str(src),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": SRC_NAMES,
    }

    stats = build(cfg, tmp_path / "out")

    data = yaml.safe_load((tmp_path / "out" / "data.yaml").read_text())
    assert data["names"] == dict(enumerate(OUT_NAMES))
    assert stats["val"] == {"images": 1, "instances": {"hood": 1}}
    label = (tmp_path / "out" / "labels" / "test" / "a.txt").read_text()
    assert label.split()[0] == str(OUT_NAMES.index("hood"))


# --- fusing damage and part masks -------------------------------------------------------------


class _T:
    """Just enough of a torch tensor for YoloDetector._masks."""

    def __init__(self, a):
        self.a = np.asarray(a)

    def cpu(self):
        return self

    def numpy(self):
        return self.a


class _Result:
    def __init__(self, masks: list[np.ndarray], classes: list[int], names: dict[int, str]):
        self.names = names
        if not masks:
            self.masks = None
            return
        self.masks = type(
            "M", (), {"data": [_T(m.astype(float)) for m in masks], "xy": [np.zeros((0, 2))] * len(masks)}
        )
        self.boxes = type(
            "B", (), {"cls": classes, "conf": [0.9] * len(masks), "xyxy": [[0, 0, 4, 4]] * len(masks)}
        )


class _Model:
    def __init__(self, result):
        self.result = result

    def predict(self, image, **kw):
        return [self.result]


def _detector(damage: _Result, parts: _Result | None) -> YoloDetector:
    d = YoloDetector.__new__(YoloDetector)  # skip loading real weights
    d.damage_model, d.parts_model, d.conf, d.version = _Model(damage), parts and _Model(parts), 0.25, "test"
    return d


def _mask(shape, rows, cols):
    m = np.zeros(shape, dtype=bool)
    m[rows, cols] = True
    return m


def test_damage_goes_to_the_part_it_overlaps_most():
    shape = (10, 10)
    dent = _mask(shape, slice(2, 6), slice(4, 8))  # 16 px: 12 on the door, 4 on the hood
    door = _mask(shape, slice(0, 10), slice(5, 10))  # 50 px
    hood = _mask(shape, slice(0, 10), slice(0, 5))
    det = _detector(
        _Result([dent], [0], {0: "dent"}),
        _Result([hood, door], [0, 1], {0: "hood", 1: "door"}),
    ).detect(Image.new("RGB", (10, 10)))
    assert [(d.damage_type, d.part) for d in det] == [("dent", "door")]
    assert det[0].severity == pytest.approx(12 / 50, abs=1e-3)  # share of the door that is damaged


def test_no_part_under_the_damage_stays_unknown():
    shape = (10, 10)
    det = _detector(
        _Result([_mask(shape, slice(0, 2), slice(0, 2))], [0], {0: "scratch"}),
        _Result([_mask(shape, slice(8, 10), slice(8, 10))], [0], {0: "door"}),
    ).detect(Image.new("RGB", (10, 10)))
    assert det[0].part == "unknown"
    assert det[0].severity == pytest.approx(min(1.0, 4 / 100 * 4))  # whole-photo fallback


def test_parts_masks_at_another_size_are_rescaled():
    dent = _mask((10, 10), slice(0, 10), slice(0, 5))
    door = _mask((20, 20), slice(0, 20), slice(0, 10))  # same region, twice the resolution
    det = _detector(_Result([dent], [0], {0: "dent"}), _Result([door], [0], {0: "door"})).detect(
        Image.new("RGB", (10, 10))
    )
    assert det[0].part == "door" and det[0].severity == pytest.approx(1.0)
