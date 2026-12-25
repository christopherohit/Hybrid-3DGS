"""Validate the fixed-budget, single-sequence face adaptation protocol."""
from __future__ import annotations

import json
from pathlib import Path

TRAIN_COUNT = 125
EVAL_COUNT = 300
DEFAULT_EVAL_START = 6392


def _ids(value, label, count):
    if (
        not isinstance(value, list)
        or len(value) != count
        or any(type(i) is not int or i < 0 for i in value)
        or value != list(range(value[0], value[0] + count))
    ):
        raise ValueError(f"{label} must contain {count} consecutive ordered nonnegative integer IDs")
    return value


def validate_manifest(manifest):
    """Require the predeclared split, including the native reader's final sentinel."""
    if not isinstance(manifest, dict):
        raise ValueError("trial manifest must be a JSON object")
    seed = manifest.get("seed")
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("seed must be an integer in [0, 2**32)")
    train = _ids(manifest.get("train_ids"), "train_ids", TRAIN_COUNT)
    if train != list(range(TRAIN_COUNT)):
        raise ValueError("training must use IDs 0..124")
    heldout = _ids(manifest.get("evaluation_ids"), "evaluation_ids", EVAL_COUNT)
    val = _ids(manifest.get("val_json_ids"), "val_json_ids", EVAL_COUNT + 1)
    if heldout[0] <= train[-1] or val[:-1] != heldout:
        raise ValueError("held-out IDs must follow training and match val_json_ids[:-1]")
    return manifest


def load_manifest(path):
    return validate_manifest(json.loads(Path(path).read_text()))


def validate_data_split(data, manifest):
    """Check exact native transforms in the caller's private dataset wrapper."""
    validate_manifest(manifest)
    for name, expected in (
        ("train", manifest["train_ids"]),
        ("val", manifest["val_json_ids"]),
    ):
        frames = json.loads((Path(data) / f"transforms_{name}.json").read_text())["frames"]
        actual = [f["img_id"] for f in frames]
        _ids(actual, f"transforms_{name}.json", len(expected))
        if actual != expected:
            raise ValueError(f"transforms_{name}.json does not match the predeclared split")


def expected_evaluation_ids(manifest=None):
    if manifest is None:
        return list(range(DEFAULT_EVAL_START, DEFAULT_EVAL_START + EVAL_COUNT))
    return list(validate_manifest(manifest)["evaluation_ids"])


def validate_raw_export(path, expected):
    """Require exactly the same explicit IDs and raw lossless file names."""
    actual = json.loads((Path(path) / "ids.json").read_text())
    _ids(actual, "raw render IDs", EVAL_COUNT)
    if actual != expected:
        raise ValueError("raw render IDs differ from the predeclared holdout")
    expected_names = {f"{kind}_{i}.png" for i in expected for kind in ("pred", "gt")}
    if {p.name for p in Path(path).glob("*.png")} != expected_names:
        raise ValueError("raw render files do not match the predeclared holdout")
    if any(not (Path(path) / name).is_file() for name in expected_names):
        raise ValueError("raw render file is missing or not a regular file")
