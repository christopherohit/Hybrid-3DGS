import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from trial_protocol import (
    expected_evaluation_ids,
    load_manifest,
    validate_data_split,
    validate_manifest,
    validate_raw_export,
)
import prepare_face_temporal_overlay as overlay


def manifest(start=7699, seed=2):
    return {
        "seed": seed,
        "train_ids": list(range(125)),
        "evaluation_ids": list(range(start, start + 300)),
        "val_json_ids": list(range(start, start + 301)),
    }


def dump(path, obj):
    path.write_text(json.dumps(obj))


class TrialProtocolTests(unittest.TestCase):
    def test_existing_default_and_second_identity(self):
        self.assertEqual(expected_evaluation_ids(), list(range(6392, 6692)))
        self.assertEqual(expected_evaluation_ids(manifest()), list(range(7699, 7999)))

    def test_reject_invalid_splits_and_seeds(self):
        for key, value in (
            ("seed", True), ("seed", -1), ("seed", 2**32), ("seed", "2"),
            ("train_ids", list(range(1, 126))),
            ("evaluation_ids", list(range(100, 400))),
            ("evaluation_ids", [7699] * 300),
            ("evaluation_ids", list(range(7699, 7998)) + [8000]),
            ("val_json_ids", list(range(7699, 7999))),
        ):
            with self.subTest(key=key, value=str(value)[:50]):
                bad = manifest()
                bad[key] = value
                with self.assertRaises(ValueError):
                    validate_manifest(bad)
        bad = manifest()
        bad["train_ids"][0] = False  # bool compares equal to 0 but is not an ID
        with self.assertRaises(ValueError):
            validate_manifest(bad)

    def test_native_data_requires_exact_sentinel_and_split(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            m = manifest()
            for kind, ids in (("train", m["train_ids"]), ("val", m["val_json_ids"])):
                dump(root / f"transforms_{kind}.json", {"frames": [{"img_id": i} for i in ids]})
            validate_data_split(root, m)
            dump(root / "transforms_val.json", {"frames": [{"img_id": i} for i in m["evaluation_ids"]]})
            with self.assertRaises(ValueError):
                validate_data_split(root, m)

    def test_raw_export_rejects_gaps_wrong_ids_and_extra_missing_files(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            ids = expected_evaluation_ids(manifest())
            dump(root / "ids.json", ids)
            for i in ids:
                for kind in ("gt", "pred"):
                    (root / f"{kind}_{i}.png").touch()
            validate_raw_export(root, ids)
            dump(root / "ids.json", ids[:-1] + [8000])
            with self.assertRaises(ValueError):
                validate_raw_export(root, ids)
            dump(root / "ids.json", ids)
            with self.assertRaises(ValueError):
                validate_raw_export(root, expected_evaluation_ids())
            extra = root / "pred_1.png"
            extra.touch()
            with self.assertRaises(ValueError):
                validate_raw_export(root, ids)
            extra.unlink()
            (root / "gt_7699.png").unlink()
            with self.assertRaises(ValueError):
                validate_raw_export(root, ids)

    def test_seed_patch_exact_anchors_and_default(self):
        source = "def seed():\n    random.seed(0)\n    np.random.seed(0)\n    torch.manual_seed(0)\n"
        self.assertEqual(overlay.patch_seed(source, 0), source)
        self.assertEqual(
            overlay.patch_seed(source, 1),
            source.replace("seed(0)", "seed(1)"),
        )
        with self.assertRaises(RuntimeError):
            overlay.patch_seed(source.replace("    torch.manual_seed(0)\n", ""), 2)
        with self.assertRaises(RuntimeError):
            overlay.patch_seed(source + "    random.seed(0)\n", 2)

    def test_render_patch_only_edits_expected_assertion(self):
        source = "def export(actual):\n    assert actual==list(range(6392,6692)), actual\n    return actual\n"
        self.assertEqual(overlay.patch_render_ids(source, expected_evaluation_ids()), source)
        result = overlay.patch_render_ids(source, expected_evaluation_ids(manifest()))
        self.assertEqual(result, source.replace("6392,6692", "7699,7999"))
        with self.assertRaises(RuntimeError):
            overlay.patch_render_ids("pass", expected_evaluation_ids())

    def test_pinned_source_rejects_mismatch_and_external_symlink(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            clone = root / "clone"
            clone.mkdir()
            p = clone / "native.py"
            p.write_text("pass\n")
            digest = hashlib.sha256(p.read_bytes()).hexdigest()
            self.assertEqual(overlay.read_pinned(clone, "native.py", digest)[0], p)
            with self.assertRaises(RuntimeError):
                overlay.read_pinned(clone, "native.py", "0" * 64)
            p.unlink()
            outside = root / "outside.py"
            outside.write_text("pass\n")
            p.symlink_to(outside)
            with self.assertRaises(RuntimeError):
                overlay.read_pinned(clone, "native.py", digest)

    def test_pinned_source_rejects_hardlink(self):
        import os
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            original = root / "original.py"
            original.write_text("pass\n")
            clone = root / "clone"
            clone.mkdir()
            os.link(original, clone / "native.py")
            digest = hashlib.sha256(original.read_bytes()).hexdigest()
            with self.assertRaises(RuntimeError):
                overlay.read_pinned(clone, "native.py", digest)

    def test_overlay_cli_preflight_and_apply(self):
        import sys
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            clone = root / "clone"
            clone.mkdir()
            (clone / "utils").mkdir()
            (clone / ".hybrid_disposable_native_clone").touch()
            source = {
                "train_face.py": "def train():\n    viewpoint_stack = None\n    for iteration in range(1):\n        if iteration > motion_stop_iter:\n            pass\n        loss.backward()\n",
                "utils/general_utils.py": "def seed():\n    random.seed(0)\n    np.random.seed(0)\n    torch.manual_seed(0)\n",
                "synthesize_fuse.py": "def export(actual):\n    assert actual==list(range(6392,6692)), actual\n"
            }
            for name, contents in source.items():
                (clone / name).write_text(contents)
            data = root / "data"
            data.mkdir()
            m = manifest()
            path = root / "trial.json"
            dump(path, m)
            for kind, ids in (("train", m["train_ids"]), ("val", m["val_json_ids"])):
                dump(data / f"transforms_{kind}.json", {"frames": [{"img_id": i} for i in ids]})
            digests = [hashlib.sha256(v.encode()).hexdigest() for v in source.values()]
            argv = ["overlay", "--native-clone", str(clone), "--trial-manifest", str(path), "--native-data", str(data)]
            with patch.multiple(overlay, NATIVE_FACE_SHA=digests[0], NATIVE_SEED_SHA=digests[1], NATIVE_RENDER_SHA=digests[2]):
                with patch.object(sys, "argv", argv):
                    overlay.main()
                for name, contents in source.items():
                    self.assertEqual((clone / name).read_text(), contents)
                    self.assertFalse((clone / name).with_suffix(".py.temporal.orig").exists())
                with patch.object(sys, "argv", argv + ["--apply"]):
                    overlay.main()
            for name, contents in source.items():
                self.assertEqual((clone / name).with_suffix(".py.temporal.orig").read_text(), contents)
            self.assertIn("torch.manual_seed(2)", (clone / "utils/general_utils.py").read_text())
            self.assertIn("range(7699,7999)", (clone / "synthesize_fuse.py").read_text())

    def test_manifest_load(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "trial.json"
            dump(path, manifest())
            self.assertEqual(load_manifest(path), manifest())


if __name__ == "__main__":
    unittest.main()
