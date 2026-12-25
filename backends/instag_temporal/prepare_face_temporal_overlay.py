"""Opt-in face-stage TemporalTalk transfer for the exact audited native snapshot.

This is the same additive insertion used in the private matched face trial.
Do not redistribute native source or weights. Use only an authorized,
explicitly marked, disposable clone. The experiment uses exactly 125 train
frames and 10,000 scheduled face iterations, with an unchanged mouth and
fusion path. Default off preserves the native objective. No native source
is included in this module.
"""
from __future__ import annotations
import argparse
import ast
import hashlib
from pathlib import Path

from trial_protocol import load_manifest, validate_data_split

# SHA of the exact preexisting authorized native face source snapshot.
NATIVE_FACE_SHA = "c506253d21015b1e19b134922767c3e2a328ca80cc037d9e5a220dcea61d485e"
NATIVE_SEED_SHA = "953e88c85868226cb67c9ebcaad63b5ca4b001f636495e4e261de9ecba3366b6"
NATIVE_RENDER_SHA = "6fb828c98bece52f88caef404251f22ee6ff9a0fe4c07a3905ce6ac01363958b"


SETUP = """    # Matched face-stage TemporalTalk transfer (default off).
    temporal_mode = os.environ.get("TEMPORAL_MODE", "off")
    assert temporal_mode in ("off", "control", "raw", "gt_delta")
    temporal_active = temporal_mode != "off"
    temporal_by_id = {int(c.talking_dict['img_id']): c for c in scene.getTrainCameras()} if temporal_active else {}
    if temporal_active:
        assert sorted(temporal_by_id) == list(range(125)), "pilot expects exactly 125 ordered IDs"
        assert opt.iterations == 10000, "predeclared 10k-step matched transfer"
    temporal_calls = 0
    temporal_anchors = []
"""
BODY = """        # Stop-gradient predecessor render on an actual earlier frame, no effects
        # on native anchor RNG, cache, or predecessor densification statistics.
        temporal_penalty = None
        if temporal_active:
            frame_id = int(viewpoint_cam.talking_dict['img_id'])
            temporal_anchors.append(frame_id)
            previous = temporal_by_id.get(frame_id - 1)
            if previous is not None and iteration > 1000:
                previous_cache = motion_net.cache
                try:
                    with torch.no_grad(), torch.random.fork_rng(devices=[torch.cuda.current_device()]):
                        previous_prediction = render_motion(previous, gaussians, motion_net, pipe, background, return_attn=False, personalized=False, align=(iteration >= warm_step or iteration > 1000))['render'].detach()
                        # The native face stream excludes oral interior/teeth.
                        # The mask is the current semantic skin region, not hair or torso.
                        current_mask = torch.as_tensor(viewpoint_cam.talking_dict['face_mask']).cuda().bool() & ~torch.as_tensor(viewpoint_cam.talking_dict['mouth_mask']).cuda().bool()
                        previous_gt = previous.original_image.cuda() / 255.0
                finally:
                    motion_net.cache = previous_cache
                # Clone before native loss modifies hair or mouth masking in-place.
                # Paper Eq1: sum RGB per masked pixel (not average channels).
                delta = image_white.clone() - previous_prediction
                raw = (delta.abs() * current_mask.unsqueeze(0)).sum() / current_mask.sum().clamp_min(1)
                # Distinct motion-preserving alternative: GT relative, same current mask,
                # same sum-RGB normalization and fixed coefficient, no post-test tuning.
                gt_delta = ((delta - (gt_image - previous_gt)).abs() * current_mask.unsqueeze(0)).sum() / current_mask.sum().clamp_min(1)
                if not torch.isfinite(raw) or not torch.isfinite(gt_delta):
                    raise RuntimeError("nonfinite temporal loss")
                if temporal_mode == "raw":
                    temporal_penalty = .1 * raw
                elif temporal_mode == "gt_delta":
                    temporal_penalty = .1 * gt_delta
                temporal_calls += 1
                if iteration % 500 == 0:
                    print(f'FACE_TEMPORAL {iteration} anchor={frame_id} raw={float(raw.detach()):.8f} gt_delta={float(gt_delta.detach()):.8f} mode={temporal_mode} calls={temporal_calls}', flush=True)
            if iteration == opt.iterations:
                print('TEMPORAL_TRACE', len(temporal_anchors), temporal_calls, ','.join(map(str,temporal_anchors)), flush=True)
"""


def patch_training(text: str) -> str:
    if "temporal_active" in text:
        raise RuntimeError("source already contains temporal transfer")
    anchors = ("    viewpoint_stack = None", "        if iteration > motion_stop_iter:", "        loss.backward()")
    if any(text.count(a) != 1 for a in anchors):
        raise RuntimeError("native source anchors not unique")
    a,b,c = anchors
    result = text.replace(a, SETUP+a).replace(b, BODY+b).replace(c,
        "        if temporal_penalty is not None:\n            loss = loss + temporal_penalty\n"+c)
    ast.parse(result)
    return result


def patch_seed(text: str, seed: int) -> str:
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("seed must be an integer in [0, 2**32)")
    lines = text.splitlines(keepends=True)
    for needle in ("random.seed(0)", "np.random.seed(0)", "torch.manual_seed(0)"):
        matched = [i for i, line in enumerate(lines) if line.strip() == needle]
        if len(matched) != 1:
            raise RuntimeError("native seed anchor must occur exactly once: " + needle)
        i = matched[0]
        lines[i] = lines[i].replace("(0)", f"({seed})")
    result = "".join(lines)
    ast.parse(result)
    return result


def patch_render_ids(text: str, ids: list[int]) -> str:
    # Change only the expected-ID assertion in the exact audited raw exporter.
    # Native rendering, pixels, and camera scheduling are not modified.
    needle = "assert actual==list(range(6392,6692)), actual"
    if text.count(needle) != 1:
        raise RuntimeError("native raw-render ID anchor must occur exactly once")
    result = text.replace(needle, f"assert actual==list(range({ids[0]},{ids[-1] + 1})), actual")
    ast.parse(result)
    return result


def read_pinned(clone, relative, digest):
    path = clone / relative
    if path.is_symlink() or not path.resolve().is_relative_to(clone):
        raise RuntimeError("refusing symlinked or external native source path")
    if path.stat().st_nlink != 1:
        raise RuntimeError("refusing hardlinked native source path")
    original = path.read_bytes()
    if hashlib.sha256(original).hexdigest() != digest:
        raise RuntimeError(f"native {relative} snapshot SHA mismatch; review source instead of bypassing the pin")
    return path, original


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--native-clone", type=Path, required=True)
    p.add_argument("--apply", action="store_true")
    p.add_argument("--trial-manifest", type=Path, help="fixed multi-seed/identity trial split")
    p.add_argument("--native-data", type=Path, help="private native dataset wrapper for manifest validation")
    a = p.parse_args()
    if (a.trial_manifest is None) != (a.native_data is None):
        p.error("--trial-manifest and --native-data must be provided together")
    clone = a.native_clone.resolve()
    if not (clone / ".hybrid_disposable_native_clone").is_file():
        raise RuntimeError("disposable-clone marker required")
    native, existing = read_pinned(clone, "train_face.py", NATIVE_FACE_SHA)
    changes = [(native, existing, patch_training(existing.decode()).encode())]
    if a.trial_manifest:
        manifest = load_manifest(a.trial_manifest)
        validate_data_split(a.native_data, manifest)
        utils, original = read_pinned(clone, "utils/general_utils.py", NATIVE_SEED_SHA)
        changes.append((utils, original, patch_seed(original.decode(), manifest["seed"]).encode()))
        render, original = read_pinned(clone, "synthesize_fuse.py", NATIVE_RENDER_SHA)
        changes.append((render, original, patch_render_ids(original.decode(), manifest["evaluation_ids"]).encode()))
        print("TRIAL_PROTOCOL", "seed", manifest["seed"], "heldout", manifest["evaluation_ids"][0], manifest["evaluation_ids"][-1])
    changed = [(path, before, after) for path, before, after in changes if before != after]
    if a.apply:
        # Check all destinations before writing any originals/backups.
        for path, _, _ in changed:
            backup = path.with_suffix(".py.temporal.orig")
            if backup.exists() or backup.is_symlink():
                raise FileExistsError(backup)
        for path, before, _ in changed:
            with path.with_suffix(".py.temporal.orig").open("xb") as f:
                f.write(before)
        for path, _, after in changed:
            path.write_bytes(after)
    label = "HYBRID_FACE_TEMPORAL_OVERLAY_APPLIED" if a.apply else "HYBRID_FACE_TEMPORAL_OVERLAY_PREFLIGHT_PASS"
    print(label, hashlib.sha256(changes[0][2]).hexdigest())
    for path, _, after in changes[1:]:
        print("TRIAL_SOURCE_SHA", str(path.relative_to(clone)), hashlib.sha256(after).hexdigest())


if __name__=="__main__":
    main()
