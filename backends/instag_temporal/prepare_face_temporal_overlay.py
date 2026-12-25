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

# SHA of the exact preexisting authorized native face source snapshot.
NATIVE_FACE_SHA = "c506253d21015b1e19b134922767c3e2a328ca80cc037d9e5a220dcea61d485e"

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


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--native-clone",type=Path,required=True)
    p.add_argument("--apply",action="store_true")
    a=p.parse_args()
    clone=a.native_clone.resolve()
    if not (clone/".hybrid_disposable_native_clone").is_file():
        raise RuntimeError("disposable-clone marker required")
    native=clone/"train_face.py"
    if native.is_symlink():
        raise RuntimeError("refusing symlinked native face source")
    existing=native.read_bytes()
    if hashlib.sha256(existing).hexdigest()!=NATIVE_FACE_SHA:
        raise RuntimeError("native face snapshot SHA mismatch; review source instead of bypassing the pin")
    patched=patch_training(existing.decode())
    if a.apply:
        backup=native.with_suffix(".py.temporal.orig")
        with backup.open("xb") as f:
            f.write(existing)
        native.write_text(patched)
        print("HYBRID_FACE_TEMPORAL_OVERLAY_APPLIED",hashlib.sha256(native.read_bytes()).hexdigest())
    else:
        print("HYBRID_FACE_TEMPORAL_OVERLAY_PREFLIGHT_PASS",hashlib.sha256(patched.encode()).hexdigest())


if __name__=="__main__":
    main()
