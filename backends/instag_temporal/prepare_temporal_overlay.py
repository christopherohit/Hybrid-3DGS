"""Optional adjacent-frame temporal-supervision overlay for native InsTaG.

Applies only to a disposable native source copy; preserves original source.
Default TEMPORAL_MODE=off retains native behavior. Experimental control mode
rerenders the same predecessor as temporal arms but adds no loss.
"""
from __future__ import annotations
import argparse
import ast
from pathlib import Path


SETUP="""    # Hybrid-3DGS temporal experiment, independent of attention overlay.
    import os as _temporal_os
    from temporal_bridge import masked_temporal_delta
    temporal_mode = _temporal_os.environ.get("TEMPORAL_MODE", "off")
    if temporal_mode not in ("off", "control", "raw", "gt_delta"):
        raise ValueError("unknown TEMPORAL_MODE")
    temporal_active = temporal_mode != "off"
    temporal_weight = float(_temporal_os.environ.get("TEMPORAL_WEIGHT", ".1"))
    temporal_fraction = float(_temporal_os.environ.get("TEMPORAL_DELAY_FRACTION", ".1"))
    temporal_ramp_fraction = float(_temporal_os.environ.get("TEMPORAL_RAMP_FRACTION", ".15"))
    if not (0 <= temporal_weight < float("inf") and 0 <= temporal_fraction < 1
            and 0 <= temporal_ramp_fraction <= 1):
        raise ValueError("invalid temporal configuration")
    temporal_start = int(opt.iterations * temporal_fraction)
    temporal_ramp = max(1,int(opt.iterations * temporal_ramp_fraction))
    temporal_cameras = scene.getTrainCameras() if temporal_active else []
    temporal_by_id = {int(c.talking_dict["img_id"]): c for c in temporal_cameras}
    if len(temporal_by_id) != len(temporal_cameras):
        raise ValueError("duplicate training frame IDs")
    temporal_calls = 0
    temporal_anchors = []
"""
BODY="""        # All matched arms use the same anchor/predecessor compute schedule.
        if temporal_active:
            frame_id = int(viewpoint_cam.talking_dict["img_id"])
            temporal_anchors.append(frame_id)
            previous = temporal_by_id.get(frame_id-1)
            if previous is not None and iteration > temporal_start:
                with torch.no_grad(), torch.random.fork_rng(devices=[torch.cuda.current_device()]):
                    pf = render_motion(previous, gaussians, motion_net, pipe, background, align=True)
                    pm = render_motion_mouth_con(previous, gaussians_mouth, motion_net_mouth,
                                                  gaussians, motion_net, pipe, background, align=True)
                    pa, pma = pf["alpha"], pm["alpha"]
                    pmi = pm["render"] - background[:,None,None]*(1-pma) + previous.background.cuda()/255.*(1-pma)
                    prev = pf["render"] - background[:,None,None]*(1-pa) + pmi*(1-pa)
                    prev_gt = previous.original_image.cuda()/255.
                    prev_mask = torch.as_tensor(previous.talking_dict["face_mask"]).cuda().bool() | torch.as_tensor(previous.talking_dict["mouth_mask"]).cuda().bool()
                current_mask = face_mask.bool() | mouth_mask.bool()
                raw = masked_temporal_delta(image,prev,gt_image,prev_gt,current_mask,
                                             gt_relative=False,channel_mean=False)
                gt_delta = masked_temporal_delta(image,prev,gt_image,prev_gt,current_mask,prev_mask,
                                                  gt_relative=True,channel_mean=True)
                if not (torch.isfinite(raw).item() and torch.isfinite(gt_delta).item()):
                    raise RuntimeError("nonfinite temporal objective")
                if temporal_mode == "raw":
                    loss = loss + temporal_weight*raw
                elif temporal_mode == "gt_delta":
                    ramp = min(1.,(iteration-temporal_start)/temporal_ramp)
                    loss = loss + temporal_weight*ramp*gt_delta
                temporal_calls += 1
                if iteration % 100 == 0:
                    print("TEMPORAL",iteration,frame_id,temporal_mode,temporal_calls,float(raw.detach()),float(gt_delta.detach()),flush=True)
            if iteration == opt.iterations:
                print("TEMPORAL_TRACE",len(temporal_anchors),temporal_calls,",".join(map(str,temporal_anchors)),flush=True)
"""


def patch_training(text: str)->str:
    if "temporal_active" in text or "raw_temporal" in text:
        raise RuntimeError("source already contains temporal experiment")
    anchor1="    viewpoint_stack = None"
    anchor2="        loss.backward()"
    if text.count(anchor1)!=1 or text.count(anchor2)!=1:
        raise RuntimeError("native source anchors not unique")
    result=text.replace(anchor1,SETUP+anchor1,1).replace(anchor2,BODY+anchor2,1)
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
    native=clone/"train_fuse_con.py"
    patched=patch_training(native.read_text())
    if a.apply:
        backup=native.with_suffix(".py.temporal.orig")
        if native.is_symlink() or backup.exists():
            raise RuntimeError("unsafe native source path or existing overlay")
        backup.write_bytes(native.read_bytes())
        native.write_text(patched)
        print("HYBRID_TEMPORAL_OVERLAY_APPLIED")
    else:
        print("HYBRID_TEMPORAL_OVERLAY_PREFLIGHT_PASS")


if __name__=="__main__":
    main()
