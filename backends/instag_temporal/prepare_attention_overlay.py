"""Add optional residual attention checkpoints to an isolated native InsTaG clone.

Run only on an explicitly prepared copy of the native scripts (the original
checkout and existing outputs are never changed). This is a narrow source
overlay, not a replacement for native InsTaG or a vendored copy of it.
"""
from __future__ import annotations
import argparse
import ast
from pathlib import Path


def replace_once(text: str, needle: str, replacement: str) -> str:
    if text.count(needle) != 1:
        raise RuntimeError(f"expected exactly one source anchor: {needle[:100]!r}")
    return text.replace(needle, replacement, 1)


TRAIN_LOAD = "    motion_net_mouth.load_state_dict(motion_params)\n"
TRAIN_SAVE = '                torch.save(ckpt, scene.model_path + "/chkpnt_fuse_latest" + ".pth")\n'
TRAIN_STEP = "                gaussians_mouth.optimizer.zero_grad(set_to_none = True)\n"
RENDER_LOAD = "        gaussians_mouth.restore(model_mouth_params, None)\n"

TRAIN_INIT_BLOCK = """
    # Optional TemporalTalk-inspired residual attention; old checkpoints load
    # before hooks are installed. No new keys enter the motion state dict.
    import os as _hybrid_os
    hybrid_attention = _hybrid_os.environ.get("HYBRID_TEMPORAL_ATTN", "0") == "1"
    hybrid_adapter_handles = None
    hybrid_adapter_optimizer = None
    if hybrid_attention:
        from temporal_bridge_runtime import create_adapter_pair, save_adapter_pair
        hybrid_adapter_handles, hybrid_adapter_optimizer = create_adapter_pair(
            motion_net, motion_net_mouth, learning_rate=float(
                _hybrid_os.environ.get("HYBRID_ADAPTER_LR", "0.0005")),
            seed=int(_hybrid_os.environ.get("HYBRID_ADAPTER_SEED", "0")),
            mode=_hybrid_os.environ.get("HYBRID_ATTENTION_MODE", "paper_residual"))
"""
TRAIN_SAVE_BLOCK = """
                if hybrid_attention:
                    save_adapter_pair(
                        hybrid_adapter_handles,
                        scene.model_path + "/chkpnt_fuse_latest.pth",
                        scene.model_path + "/temporal_adapters_latest.pth",
                        iteration)
"""
TRAIN_STEP_BLOCK = """
                if hybrid_attention:
                    hybrid_adapter_optimizer.step()
                    hybrid_adapter_optimizer.zero_grad(set_to_none=True)
"""
RENDER_BLOCK = """
        # Evaluation must load the sidecar corresponding to this exact fuse ckpt.
        import os as _hybrid_os
        hybrid_attention = _hybrid_os.environ.get("HYBRID_TEMPORAL_ATTN", "0") == "1"
        if hybrid_attention:
            from temporal_bridge_runtime import load_adapter_pair
            hybrid_adapter_handles = load_adapter_pair(
                motion_net, motion_net_mouth,
                os.path.join(dataset.model_path, "chkpnt_fuse_latest.pth"),
                os.path.join(dataset.model_path, "temporal_adapters_latest.pth"))
"""


def patch_training(text: str) -> str:
    if "hybrid_attention" in text:
        raise RuntimeError("attention overlay already present")
    text = replace_once(text, TRAIN_LOAD, TRAIN_LOAD + TRAIN_INIT_BLOCK)
    text = replace_once(text, TRAIN_SAVE, TRAIN_SAVE + TRAIN_SAVE_BLOCK)
    text = replace_once(text, TRAIN_STEP, TRAIN_STEP + TRAIN_STEP_BLOCK)
    ast.parse(text)
    return text


def patch_render(text: str) -> str:
    if "hybrid_attention" in text:
        raise RuntimeError("attention overlay already present")
    text = replace_once(text, RENDER_LOAD, RENDER_LOAD + RENDER_BLOCK)
    ast.parse(text)
    return text


def main() -> None:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native-clone", type=Path, required=True)
    parser.add_argument("--apply", action="store_true",
                        help="otherwise checks all anchors and syntax only")
    args=parser.parse_args()
    clone=args.native_clone.resolve()
    # Refuse to patch unknown working directories. Caller creates marker only
    # after construction of an isolated disposable clone with private output.
    marker=clone/".hybrid_disposable_native_clone"
    if not marker.is_file():
        raise RuntimeError("missing disposable-clone marker; refusing to patch")
    files=[clone/"train_fuse_con.py", clone/"synthesize_fuse.py"]
    funcs=[patch_training, patch_render]
    replacements=[func(path.read_text()) for path,func in zip(files, funcs)]
    if args.apply:
        for path in files:
            if path.is_symlink() or path.with_suffix(".py.orig").exists():
                raise RuntimeError(f"unsafe native source path: {path}")
        for path, replacement in zip(files, replacements):
            path.with_suffix(".py.orig").write_bytes(path.read_bytes())
            path.write_text(replacement)
        print("HYBRID_ATTENTION_OVERLAY_APPLIED")
    else:
        print("HYBRID_ATTENTION_OVERLAY_PREFLIGHT_PASS")


if __name__=="__main__":
    main()
