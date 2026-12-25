"""Runtime integration helpers for the optional native InsTaG attention path."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Any
import torch

from temporal_bridge import TemporalAudioAdapter, PaperTemporalPoolingAdapter


def sha256_file(path: str | Path) -> str:
    digest=hashlib.sha256()
    with open(path,"rb") as stream:
        for block in iter(lambda: stream.read(1024*1024),b""):
            digest.update(block)
    return digest.hexdigest()


def _make_adapter(motion, heads: int, seed: int, mode: str):
    pool=motion.audio_att_net
    dim=int(pool.dim_aud)
    # Construct only on CPU; restore native CPU RNG regardless of exceptions.
    # CUDA receives parameters by deterministic transfer, not initialization.
    state=torch.random.get_rng_state()
    try:
        torch.random.default_generator.manual_seed(seed)
        adapter=(PaperTemporalPoolingAdapter(dim,heads,seq_len=int(pool.seq_len))
                 if mode=="paper_residual" else TemporalAudioAdapter(dim,heads))
    finally:
        torch.random.set_rng_state(state)
    p=next(pool.parameters())
    adapter=adapter.to(device=p.device,dtype=p.dtype)

    if mode=="paper_residual":
        def post_hook(_module,args,output):
            if len(args)!=1:
                raise ValueError("expected one audio-token argument")
            residual=adapter(args[0])
            if output.shape!=residual.shape:
                raise ValueError("native pooling/adapter output mismatch")
            return output+residual
        return adapter,pool.register_forward_hook(post_hook)

    def pre_hook(_module,args):
        if len(args)!=1:
            raise ValueError("expected one audio-token argument")
        return (adapter(args[0]),)
    return adapter,pool.register_forward_pre_hook(pre_hook)


def _make_pair(face, mouth, seed: int, heads: int=4, mode: str="paper_residual") -> dict[str,Any]:
    if mode not in ("paper_residual","token_residual"):
        raise ValueError("unknown attention adapter mode")
    fa, fh=_make_adapter(face,heads,seed,mode)
    try:
        ma,mh=_make_adapter(mouth,heads,seed+1,mode)
    except BaseException:
        fh.remove()
        raise
    return {"face":fa,"mouth":ma,"handles":[fh,mh],"heads":heads,"seed":seed,"mode":mode}


def remove_adapter_pair(pair: dict[str,Any]) -> None:
    for handle in pair["handles"]:
        handle.remove()


def create_adapter_pair(face, mouth, learning_rate: float, seed: int=0, heads: int=4, mode: str="paper_residual"):
    if learning_rate<=0:
        raise ValueError("adapter LR must be positive")
    pair=_make_pair(face,mouth,seed,heads,mode)
    params=list(pair["face"].parameters())+list(pair["mouth"].parameters())
    return pair,torch.optim.AdamW(params, lr=learning_rate,
                                  betas=(.9,.99),eps=1e-8,weight_decay=.01)


def save_adapter_pair(pair: dict[str,Any], fuse_path: str, sidecar: str,
                      iteration: int) -> None:
    checkpoint={
        "version":2, "fuse_sha256":sha256_file(fuse_path),
        "iteration":int(iteration),"seed":pair["seed"],"heads":pair["heads"],
        "mode":pair["mode"],
        "face":pair["face"].state_dict(),"mouth":pair["mouth"].state_dict(),
    }
    path=Path(sidecar)
    tmp=path.with_name(path.name + f".{os.getpid()}.tmp")
    if tmp.exists():
        raise RuntimeError("adapter checkpoint temporary path already exists")
    torch.save(checkpoint,tmp)
    os.replace(tmp,path)
    print("HYBRID_ADAPTER_SAVED",iteration,sha256_file(path),flush=True)


def load_adapter_pair(face,mouth,fuse_path: str,sidecar: str):
    data=torch.load(sidecar,map_location="cpu",weights_only=True)
    if data.get("version") not in (1,2) or data.get("fuse_sha256")!=sha256_file(fuse_path):
        raise RuntimeError("adapter sidecar does not match exact native fuse checkpoint")
    pair=_make_pair(face,mouth,int(data["seed"]),int(data["heads"]),data.get("mode","token_residual"))
    try:
        for name in ("face","mouth"):
            pair[name].load_state_dict(data[name],strict=True)
            pair[name].eval()
    except BaseException:
        remove_adapter_pair(pair)
        raise
    print("HYBRID_ADAPTER_LOADED",data["iteration"],sha256_file(sidecar),flush=True)
    return pair
