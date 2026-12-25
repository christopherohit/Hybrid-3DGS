"""TemporalTalk-inspired transfer components for an external 3DGS runtime.

These are independently implemented adaptation components, not the original
paper's recovered training code.  Keep the legacy render backend unchanged.
"""
from __future__ import annotations

import math
from contextlib import contextmanager

import torch
from torch import Tensor, nn


class TemporalAudioAdapter(nn.Module):
    """Apply a residual multihead self-attention block to [B,T,D] audio tokens.

    The original audio pooling remains in place.  Zero initialization of the
    output projection gives exact identity at initialization, even with the
    pretrained pooling weights, while output projection gradients are nonzero.
    The caller must optimize adapter.parameters() and save them separately.
    No additional frame beyond the existing audio input window is consumed.
    """
    def __init__(self, dim: int, heads: int = 4):
        super().__init__()
        if dim <= 0 or heads <= 0 or dim % heads:
            raise ValueError("dim must be positive and divisible by heads")
        self.dim = dim
        self.norm = nn.LayerNorm(dim)
        self.attention = nn.MultiheadAttention(dim, heads, dropout=0.0,
                                              batch_first=True, bias=True)
        nn.init.zeros_(self.attention.out_proj.weight)
        nn.init.zeros_(self.attention.out_proj.bias)

    def forward(self, tokens: Tensor) -> Tensor:
        if tokens.ndim != 3 or tokens.shape[-1] != self.dim:
            raise ValueError(f"expected [B,T,{self.dim}] audio tokens")
        normalized = self.norm(tokens)
        update, _ = self.attention(normalized, normalized, normalized,
                                   need_weights=False)
        return tokens + update


class PaperTemporalPoolingAdapter(nn.Module):
    """Paper-inspired Transformer encoder and learnable-query audio pooling.

    The paper uses 8 tokens, d_model=64, four heads and one encoder. This
    transfer adapts a native audio dimension D into 64, then projects the
    query-pooled result back into D. The final projection is zero-initialized
    so the *residual* transfer starts from the exact existing motion prior.
    It is distinct from a full replacement of convolutional pooling.
    FFN width 128 and no dropout are explicit transfer choices.
    """
    def __init__(self, input_dim: int, heads: int=4, d_model: int=64,
                 seq_len: int=8, ffn_dim: int=128):
        super().__init__()
        if d_model % heads or d_model % 2 or seq_len<=0 or input_dim<=0:
            raise ValueError("invalid embedding dimensions")
        self.input_dim=input_dim
        self.seq_len=seq_len
        self.input_projection=nn.Linear(input_dim,d_model)
        positions=torch.arange(seq_len,dtype=torch.float32).unsqueeze(1)
        inv_freq=torch.exp(torch.arange(0,d_model,2,dtype=torch.float32)
                           * (-math.log(10000.)/d_model))
        pos=torch.zeros(1,seq_len,d_model)
        pos[0,:,0::2]=torch.sin(positions*inv_freq)
        pos[0,:,1::2]=torch.cos(positions*inv_freq)
        self.register_buffer("position_encoding",pos)
        self.encoder=nn.TransformerEncoderLayer(
            d_model=d_model,nhead=heads,dim_feedforward=ffn_dim,
            dropout=0.0,activation="relu",batch_first=True)
        self.query=nn.Parameter(torch.empty(1,1,d_model))
        nn.init.normal_(self.query,mean=0.,std=.02)
        self.query_attention=nn.MultiheadAttention(d_model,heads,dropout=0.0,
                                                   batch_first=True)
        self.output_projection=nn.Linear(d_model,input_dim)
        nn.init.zeros_(self.output_projection.weight)
        nn.init.zeros_(self.output_projection.bias)

    def forward(self,tokens:Tensor)->Tensor:
        if tokens.ndim!=3 or tokens.shape[1:] != (self.seq_len,self.input_dim):
            raise ValueError(f"expected [B,{self.seq_len},{self.input_dim}] tokens")
        x=self.input_projection(tokens)
        x=self.encoder(x+self.position_encoding.to(dtype=x.dtype))
        q=self.query.expand(tokens.shape[0],-1,-1)
        pooled,_=self.query_attention(q,x,x,need_weights=False)
        return self.output_projection(pooled[:,0,:])


@contextmanager
def audio_adapter_hook(pool: nn.Module, adapter: TemporalAudioAdapter):
    """Temporarily adapt the input to an existing audio-pooling module.

    The base checkpoint remains unchanged; return the adapter as a separate
    checkpoint and register its parameters with the optimizer explicitly.
    """
    def pre_hook(_module, args):
        if len(args) != 1:
            raise ValueError("audio pool must accept one [B,T,D] tensor")
        return (adapter(args[0]),)

    handle = pool.register_forward_pre_hook(pre_hook)
    try:
        yield
    finally:
        handle.remove()


def masked_temporal_delta(
    prediction: Tensor,
    previous_prediction: Tensor,
    target: Tensor,
    previous_target: Tensor,
    mask: Tensor,
    previous_mask: Tensor | None = None,
    *,
    stop_gradient: bool = True,
    gt_relative: bool = True,
    channel_mean: bool | None = None,
) -> Tensor:
    """Masked L1 adjacent-frame difference loss on [B,C,H,W] or [C,H,W].

    Use only adjacent frames from the same training video.  In the default
    GT-relative adaptation, penalize the mismatch in true image motion rather
    than penalizing all motion; this avoids encouraging a stationary face.
    Previous prediction is detached by default per stop-gradient design.
    Intersect masks when both frame masks are available.  Empty intersections
    return differentiable zero; no global frame history is retained.
    """
    if prediction.ndim not in (3, 4):
        raise ValueError("expected CHW or BCHW rendered image")
    if not (prediction.shape == previous_prediction.shape == target.shape
            == previous_target.shape):
        raise ValueError("prediction/target tensors must have identical shape")
    if prediction.ndim == 3:
        prediction = prediction.unsqueeze(0)
        previous_prediction = previous_prediction.unsqueeze(0)
        target = target.unsqueeze(0)
        previous_target = previous_target.unsqueeze(0)
        if mask.ndim == 2:
            mask = mask.unsqueeze(0)
        if previous_mask is not None and previous_mask.ndim == 2:
            previous_mask = previous_mask.unsqueeze(0)
    expected_mask_shape = (prediction.shape[0], *prediction.shape[-2:])
    if mask.shape != expected_mask_shape:
        raise ValueError(f"expected BHW mask: {expected_mask_shape}")
    mask = mask.to(device=prediction.device, dtype=torch.bool)
    if previous_mask is not None:
        if previous_mask.shape != expected_mask_shape:
            raise ValueError("previous mask must have same BHW shape")
        mask = mask & previous_mask.to(device=prediction.device, dtype=torch.bool)
    previous = previous_prediction.detach() if stop_gradient else previous_prediction
    residual = prediction - previous
    if gt_relative:
        residual = residual - (target.detach() - previous_target.detach())
    # Mask with where, not multiplication: NaNs outside valid mask are ignored.
    residual = torch.where(mask.unsqueeze(1), residual,
                           torch.zeros((), device=residual.device,
                                       dtype=residual.dtype))
    # Published raw RGB L1 sums channels per valid pixel. The new
    # GT-relative variant uses channel mean by default.
    if channel_mean is None:
        channel_mean = gt_relative
    denom = (mask.sum() * (prediction.shape[1] if channel_mean else 1)).clamp_min(1).to(dtype=torch.float32)
    # FP16 summation can overflow at full video frame size. Accumulate FP32.
    return residual.abs().sum(dtype=torch.float32) / denom


def delayed_temporal_weight(step: int, weight: float, start: int,
                            ramp: int = 0) -> float:
    """Activation after warmup, optionally linearly ramping over ramp steps."""
    if min(step, start, ramp) < 0 or weight < 0 or not math.isfinite(weight):
        raise ValueError("nonnegative finite step, start, ramp, weight required")
    if step < start:
        return 0.0
    if ramp == 0:
        return weight
    return weight * min(1.0, (step - start + 1) / ramp)


def linear_warmup_cosine(step: int, total: int, warmup: int,
                         min_ratio: float = 0.0) -> float:
    """Optional paper-inspired LR schedule; isolate it in separate ablation."""
    if not (total > 0 and 0 <= warmup < total and step >= 0
            and 0 <= min_ratio <= 1):
        raise ValueError("invalid schedule")
    if warmup and step < warmup:
        return (step + 1) / warmup
    progress = min(1.0, (step - warmup) / (total - warmup))
    return min_ratio + (1-min_ratio) * (1 + math.cos(math.pi * progress)) / 2
