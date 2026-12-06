"""Custom CUDA training kernels for Ling-3.0-tiny & Qwen4-35B-A3B (CUDA sources in csrc/)."""
from . import _ext
from .routing import fused_route_and_pack, fused_softmax_route_and_pack
from .moe import (
    ExpertsPack,
    fused_moe_forward,
    fused_softmax_moe_forward,
    mmq_moe_forward_eval,
    pack_int8_experts,
    pack_gguf_experts,
    pack_bf16_experts,
)
from .loss import fused_pack_loss, fused_lm_head_loss

__all__ = [
    "_ext",
    "ExpertsPack",
    "fused_route_and_pack",
    "fused_softmax_route_and_pack",
    "fused_moe_forward",
    "fused_softmax_moe_forward",
    "mmq_moe_forward_eval",
    "pack_int8_experts",
    "pack_gguf_experts",
    "pack_bf16_experts",
    "fused_pack_loss",
    "fused_lm_head_loss",
]
