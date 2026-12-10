"""Loop adapter (recurrent-depth) for Qwen3.5-architecture models, ported from upstream MLX LoopedQwen38 (bm-918)."""

from .model import LoopConfig, LoopedModel
from .modules import CrossPassMixer, LoRALinear, RMSNorm, WorkspaceEntry, rms_match

__all__ = ["CrossPassMixer", "LoRALinear", "LoopConfig", "LoopedModel", "RMSNorm", "WorkspaceEntry", "rms_match"]
