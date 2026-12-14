"""Evidence-source test-time scaling for multimodal PCB reasoning."""

from .config import EviScaleConfig, TokenBudgets

__all__ = ["EviScaleConfig", "TokenBudgets"]

# Compatibility with previously distributed clients.
AHAConfig = EviScaleConfig
