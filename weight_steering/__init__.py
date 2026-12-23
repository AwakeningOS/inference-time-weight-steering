"""Forward-Only Weight Modulation and Inference-Time Weight Steering for a Frozen Transformer."""

from .controller import WeightController
from .host import HostModel
from .steerer import StaticShiftResult, SteeredLM, SteeringResult, configure_deterministic_runtime

__all__ = [
    "SteeredLM",
    "SteeringResult",
    "StaticShiftResult",
    "HostModel",
    "WeightController",
    "configure_deterministic_runtime",
]
__version__ = "0.2.0"
