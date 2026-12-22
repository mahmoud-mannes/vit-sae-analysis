"""Dense prediction with frozen heads. See README.md."""

from .backbones import MODELS, Backbone, load_backbone
from .suite import TASKS, applied, compare, do_dense_prediction, fit_heads, load_heads

__all__ = [
    "MODELS",
    "TASKS",
    "Backbone",
    "applied",
    "compare",
    "do_dense_prediction",
    "fit_heads",
    "load_backbone",
    "load_heads",
]
