"""Causal market-regime allocation library.

Public objects are imported lazily by callers. This package root only
documents the module layout so ``python 01_code/main.py`` can resolve
``core`` when ``01_code`` is on ``sys.path``.
"""

__all__ = [
    "data_loader",
    "dynamic_allocator",
    "feature_engineering",
    "purged_cv",
    "regime_models",
    "validation_metrics",
]
