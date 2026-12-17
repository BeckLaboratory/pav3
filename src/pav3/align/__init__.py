"""Alignment handling routines."""

import importlib

__all__ = [
    'external',
    'features',
    'lcmodel',
    'lift',
    'merge',
    'records',
    'remap',
    'tables',
    'trim',
]

for name in __all__:
    globals()[name] = importlib.import_module(f'.{name}', package=__name__)
