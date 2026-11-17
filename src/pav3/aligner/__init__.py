"""PAV pairwise sequence aligner.

Aligns sequences inside PAV (e.g. filling gaps between fragmented alignment records) using PAV's alignment score
model. This is separate from the external whole-assembly aligner (minimap2 or lra) selected by the ``aligner``
parameter.
"""

__all__ = [
    'core',
    'DEFAULT_MAX_CELLS',
    'AlignMode',
    'AlignResult',
    'AlignSizeError',
    'PAVAligner',
]

from . import core
from .core import (
    DEFAULT_MAX_CELLS,
    AlignMode,
    AlignResult,
    AlignSizeError,
    PAVAligner,
)
