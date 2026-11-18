"""PAV pairwise sequence aligner.

Aligns sequences inside PAV (e.g. filling gaps between fragmented alignment records) using PAV's alignment score
model. This is separate from the external whole-assembly aligner (minimap2 or lra) selected by the ``aligner``
parameter. Reference minimap2 indexes for mapping query segments with mappy are in :mod:`pav3.aligner.mmi`.
"""

__all__ = [
    'core',
    'mmi',
    'DEFAULT_MAX_CELLS',
    'AlignMode',
    'AlignResult',
    'AlignSizeError',
    'PAVAligner',
]

from . import core, mmi
from .core import (
    DEFAULT_MAX_CELLS,
    AlignMode,
    AlignResult,
    AlignSizeError,
    PAVAligner,
)
