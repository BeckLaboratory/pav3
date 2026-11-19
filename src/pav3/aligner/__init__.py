"""PAV pairwise sequence aligner.

Aligns sequences inside PAV (e.g. filling gaps between fragmented alignment records) using PAV's alignment score
model. This is separate from the external whole-assembly aligner (minimap2 or lra) selected by the ``aligner``
parameter. Reference minimap2 indexes for mapping query segments with mappy are in :mod:`pav3.aligner.mmi`, and
seeding and mapping query segments with them (including genome-wide minimizer occurrence for repeats) is in
:mod:`pav3.aligner.seed`.
"""

__all__ = [
    'core',
    'mmi',
    'seed',
    'DEFAULT_MAX_CELLS',
    'AlignMode',
    'AlignResult',
    'AlignSizeError',
    'PAVAligner',
    'AlignSeed',
    'MinimizerOcc',
]

from . import core, mmi, seed
from .core import (
    DEFAULT_MAX_CELLS,
    AlignMode,
    AlignResult,
    AlignSizeError,
    PAVAligner,
)
from .seed import AlignSeed, MinimizerOcc
