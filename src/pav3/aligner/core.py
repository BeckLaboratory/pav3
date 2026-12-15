"""PAV pairwise aligner.

:class:`PAVAligner` aligns two sequences with the same affine score model PAV uses to score alignment records and
variants (:class:`agglovar.align.score.AffineScoreModel`), so alignments it produces score consistently with the rest of
PAV. Any number of affine gap pieces is supported.

Alignments are returned as :class:`AlignResult` objects, which mirror the fields of an alignment table record
(:const:`pav3.schema.ALIGN`) and can be converted to one with :meth:`AlignResult.to_row`.
"""

__all__ = [
    'DEFAULT_MAX_CELLS',
    'AlignMode',
    'AlignResult',
    'AlignSizeError',
    'PAVAligner',
]

from dataclasses import dataclass
from enum import StrEnum
from typing import Any, Optional

from agglovar.align import op
from agglovar.align.score import AffineScoreModel, ScoreModel
import numpy as np

from .. import const
from ..params import get_score_model
from . import _kernel

DEFAULT_MAX_CELLS: int = 200_000_000
"""Default maximum number of traceback cells for one alignment (one byte per cell for one or two gap pieces)."""


class AlignMode(StrEnum):
    """Alignment mode, which determines where an alignment may start and end.

    Bases outside the aligned interval are not part of the alignment (no operations), and in ``GLOBAL`` mode, there
    are none.
    """

    GLOBAL = 'global'
    """Both sequences end to end. Unaligned bases at either end become deletions (reference) or insertions (query)."""

    QGLOBAL = 'qglobal'
    """Query end to end, reference ends are free. Places a query sequence within a reference window."""

    LOCAL = 'local'
    """Both ends free on both sequences (Smith-Waterman). Finds the best partial match."""

    EXTEND = 'extend'
    """Both sequences start at their first base, and the alignment ends where it scores best (free end on both
    sequences). Extends an alignment from a fixed anchor, e.g. past the end of an alignment record."""


_BANDED_MODES: frozenset[AlignMode] = frozenset({AlignMode.GLOBAL, AlignMode.EXTEND})

_MODE_CODE: dict[AlignMode, int] = {
    AlignMode.GLOBAL: _kernel.MODE_GLOBAL,
    AlignMode.QGLOBAL: _kernel.MODE_QGLOBAL,
    AlignMode.LOCAL: _kernel.MODE_LOCAL,
    AlignMode.EXTEND: _kernel.MODE_EXTEND,
}


class AlignSizeError(ValueError):
    """Alignment requires more traceback cells than the aligner allows."""

    pass


@dataclass(frozen=True, eq=False)
class AlignResult:
    """A pairwise alignment.

    Coordinates are 0-based, half-open, and relative to the sequences given to the aligner (the query in the
    orientation it was given). Use :meth:`to_row` to translate to an alignment table record.

    :ivar pos: Reference start.
    :ivar end: Reference end.
    :ivar qry_pos: Query start.
    :ivar qry_end: Query end.
    :ivar op_arr: Alignment operations (n x 2, op_code/op_len columns). Contains only match ("="), mismatch ("X"),
        insertion ("I"), and deletion ("D") operations, no clipping.
    :ivar score: Alignment score. Equal to the score model's score of ``op_arr``.
    :ivar mode: Alignment mode.
    :ivar ref_seq_len: Length of the reference sequence given to the aligner.
    :ivar qry_seq_len: Length of the query sequence given to the aligner.
    """

    pos: int
    end: int
    qry_pos: int
    qry_end: int
    op_arr: np.ndarray
    score: float
    mode: AlignMode
    ref_seq_len: int
    qry_seq_len: int

    @property
    def align_ops(self) -> dict[str, list[int]]:
        """Alignment operations as an alignment table "align_ops" struct ("op_code" and "op_len" lists)."""
        return op.arr_to_row(self.op_arr)

    @property
    def is_empty(self) -> bool:
        """True if the alignment has no operations (e.g. no positive-scoring local alignment)."""
        return self.op_arr.shape[0] == 0

    def to_row(
            self,
            chrom: str,
            qry_id: str,
            *,
            ref_offset: int = 0,
            qry_offset: int = 0,
            is_rev: bool = False,
            qry_len: Optional[int] = None,
            **cols: Any,
    ) -> dict[str, Any]:
        """Get an alignment table record for this alignment.

        Fields set by the caller in an alignment table ("align_index", "qry_order", "mapq", "flags", "rg", and
        "alignment_source") are set to None and "filter" is an empty list. Any of these may be given in ``cols``,
        which may also add fields.

        :param chrom: Reference sequence name.
        :param qry_id: Query sequence name.
        :param ref_offset: Position of the first reference base given to the aligner on ``chrom``.
        :param qry_offset: Position of the first query base given to the aligner on ``qry_id`` in the original query
            orientation. If ``is_rev``, the query given to the aligner was the reverse complement of
            ``qry_id:qry_offset-(qry_offset + qry_seq_len)``.
        :param is_rev: True if the query given to the aligner was reverse complemented.
        :param qry_len: Length of the full query sequence. If given, hard-clipping operations are added for unaligned
            query bases at either end, as in an alignment table. If None, no clipping operations are added.
        :param cols: Additional fields for the record, which override the fields set by this method.

        :returns: An alignment record with the fields of :const:`pav3.schema.ALIGN` and "score".

        :raises ValueError: If the alignment is empty or ``qry_len`` is shorter than the aligned query end.
        """
        if self.is_empty:
            raise ValueError('Cannot convert an empty alignment to an alignment record')

        if is_rev:
            qry_pos = qry_offset + self.qry_seq_len - self.qry_end
            qry_end = qry_offset + self.qry_seq_len - self.qry_pos
        else:
            qry_pos = qry_offset + self.qry_pos
            qry_end = qry_offset + self.qry_end

        op_arr = self.op_arr

        if qry_len is not None:
            if qry_end > qry_len:
                raise ValueError(f'Query end exceeds the query length: {qry_end:,d} > {qry_len:,d}')

            op_arr = op.add_hard_clip(op_arr, qry_pos, qry_end, qry_len, is_rev)

        row: dict[str, Any] = {
            'chrom': chrom,
            'pos': int(self.pos) + ref_offset,
            'end': int(self.end) + ref_offset,
            'align_index': None,
            'filter': [],
            'qry_id': qry_id,
            'qry_pos': int(qry_pos),
            'qry_end': int(qry_end),
            'qry_order': None,
            'rg': None,
            'mapq': None,
            'is_rev': is_rev,
            'flags': None,
            'align_ops': op.arr_to_row(op_arr),
            'alignment_source': None,
            'score': float(self.score),
        }

        row.update(cols)

        return row

    def __repr__(self) -> str:
        """Get a string representation of this alignment."""
        return (
            f'AlignResult(ref={self.pos}-{self.end}, qry={self.qry_pos}-{self.qry_end}, '
            f'score={self.score}, n_ops={self.op_arr.shape[0]}, mode={self.mode.value})'
        )


class PAVAligner:
    """Pairwise aligner using a PAV affine score model.

    Alignment uses dynamic programming with Gotoh's affine-gap recurrences generalized to any number of affine gap
    pieces. Each gap is scored by its best piece, exactly as :meth:`agglovar.align.score.AffineScoreModel.gap` scores
    it, so the score of an alignment equals the score model's score of its operations. Bases are compared after
    converting to upper case, and any two identical characters match (including "N").

    Ties between alignments with the same score are broken in favor of match and mismatch operations at the end of
    the alignment, which places insertions and deletions at their leftmost position.

    Memory is one traceback cell per DP cell, one byte for one or two gap pieces (two bytes for up to six). Use
    ``band`` to limit global alignments to diagonals near the one connecting the two sequence ends, and extensions to
    diagonals near the one through the start of both sequences.

    :param score_model: Score model, a score model parameter string, or None for the default PAV score model. Must
        be an affine score model.
    :param mode: Default alignment mode.
    :param band: Default band width, or None to fill the full matrix. For global alignments, the diagonals allowed
        beyond those between the start and end diagonals; for extensions, the diagonals allowed on either side of the
        start diagonal. Only global alignments and extensions may be banded.
    :param max_cells: Maximum number of traceback cells for one alignment.

    :raises TypeError: If the score model is not an affine score model.
    :raises ValueError: If parameters are out of range.
    """

    score_model: AffineScoreModel
    mode: AlignMode
    band: Optional[int]
    max_cells: int

    def __init__(
            self,
            score_model: Optional[ScoreModel | str] = None,
            *,
            mode: AlignMode | str = AlignMode.GLOBAL,
            band: Optional[int] = None,
            max_cells: int = DEFAULT_MAX_CELLS,
    ) -> None:
        """Initialize the aligner."""
        if score_model is not None and not isinstance(score_model, (str, ScoreModel)):
            raise TypeError(f'Score model must be a ScoreModel, a parameter string, or None: {type(score_model)}')

        score_model = get_score_model(score_model)

        if not isinstance(score_model, AffineScoreModel):
            raise TypeError(f'PAVAligner requires an affine score model: {score_model!r}')

        self.score_model = score_model
        self.mode = AlignMode(mode)
        self.band = _check_band(band, self.mode)
        self.max_cells = int(max_cells)

        if self.max_cells < 1:
            raise ValueError(f'max_cells must be positive: {max_cells}')

        # Kernel parameters
        self._score_match = float(score_model.score_match)
        self._score_mismatch = float(score_model.score_mismatch)
        self._gap_open = np.array([gap_open for gap_open, _ in score_model.score_affine_gap], dtype=np.float64)
        self._gap_extend = np.array([gap_extend for _, gap_extend in score_model.score_affine_gap], dtype=np.float64)

        n_pieces = self._gap_open.shape[0]

        self._h_bits = (2 * n_pieces + 1).bit_length()  # H source codes: 0 .. 2k + 1
        tb_bits = self._h_bits + 2 * n_pieces  # H code and one extend bit per gap state

        if tb_bits <= 8:
            self._tb_dtype = np.uint8
        elif tb_bits <= 16:
            self._tb_dtype = np.uint16
        elif tb_bits <= 32:
            self._tb_dtype = np.uint32
        elif tb_bits <= 63:
            self._tb_dtype = np.uint64
        else:
            raise ValueError(f'Too many gap pieces in the score model: {n_pieces}')

    @classmethod
    def from_params(
            cls,
            match: float = const.DEFAULT_ALIGN_SCORE_MATCH,
            mismatch: float = const.DEFAULT_ALIGN_SCORE_MISMATCH,
            gap: tuple[tuple[float, float], ...] = const.DEFAULT_ALIGN_SCORE_GAP,
            **kwargs: Any,
    ) -> 'PAVAligner':
        """Create an aligner from score parameters.

        Penalties may be given as positive or negative values (signs are set by the score model). Other score model
        parameters take PAV's defaults (:const:`pav3.const.DEFAULT_ALIGN_SCORE_PARAMS`).

        :param match: Match score.
        :param mismatch: Mismatch penalty.
        :param gap: Gap penalties, one (open, extend) tuple per affine piece. A gap of length ``n`` scored by a
            piece is ``open + extend * n``, and each gap is scored by the piece with the lowest penalty.
        :param kwargs: Additional aligner parameters (``mode``, ``band``, ``max_cells``).

        :returns: An aligner.
        """
        return cls(
            AffineScoreModel(**{
                **const.DEFAULT_ALIGN_SCORE_PARAMS,
                'score_match': match,
                'score_mismatch': mismatch,
                'score_affine_gap': tuple(tuple(piece) for piece in gap),
            }),
            **kwargs,
        )

    def max_extend_len(self) -> int:
        """Get the longest query an extension with this aligner's band can align, for any reference length.

        :returns: Maximum query length: the number of traceback rows of the widest banded row that fit in ``max_cells``,
            less the first row.

        :raises ValueError: If the aligner has no band (an unbanded extension is limited by the reference length).
        """
        if self.band is None:
            raise ValueError('Extensions without a band have no maximum query length independent of the reference')

        _, _, w = _band_layout(self.max_cells, self.max_cells, AlignMode.EXTEND, self.band)

        return max(1, self.max_cells // w - 1)

    def __call__(
            self,
            qry_seq: str | bytes | np.ndarray,
            ref_seq: str | bytes | np.ndarray,
            *,
            mode: Optional[AlignMode | str] = None,
            band: Optional[int] = None,
            xdrop: Optional[float] = None,
    ) -> AlignResult:
        """Align a query sequence to a reference sequence.

        :param qry_seq: Query sequence in the orientation it aligns to the reference (reverse complement a reverse
            alignment before calling).
        :param ref_seq: Reference sequence.
        :param mode: Alignment mode, or None for the aligner's default.
        :param band: Band width (global alignments and extensions only), or None for the aligner's default.
        :param xdrop: Extensions only: stop extending after a query base where every alignment scores more than this
            value below the best score so far (X-drop), or None to fill the whole matrix. The alignment ends at the
            best-scoring cell before the stop, so this only limits work spent past the end of an extension.

        :returns: Alignment. An extension with no positive score is empty (no operations).

        :raises AlignSizeError: If the alignment requires more than ``max_cells`` traceback cells.
        """
        mode = self.mode if mode is None else AlignMode(mode)
        band = self.band if band is None else _check_band(band, mode)
        xdrop = _check_xdrop(xdrop, mode)

        qry = _encode_seq(qry_seq)
        ref = _encode_seq(ref_seq)

        lo, hi, w = _band_layout(qry.shape[0], ref.shape[0], mode, band)

        n_cells = (qry.shape[0] + 1) * w

        if n_cells > self.max_cells:
            raise AlignSizeError(
                f'Alignment requires {n_cells:,d} traceback cells (max {self.max_cells:,d}): '
                f'qry_len={qry.shape[0]:,d}, ref_len={ref.shape[0]:,d}, band={band}'
            )

        tb = np.empty((qry.shape[0] + 1, w), dtype=self._tb_dtype)

        score, end_i, end_j = _kernel.fill(
            qry, ref, self._score_match, self._score_mismatch, self._gap_open, self._gap_extend,
            _MODE_CODE[mode], lo, hi, tb, self._h_bits, True, xdrop
        )

        op_arr, start_i, start_j = _kernel.traceback(
            qry, ref, tb, self._gap_open.shape[0], self._h_bits, lo, end_i, end_j
        )

        return AlignResult(
            pos=int(start_j),
            end=int(end_j),
            qry_pos=int(start_i),
            qry_end=int(end_i),
            op_arr=op_arr,
            score=float(score),
            mode=mode,
            ref_seq_len=int(ref.shape[0]),
            qry_seq_len=int(qry.shape[0]),
        )

    def score(
            self,
            qry_seq: str | bytes | np.ndarray,
            ref_seq: str | bytes | np.ndarray,
            *,
            mode: Optional[AlignMode | str] = None,
            band: Optional[int] = None,
            xdrop: Optional[float] = None,
    ) -> float:
        """Get the score of the best alignment without computing the alignment.

        Uses memory proportional to the reference length (no traceback), so ``max_cells`` does not apply.

        :param qry_seq: Query sequence in the orientation it aligns to the reference.
        :param ref_seq: Reference sequence.
        :param mode: Alignment mode, or None for the aligner's default.
        :param band: Band width (global alignments and extensions only), or None for the aligner's default.
        :param xdrop: X-drop for extensions (see :meth:`__call__`), or None.

        :returns: Alignment score.
        """
        mode = self.mode if mode is None else AlignMode(mode)
        band = self.band if band is None else _check_band(band, mode)
        xdrop = _check_xdrop(xdrop, mode)

        qry = _encode_seq(qry_seq)
        ref = _encode_seq(ref_seq)

        lo, hi, _ = _band_layout(qry.shape[0], ref.shape[0], mode, band)

        score, _, _ = _kernel.fill(
            qry, ref, self._score_match, self._score_mismatch, self._gap_open, self._gap_extend,
            _MODE_CODE[mode], lo, hi, np.empty((1, 1), dtype=self._tb_dtype), self._h_bits, False, xdrop
        )

        return float(score)

    def __repr__(self) -> str:
        """Get a string representation of this aligner."""
        return f'PAVAligner({self.score_model!r}, mode={self.mode.value}, band={self.band})'


def _check_band(band: Optional[int], mode: AlignMode) -> Optional[int]:
    """Check a band width.

    :param band: Band width or None.
    :param mode: Alignment mode.

    :returns: Band width as an integer or None.

    :raises ValueError: If the band is negative or the mode is not global or extension.
    """
    if band is None:
        return None

    band = int(band)

    if band < 0:
        raise ValueError(f'Band width must not be negative: {band}')

    if mode not in _BANDED_MODES:
        raise ValueError(f'Only global alignments and extensions may be banded: mode={mode.value}')

    return band


def _check_xdrop(xdrop: Optional[float], mode: AlignMode) -> float:
    """Check an X-drop value.

    :param xdrop: X-drop or None.
    :param mode: Alignment mode.

    :returns: X-drop as a float (infinite if None).

    :raises ValueError: If the X-drop is negative or given for a mode other than extension.
    """
    if xdrop is None:
        return float(np.inf)

    xdrop = float(xdrop)

    if not xdrop >= 0.0:
        raise ValueError(f'X-drop must not be negative: {xdrop}')

    if mode != AlignMode.EXTEND:
        raise ValueError(f'Only extensions use an X-drop: mode={mode.value}')

    return xdrop


def _band_layout(n: int, m: int, mode: AlignMode, band: Optional[int]) -> tuple[int, int, int]:
    """Get the band diagonals and traceback row width.

    :param n: Query length.
    :param m: Reference length.
    :param mode: Alignment mode.
    :param band: Band width or None for no band.

    :returns: A tuple of the lowest diagonal, highest diagonal (``j - i``), and number of traceback columns per row.
    """
    if band is None:
        lo, hi = -n, m
    elif mode == AlignMode.GLOBAL:
        lo = max(-n, min(0, m - n) - band)
        hi = min(m, max(0, m - n) + band)
    elif mode == AlignMode.EXTEND:
        lo = max(-n, -band)
        hi = min(m, band)
    else:
        raise ValueError(f'Only global alignments and extensions may be banded: mode={mode.value}')

    return lo, hi, min(m + 1, hi - lo + 1)


def _encode_seq(seq: str | bytes | np.ndarray) -> np.ndarray:
    """Encode a sequence as upper-case uint8 character codes.

    :param seq: Sequence as a string, bytes, or a uint8 array of character codes.

    :returns: Array of upper-case character codes.
    """
    if isinstance(seq, str):
        seq = seq.encode('ascii')

    if isinstance(seq, bytes):
        arr = np.frombuffer(seq, dtype=np.uint8)
    elif isinstance(seq, np.ndarray):
        if seq.dtype != np.uint8 or seq.ndim != 1:
            raise ValueError(f'Sequence arrays must be 1-dimensional uint8 character codes: {seq.dtype}')
        arr = seq
    else:
        raise TypeError(f'Unsupported sequence type: {type(seq)}')

    is_lower = (arr >= ord('a')) & (arr <= ord('z'))

    if np.any(is_lower):
        arr = np.where(is_lower, arr - 32, arr).astype(np.uint8)

    return np.ascontiguousarray(arr)
