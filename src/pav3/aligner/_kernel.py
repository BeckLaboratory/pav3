"""Numba kernels for n-piece affine pairwise alignment.

The dynamic programming (DP) recurrences are Gotoh's affine-gap recurrences generalized to any number of affine gap
pieces. Each gap piece ``p`` has an open penalty ``o_p`` and an extend penalty ``e_p`` (both non-positive), and a gap of
length ``L`` scored by piece ``p`` is ``o_p + e_p * L``. The DP keeps one deletion state (``E_p``) and one insertion
state (``F_p``) for each piece, and the main state (``H``) takes the maximum over the diagonal and all gap states. The
best piece is chosen for each gap independently, so the score of a gap of length ``L`` is ``max_p(o_p + e_p * L)``,
which is exactly :meth:`agglovar.align.score.AffineScoreModel.gap`.

Matrix orientation: Rows (``i``) index the query and columns (``j``) index the reference. A move along a row
(``j - 1 -> j``) consumes a reference base (deletion, "D"), and a move along a column (``i - 1 -> i``) consumes a
query base (insertion, "I").

Traceback cells pack the source of ``H`` into the low ``h_bits`` bits and one continuation (extend) bit per gap state
above them (``E_0 .. E_{k-1}`` then ``F_0 .. F_{k-1}``).

Band layout: Row ``i`` covers reference columns ``[max(0, i + lo), min(m, i + hi)]``. The traceback matrix stores each
row in ``W`` columns starting at :func:`row_offset`, which is the full matrix when ``lo = -n`` and ``hi = m``.

These kernels are internal to :mod:`pav3.aligner`. Use :class:`pav3.aligner.PAVAligner` instead of calling them
directly.
"""

__all__ = [
    'MODE_GLOBAL',
    'MODE_QGLOBAL',
    'MODE_LOCAL',
    'MODE_EXTEND',
    'CODE_DIAG',
    'row_offset',
    'fill',
    'traceback',
]

from agglovar.align import op
import numpy as np
from numba import njit

MODE_GLOBAL: int = 0
"""Both sequences aligned end to end."""

MODE_QGLOBAL: int = 1
"""Query aligned end to end, reference ends are free."""

MODE_LOCAL: int = 2
"""Both ends free on both sequences (Smith-Waterman)."""

MODE_EXTEND: int = 3
"""Both sequences start at the first base, and the alignment ends at the best-scoring cell (extension)."""

CODE_DIAG: int = 0
"""Traceback code for H from the diagonal (match or mismatch). E_p is ``1 + p``, F_p is ``1 + k + p``, and the start
of the alignment is ``1 + 2k``."""

_NEG_INF = -np.inf


@njit(cache=True, nogil=True)
def row_offset(i: int, lo: int, m: int, w: int) -> int:
    """Get the first reference column stored for a traceback row.

    :param i: Row (query position).
    :param lo: Lowest diagonal in the band (``j - i``).
    :param m: Reference length.
    :param w: Number of stored columns per row.

    :returns: Reference column stored at index 0 of row ``i``.
    """
    off = i + lo

    if off < 0:
        return 0

    if off > m + 1 - w:
        return m + 1 - w

    return off


@njit(cache=True, nogil=True)
def fill(
        qry: np.ndarray,
        ref: np.ndarray,
        score_match: float,
        score_mismatch: float,
        gap_open: np.ndarray,
        gap_extend: np.ndarray,
        mode: int,
        lo: int,
        hi: int,
        tb: np.ndarray,
        h_bits: int,
        store_tb: bool,
        xdrop: float = np.inf,
) -> tuple[float, int, int]:
    """Fill the DP matrix.

    :param qry: Query sequence as uint8 character codes.
    :param ref: Reference sequence as uint8 character codes.
    :param score_match: Match score (positive).
    :param score_mismatch: Mismatch score (non-positive).
    :param gap_open: Gap open score for each piece (non-positive).
    :param gap_extend: Gap extend score for each piece (non-positive).
    :param mode: Alignment mode (``MODE_GLOBAL``, ``MODE_QGLOBAL``, ``MODE_LOCAL``, or ``MODE_EXTEND``).
    :param lo: Lowest diagonal (``j - i``) in the band.
    :param hi: Highest diagonal (``j - i``) in the band.
    :param tb: Traceback matrix (``n + 1`` rows, ``W`` columns), written if ``store_tb``.
    :param h_bits: Number of low bits in each traceback cell holding the H source code.
    :param store_tb: Write the traceback matrix. If False, ``tb`` is ignored and the fill uses linear memory.
    :param xdrop: ``MODE_EXTEND`` only: stop after a row whose best score is more than this value below the best score
        so far (X-drop). Rows after it are not filled (or written to ``tb``), and the best cell is in the filled rows.

    :returns: A tuple of the best score, the query end (row), and the reference end (column).
    """
    n = qry.shape[0]
    m = ref.shape[0]
    k = gap_open.shape[0]
    w = tb.shape[1]

    code_start = 1 + 2 * k

    gap_open_extend = gap_open + gap_extend  # Score of a gap of length 1 for each piece

    h_prev = np.full(m + 2, _NEG_INF)
    h_cur = np.full(m + 2, _NEG_INF)
    f_prev = np.full((k, m + 2), _NEG_INF)
    f_cur = np.full((k, m + 2), _NEG_INF)
    e = np.empty(k)

    best_score = 0.0 if mode == MODE_EXTEND else _NEG_INF  # Extension may be empty (score 0 at (0, 0))
    best_i = 0
    best_j = 0

    for i in range(n + 1):
        j_lo = max(0, i + lo)
        j_hi = min(m, i + hi)

        if j_lo > j_hi:
            break  # Extensions only: the band is past the end of the reference in this row and all later rows

        off = row_offset(i, lo, m, w) if store_tb else 0

        for p in range(k):
            e[p] = _NEG_INF

        if j_lo > 0:
            h_cur[j_lo - 1] = _NEG_INF

            for p in range(k):
                f_cur[p, j_lo - 1] = _NEG_INF

        row_best = _NEG_INF

        for j in range(j_lo, j_hi + 1):
            ext_bits = 0

            # Start of alignment
            if mode == MODE_LOCAL or (i == 0 and (j == 0 or mode == MODE_QGLOBAL)):
                best = 0.0
                code = code_start
            else:
                best = _NEG_INF
                code = code_start

            # Diagonal (match or mismatch). Ties prefer the diagonal over gaps, which places gaps leftmost.
            if i > 0 and j > 0:
                diag = h_prev[j - 1] + (
                    score_match if qry[i - 1] == ref[j - 1] else score_mismatch
                )

                if diag > best:
                    best = diag
                    code = CODE_DIAG

            # Deletion states (consume reference, from (i, j - 1))
            if j > j_lo:
                for p in range(k):
                    score_open = h_cur[j - 1] + gap_open_extend[p]
                    score_ext = e[p] + gap_extend[p]

                    if score_ext >= score_open:
                        e[p] = score_ext
                        ext_bits |= 1 << p
                    else:
                        e[p] = score_open

                    if e[p] > best:
                        best = e[p]
                        code = 1 + p

            # Insertion states (consume query, from (i - 1, j))
            if i > 0:
                for p in range(k):
                    score_open = h_prev[j] + gap_open_extend[p]
                    score_ext = f_prev[p, j] + gap_extend[p]

                    if score_ext >= score_open:
                        f_cur[p, j] = score_ext
                        ext_bits |= 1 << (k + p)
                    else:
                        f_cur[p, j] = score_open

                    if f_cur[p, j] > best:
                        best = f_cur[p, j]
                        code = 1 + k + p
            else:
                for p in range(k):
                    f_cur[p, j] = _NEG_INF

            h_cur[j] = best

            if store_tb:
                tb[i, j - off] = code | (ext_bits << h_bits)

            if (mode == MODE_LOCAL or mode == MODE_EXTEND) and best > best_score:
                best_score = best
                best_i = i
                best_j = j

            if best > row_best:
                row_best = best

        # Cells right of the band read by the next row must not hold stale values
        h_cur[j_hi + 1] = _NEG_INF

        for p in range(k):
            f_cur[p, j_hi + 1] = _NEG_INF

        if i == n:
            if mode == MODE_GLOBAL:
                best_score = h_cur[m]
                best_i = n
                best_j = m

            elif mode == MODE_QGLOBAL:
                for j in range(j_lo, j_hi + 1):
                    if h_cur[j] > best_score:
                        best_score = h_cur[j]
                        best_i = n
                        best_j = j

        h_prev, h_cur = h_cur, h_prev
        f_prev, f_cur = f_cur, f_prev

        if mode == MODE_EXTEND and row_best < best_score - xdrop:
            break

    return best_score, best_i, best_j


@njit(cache=True, nogil=True)
def traceback(
        qry: np.ndarray,
        ref: np.ndarray,
        tb: np.ndarray,
        k: int,
        h_bits: int,
        lo: int,
        end_i: int,
        end_j: int,
) -> tuple[np.ndarray, int, int]:
    """Trace an alignment back from its end cell.

    :param qry: Query sequence as uint8 character codes.
    :param ref: Reference sequence as uint8 character codes.
    :param tb: Traceback matrix filled by :func:`fill`.
    :param k: Number of gap pieces.
    :param h_bits: Number of low bits in each traceback cell holding the H source code.
    :param lo: Lowest diagonal (``j - i``) in the band.
    :param end_i: Query end (row) of the alignment.
    :param end_j: Reference end (column) of the alignment.

    :returns: A tuple of the operation array (n x 2, op_code/op_len columns, in alignment order), the query start,
        and the reference start.
    """
    m = ref.shape[0]
    w = tb.shape[1]

    code_start = 1 + 2 * k
    h_mask = (1 << h_bits) - 1

    op_code = np.empty(end_i + end_j + 1, dtype=np.int64)
    op_len = np.empty(end_i + end_j + 1, dtype=np.int64)
    n_ops = 0

    i = end_i
    j = end_j
    state = 0  # 0: H, 1 + p: E_p, 1 + k + p: F_p

    while True:
        cell = np.int64(tb[i, j - row_offset(i, lo, m, w)])

        if state == 0:
            h_code = cell & h_mask

            if h_code == code_start:
                break

            if h_code == CODE_DIAG:
                next_op = op.EQ if qry[i - 1] == ref[j - 1] else op.X
                i -= 1
                j -= 1
            else:
                state = h_code
                continue

        elif state <= k:
            next_op = op.D

            if ((cell >> (h_bits + state - 1)) & 1) == 0:
                state = 0

            j -= 1

        else:
            next_op = op.I

            if ((cell >> (h_bits + state - 1)) & 1) == 0:
                state = 0

            i -= 1

        if n_ops > 0 and op_code[n_ops - 1] == next_op:
            op_len[n_ops - 1] += 1
        else:
            op_code[n_ops] = next_op
            op_len[n_ops] = 1
            n_ops += 1

    op_arr = np.empty((n_ops, 2), dtype=np.int64)

    for index in range(n_ops):
        op_arr[index, 0] = op_code[n_ops - 1 - index]
        op_arr[index, 1] = op_len[n_ops - 1 - index]

    return op_arr, i, j
