"""Tests for the PAV pairwise aligner (pav3.aligner).

Optimal scores are checked against a brute-force dynamic programming implementation that scores each gap directly with
:meth:`agglovar.align.score.AffineScoreModel.gap` (enumerating gap lengths), which is independent of the per-piece Gotoh
recurrences used by the aligner.
"""

from pathlib import Path

from agglovar.align import op
from agglovar.align.score import AffineScoreModel
import numpy as np
import polars as pl
import pysam
import pytest

from pav3.align.records import check_matched_bases, check_record
from pav3.aligner import AlignMode, AlignSizeError, PAVAligner
from pav3.params import get_score_model
from pav3.seq import rev_compl

SCORE_MODELS = {
    'default': get_score_model(),
    'single': AffineScoreModel(score_match=1, score_mismatch=3, score_affine_gap=((5, 2),)),
    'triple': AffineScoreModel(score_match=2, score_mismatch=5, score_affine_gap=((3, 3), (12, 1.5), (40, 0.5))),
}


def _brute_force_score(qry: str, ref: str, score_model: AffineScoreModel, mode: AlignMode) -> float:
    """Get the optimal alignment score by enumerating gap lengths (cubic time)."""
    n, m = len(qry), len(ref)
    neg_inf = -np.inf

    h = np.full((n + 1, m + 1), neg_inf)

    for i in range(n + 1):
        for j in range(m + 1):
            if mode == AlignMode.LOCAL or (i == 0 and (j == 0 or mode == AlignMode.QGLOBAL)):
                best = 0.0
            else:
                best = neg_inf

            if i > 0 and j > 0:
                best = max(
                    best,
                    h[i - 1, j - 1] + (
                        score_model.match() if qry[i - 1].upper() == ref[j - 1].upper() else score_model.mismatch()
                    )
                )

            for gap_len in range(1, j + 1):
                best = max(best, h[i, j - gap_len] + score_model.gap(gap_len))

            for gap_len in range(1, i + 1):
                best = max(best, h[i - gap_len, j] + score_model.gap(gap_len))

            h[i, j] = best

    if mode == AlignMode.GLOBAL:
        return float(h[n, m])

    if mode == AlignMode.QGLOBAL:
        return float(h[n].max())

    return float(h.max())  # LOCAL, or EXTEND (alignments start only at (0, 0), and h[0, 0] = 0 is an empty extension)


def _random_pair(rng: np.random.Generator, n: int, m: int, related: bool) -> tuple[str, str]:
    """Generate a random reference of length ``m`` and a query.

    If ``related``, the query is the reference with SNVs and small indels (``n`` is ignored). Otherwise, the query is a
    random sequence of length ``n``.
    """
    bases = np.array(list('ACGT'))
    ref = ''.join(rng.choice(bases, m))

    if related:
        return _mutate(ref, rng, 0.08, 0.04, 0.04), ref

    return ''.join(rng.choice(bases, n)), ref


def _mutate(seq: str, rng: np.random.Generator, snv: float, deletion: float, insertion: float) -> str:
    """Mutate a sequence with SNVs and 1-5 bp insertions and deletions at the given per-base rates."""
    bases = np.array(list('ACGT'))
    out = []
    i = 0

    while i < len(seq):
        r = rng.random()

        if r < snv:
            out.append(str(rng.choice(bases[bases != seq[i]])))
            i += 1
        elif r < snv + deletion:
            i += int(rng.integers(1, 6))
        elif r < snv + deletion + insertion:
            out.append(''.join(rng.choice(bases, int(rng.integers(1, 6)))) + seq[i])
            i += 1
        else:
            out.append(seq[i])
            i += 1

    return ''.join(out)


def _check_ops(result, qry: str, ref: str) -> None:
    """Check operations agree with coordinates and sequences."""
    op_arr = result.op_arr

    assert set(op_arr[:, 0].tolist()) <= {op.EQ, op.X, op.I, op.D}
    assert np.all(op_arr[:, 1] > 0)
    assert not np.any(op_arr[1:, 0] == op_arr[:-1, 0]), 'Adjacent operations of the same type'

    i, j = result.qry_pos, result.pos

    for op_code, op_len in op_arr:
        if op_code in (op.EQ, op.X):
            for offset in range(op_len):
                is_match = qry[i + offset].upper() == ref[j + offset].upper()
                assert is_match == (op_code == op.EQ)
            i += op_len
            j += op_len
        elif op_code == op.I:
            i += op_len
        else:
            j += op_len

    assert i == result.qry_end
    assert j == result.end

    if result.mode == AlignMode.GLOBAL:
        assert (result.qry_pos, result.qry_end, result.pos, result.end) == (0, len(qry), 0, len(ref))

    if result.mode == AlignMode.QGLOBAL:
        assert (result.qry_pos, result.qry_end) == (0, len(qry))

    if result.mode == AlignMode.EXTEND:
        assert (result.qry_pos, result.pos) == (0, 0)


@pytest.mark.parametrize('model_name', list(SCORE_MODELS.keys()))
@pytest.mark.parametrize('mode', list(AlignMode))
def test_optimal_score_matches_brute_force(model_name, mode):
    """Aligner scores equal brute-force optimal scores, and operations score to the same value."""
    score_model = SCORE_MODELS[model_name]
    aligner = PAVAligner(score_model, mode=mode)
    rng = np.random.default_rng(123)

    for trial in range(60):
        n = int(rng.integers(0, 25))
        m = int(rng.integers(0, 25))
        qry, ref = _random_pair(rng, n, m, related=trial % 2 == 0)

        result = aligner(qry, ref)
        expected = _brute_force_score(qry, ref, score_model, mode)

        assert result.score == pytest.approx(expected), f'qry={qry}, ref={ref}'
        assert aligner.score(qry, ref) == pytest.approx(expected)

        if not result.is_empty:
            assert score_model.score_op_arr(result.op_arr) == pytest.approx(result.score)

        _check_ops(result, qry, ref)


@pytest.mark.parametrize('mode', ['global', 'extend'])
@pytest.mark.parametrize('model_name', list(SCORE_MODELS.keys()))
def test_band(model_name, mode):
    """A banded alignment never beats the full alignment and equals it when the band is wide enough.

    Extensions stay within ``band`` diagonals of the diagonal through their start.
    """
    score_model = SCORE_MODELS[model_name]
    aligner = PAVAligner(score_model, mode=mode)
    rng = np.random.default_rng(7)

    for _ in range(40):
        qry, ref = _random_pair(rng, 0, int(rng.integers(5, 60)), related=True)
        full = aligner(qry, ref)

        for band in (0, 1, 3, 10):
            banded = aligner(qry, ref, band=band)
            assert banded.score <= full.score + 1e-9
            assert score_model.score_op_arr(banded.op_arr) == pytest.approx(banded.score)
            _check_ops(banded, qry, ref)

            if mode == 'extend':
                diag = np.cumsum(
                    np.where(banded.op_arr[:, 0] == op.D, banded.op_arr[:, 1], 0)
                    - np.where(banded.op_arr[:, 0] == op.I, banded.op_arr[:, 1], 0)
                )
                assert np.all(np.abs(diag) <= band)

        wide = aligner(qry, ref, band=len(qry) + len(ref))
        assert wide.score == pytest.approx(full.score)
        assert np.array_equal(wide.op_arr, full.op_arr)


def test_long_gap_uses_second_piece():
    """A long deletion is one gap scored by the cheapest piece."""
    aligner = PAVAligner()
    left = 'ACGTTGCAAGGCTTACCGATGACT'
    right = 'TGACCGTAGCATGCAATCGGATCA'
    middle = 'GATTACACATTAGGCATCCAGTTA' * 5

    result = aligner(left + right, left + middle + right)

    assert result.op_arr.tolist() == [[op.EQ, len(left)], [op.D, len(middle)], [op.EQ, len(right)]]
    assert result.score == pytest.approx(2.0 * (len(left) + len(right)) - (24.0 + len(middle)))


@pytest.mark.parametrize(
    'qry, ref, expected',
    [
        ('ACGTACGTTTGACCA', 'ACGTACGTACGTTTGACCA', [[op.D, 4], [op.EQ, 15]]),
        ('CCGAAAATTC', 'CCGAAAAAAATTC', [[op.EQ, 3], [op.D, 3], [op.EQ, 7]]),
        ('CCGAAAAAAATTC', 'CCGAAAATTC', [[op.EQ, 3], [op.I, 3], [op.EQ, 7]]),
    ]
)
def test_gaps_left_aligned(qry, ref, expected):
    """Gaps in repeats are placed at their leftmost position."""
    assert PAVAligner()(qry, ref).op_arr.tolist() == expected


def test_case_and_ambiguous_bases():
    """Bases are compared case-insensitively, and identical characters (including N) match."""
    result = PAVAligner()('acgtNNacgt', 'ACGTnnACGT')

    assert result.op_arr.tolist() == [[op.EQ, 10]]


def test_unaligned_ends_global_vs_qglobal():
    """Global mode turns reference flanks into deletions; query-global mode leaves them unaligned."""
    aligner = PAVAligner()
    qry = 'TTGACCGATGCAAGT'
    ref = 'GGGGG' + qry + 'CCCCC'

    result = aligner(qry, ref)
    assert result.op_arr.tolist() == [[op.D, 5], [op.EQ, len(qry)], [op.D, 5]]

    result = aligner(qry, ref, mode='qglobal')
    assert result.op_arr.tolist() == [[op.EQ, len(qry)]]
    assert (result.pos, result.end) == (5, 5 + len(qry))


def test_local_no_match_is_empty():
    """A local alignment with no positive-scoring match is empty."""
    result = PAVAligner(mode='local')('AAAAAA', 'CCCCCC')

    assert result.is_empty
    assert result.score == 0.0

    with pytest.raises(ValueError):
        result.to_row('chr1', 'qry1')


def test_from_params():
    """An aligner created from parameters uses an equivalent score model."""
    aligner = PAVAligner.from_params(match=1, mismatch=3, gap=((5, 2),), mode='local')

    assert aligner.score_model == SCORE_MODELS['single']
    assert aligner.mode == AlignMode.LOCAL

    assert PAVAligner.from_params().score_model == get_score_model()


def test_extend_is_global_prefix():
    """An extension starts at both sequence starts, and its operations are the global alignment of the prefixes."""
    aligner = PAVAligner()
    rng = np.random.default_rng(11)

    for _ in range(40):
        qry, ref = _random_pair(rng, 0, int(rng.integers(20, 80)), related=True)
        qry += ''.join(rng.choice(list('ACGT'), 30))  # Unrelated sequence after the extension
        ref += ''.join(rng.choice(list('ACGT'), 30))

        result = aligner(qry, ref, mode='extend')
        _check_ops(result, qry, ref)

        assert result.score >= 0.0

        if not result.is_empty:
            assert result.op_arr[-1, 0] == op.EQ

            prefix = aligner(qry[:result.qry_end], ref[:result.end])
            assert prefix.score == pytest.approx(result.score)
            assert np.array_equal(prefix.op_arr, result.op_arr)


@pytest.mark.parametrize('xdrop', [None, 10.0])
def test_extend_past_reference_end(xdrop):
    """An extension whose band passes the end of the reference stops filling there."""
    aligner = PAVAligner(mode='extend', band=2)

    result = aligner('A' * 400, 'A' * 20, xdrop=xdrop)

    assert (result.qry_end, result.end) == (20, 20)
    assert result.op_arr.tolist() == [[op.EQ, 20]]
    assert aligner.score('A' * 400, 'A' * 20, xdrop=xdrop) == pytest.approx(result.score)


def test_max_extend_len():
    """The longest extension fits in the traceback matrix, and one more query base does not."""
    aligner = PAVAligner(mode='extend', band=2, max_cells=1_000)
    n = aligner.max_extend_len()

    assert n == 1_000 // 5 - 1

    aligner('A' * n, 'A' * (n + 2))

    with pytest.raises(AlignSizeError):
        aligner('A' * (n + 1), 'A' * (n + 3))

    with pytest.raises(ValueError):
        PAVAligner(mode='extend').max_extend_len()


def test_extend_stops_at_best_score():
    """An extension ends at the last base of the matching sequence, and an extension without a match is empty."""
    aligner = PAVAligner(mode='extend')
    match = 'ACGTTGCAAGGCTTACCGATGACTTGACCGTAGC'

    result = aligner(match + 'A' * 40, match + 'C' * 40)
    assert result.op_arr.tolist() == [[op.EQ, len(match)]]
    assert (result.qry_end, result.end) == (len(match), len(match))

    result = aligner('AAAAAA', 'CCCCCC')
    assert result.is_empty
    assert result.score == 0.0
    assert (result.qry_end, result.end) == (0, 0)

    # A deletion inside the extension
    result = aligner(match[:15] + match[20:], match)
    assert result.op_arr.tolist() == [[op.EQ, 15], [op.D, 5], [op.EQ, len(match) - 20]]


def test_extend_xdrop():
    """The X-drop stops an extension past a long unrelated region it would otherwise align through."""
    aligner = PAVAligner(mode='extend')
    rng = np.random.default_rng(17)
    bases = list('ACGT')

    left = ''.join(rng.choice(bases, 60))
    right = ''.join(rng.choice(bases, 200))
    qry = left + ''.join(rng.choice(bases, 30)) + right
    ref = left + ''.join(rng.choice(bases, 30)) + right

    full = aligner(qry, ref)
    assert full.qry_end == len(qry)  # Aligns through the unrelated region

    stopped = aligner(qry, ref, xdrop=20)
    assert stopped.qry_end <= 60 + 30
    assert stopped.score < full.score
    _check_ops(stopped, qry, ref)

    assert aligner(qry, ref, xdrop=1e6).score == pytest.approx(full.score)
    assert aligner.score(qry, ref, xdrop=20) == pytest.approx(stopped.score)


def test_parameter_errors():
    """Invalid parameters are rejected."""
    with pytest.raises(ValueError):
        PAVAligner(mode='qglobal', band=5)

    with pytest.raises(ValueError):
        PAVAligner()('ACGT', 'ACGT', xdrop=10)

    with pytest.raises(ValueError):
        PAVAligner(mode='extend')('ACGT', 'ACGT', xdrop=-1)

    with pytest.raises(ValueError):
        PAVAligner()('ACGT', 'ACGT', mode='local', band=2)

    with pytest.raises(ValueError):
        PAVAligner(band=-1)

    with pytest.raises(AlignSizeError):
        PAVAligner(max_cells=100)('A' * 20, 'A' * 20)

    with pytest.raises(TypeError):
        PAVAligner(object())  # type: ignore[arg-type]


@pytest.mark.parametrize('is_rev', [False, True])
def test_to_row_is_valid_record(tmp_path: Path, is_rev: bool):
    """Records from to_row pass alignment record checks against FASTA sequences."""
    rng = np.random.default_rng(99)
    bases = np.array(list('ACGT'))

    ref_seq = ''.join(rng.choice(bases, 300))

    # Query: random flanks around a mutated copy of ref[100:200], reverse complemented if is_rev
    core_qry = _mutate(ref_seq[100:200], rng, 0.05, 0.02, 0.02)
    qry_core_oriented = rev_compl(core_qry) if is_rev else core_qry
    qry_seq = ''.join(rng.choice(bases, 40)) + qry_core_oriented + ''.join(rng.choice(bases, 60))

    qry_offset = 40
    qry_sub = qry_seq[qry_offset:qry_offset + len(core_qry)]

    if is_rev:
        qry_sub = rev_compl(qry_sub)

    result = PAVAligner()(qry_sub, ref_seq[90:210], mode='qglobal')

    row = result.to_row(
        'chr1', 'qry1',
        ref_offset=90, qry_offset=qry_offset, is_rev=is_rev, qry_len=len(qry_seq), align_index=0, qry_order=0
    )

    assert row['qry_pos'] == qry_offset
    assert row['qry_end'] == qry_offset + len(core_qry)
    assert row['is_rev'] == is_rev

    op_arr = op.row_to_arr(row)
    clip_qry_pos, clip_qry_end = row['qry_pos'], len(qry_seq) - row['qry_end']
    clip_l, clip_r = (clip_qry_end, clip_qry_pos) if is_rev else (clip_qry_pos, clip_qry_end)
    assert op_arr[0].tolist() == [op.H, clip_l]
    assert op_arr[-1].tolist() == [op.H, clip_r]

    ref_fa = tmp_path / 'ref.fa'
    qry_fa = tmp_path / 'qry.fa'
    ref_fa.write_text(f'>chr1\n{ref_seq}\n')
    qry_fa.write_text(f'>qry1\n{qry_seq}\n')
    pysam.faidx(str(ref_fa))
    pysam.faidx(str(qry_fa))

    check_record(row, pl.DataFrame({'qry_id': ['qry1'], 'len': [len(qry_seq)]}))
    check_matched_bases(row, str(ref_fa), str(qry_fa))
