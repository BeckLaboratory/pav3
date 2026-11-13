"""Tests for alignment trimming preferences (pav3.align.trim).

Alignment tables are built from small synthetic SAM records with "=" CIGAR operations, so no sequence files are
needed. Every overlap is between perfectly matching alignments, so trimming either record removes the same number of
events and the outcome depends only on the trimming preferences:

* A filtered alignment is truncated in favor of a passing (PASS) alignment.
* For two alignments on the same chromosome and in the same orientation, the left-most record is trimmed so that the
  breakpoint is left-aligned in reference coordinates.
* Otherwise, the lower-scoring record is trimmed.
* If one record is contained within another, the filtered record is removed if only one is filtered, otherwise the
  lower-scoring record is removed.
"""

from pathlib import Path

import numpy as np
import polars as pl
import pytest

from pav3.align.tables import sam_to_align_table
from pav3.align.trim import trim_alignments_qry, trim_alignments_ref

QRY_LEN = 2000

MIN_MAPQ = 20


def _align_table(tmp_path: Path, records: list[tuple], qry_len: int = QRY_LEN) -> pl.DataFrame:
    """Build an alignment table from synthetic SAM records.

    :param tmp_path: Directory for the SAM file.
    :param records: Tuples of (qry_id, flag, chrom, pos (1-based), mapq, cigar).
    :param qry_len: Length of every query sequence.

    :returns: Alignment table (trim-none) with records below MIN_MAPQ tagged with the MAPQ filter.
    """
    qry_ids = sorted({rec[0] for rec in records})

    sam_path = tmp_path / 'align.sam'
    with open(sam_path, 'wt') as out_file:
        out_file.write('@HD\tVN:1.6\n')
        out_file.write('@SQ\tSN:chr1\tLN:100000\n')
        for qry_id, flag, chrom, pos, mapq, cigar in records:
            out_file.write(f'{qry_id}\t{flag}\t{chrom}\t{pos}\t{mapq}\t{cigar}\t*\t0\t0\t*\t*\n')

    df_qry_fai = pl.DataFrame({'qry_id': qry_ids, 'len': [qry_len] * len(qry_ids)})

    return sam_to_align_table(sam_path=sam_path, df_qry_fai=df_qry_fai, min_mapq=MIN_MAPQ)


def _qry_fai(df: pl.DataFrame, qry_len: int = QRY_LEN) -> pl.DataFrame:
    qry_ids = df['qry_id'].unique().sort().to_list()
    return pl.DataFrame({'qry_id': qry_ids, 'len': [qry_len] * len(qry_ids)})


def _by_index(df: pl.DataFrame) -> dict[int, dict]:
    return {row['align_index']: row for row in df.iter_rows(named=True)}


def test_min_mapq_tags_filter(tmp_path):
    """Records below the minimum MAPQ get the MAPQ filter, others pass."""
    df = _align_table(tmp_path, [
        ('q1', 0, 'chr1', 1001, 60, '1100=900S'),
        ('q1', 2048, 'chr1', 5001, 5, '1000H1000='),
    ])

    rows = _by_index(df)
    assert rows[0]['filter'] == []
    assert rows[1]['filter'] == ['MAPQ']


def test_qry_trim_truncates_filtered(tmp_path):
    """A partial query overlap between a PASS and a filtered alignment truncates the filtered alignment.

    Both orders are tested so the result does not depend on which record is on the left.
    """
    for mapq_a, mapq_b in [(60, 5), (5, 60)]:
        df = _align_table(tmp_path, [
            ('q1', 0, 'chr1', 1001, mapq_a, '1100=900S'),     # q[0, 1100) -> chr1:1000-2100
            ('q1', 2048, 'chr1', 5001, mapq_b, '1000H1000='),  # q[1000, 2000) -> chr1:5000-6000
        ])

        rows = _by_index(trim_alignments_qry(df, _qry_fai(df)))
        assert rows[0]['qry_end'] == rows[1]['qry_pos'] == (1000 if mapq_a < MIN_MAPQ else 1100), (mapq_a, mapq_b)

        if mapq_a < MIN_MAPQ:
            # Filtered record a truncated
            assert (rows[0]['pos'], rows[0]['end']) == (1000, 2000)
            assert (rows[1]['pos'], rows[1]['end']) == (5000, 6000)
        else:
            # Filtered record b truncated
            assert (rows[0]['pos'], rows[0]['end']) == (1000, 2100)
            assert (rows[1]['pos'], rows[1]['end']) == (5100, 6000)


def test_qry_trim_same_orientation_left_aligns(tmp_path):
    """A tie between same-orientation alignments trims the left-most record to left-align the breakpoint.

    The 100 query bases at q[1000, 1100) align to both chr1:2000-2100 and chr1:5000-5100. Keeping them in the right
    record places the deletion at chr1:2000-5000 (left-aligned). The left record has the higher score (1100 vs 1000
    aligned bases), so a score-based choice would keep them in the left record instead.
    """
    df = _align_table(tmp_path, [
        ('q1', 0, 'chr1', 1001, 60, '1100=900S'),     # q[0, 1100) -> chr1:1000-2100
        ('q1', 2048, 'chr1', 5001, 60, '1000H1000='),  # q[1000, 2000) -> chr1:5000-6000
    ])

    rows = _by_index(trim_alignments_qry(df, _qry_fai(df)))

    assert (rows[0]['pos'], rows[0]['end'], rows[0]['qry_end']) == (1000, 2000, 1000)
    assert (rows[1]['pos'], rows[1]['end'], rows[1]['qry_pos']) == (5000, 6000, 1000)


def test_qry_trim_opposite_orientation_uses_score(tmp_path):
    """A tie between opposite-orientation alignments trims the lower-scoring record.

    The right record is reverse-complemented and has the lower score (1000 vs 1100 aligned bases), so it is trimmed.
    """
    df = _align_table(tmp_path, [
        ('q1', 0, 'chr1', 1001, 60, '1100=900S'),     # q[0, 1100) -> chr1:1000-2100 (+)
        ('q1', 2064, 'chr1', 5001, 60, '1000=1000H'),  # q[1000, 2000) -> chr1:5000-6000 (-)
    ])

    rows = _by_index(df)
    assert not rows[0]['is_rev'] and rows[1]['is_rev']
    assert (rows[1]['qry_pos'], rows[1]['qry_end']) == (1000, 2000)

    rows = _by_index(trim_alignments_qry(df, _qry_fai(df)))

    assert (rows[0]['pos'], rows[0]['end'], rows[0]['qry_end']) == (1000, 2100, 1100)
    assert (rows[1]['qry_pos'], rows[1]['qry_end']) == (1100, 2000)
    assert rows[1]['end'] - rows[1]['pos'] == 900


@pytest.mark.parametrize('mapq_large,expected_kept', [(5, 0), (60, 1)])
def test_qry_trim_contained(tmp_path, mapq_large, expected_kept):
    """A record contained within another in query coordinates.

    The small record (q[100, 600), score of 500 aligned bases) is contained in the large record (q[0, 2000), score
    of 2000 aligned bases). When only the large record is filtered, it is removed. When both pass, the lower-scoring
    small record is removed.
    """
    df = _align_table(tmp_path, [
        ('q1', 2048, 'chr1', 1001, 60, '100H500=1400H'),  # q[100, 600) -> chr1:1000-1500
        ('q1', 0, 'chr1', 5001, mapq_large, '2000='),     # q[0, 2000) -> chr1:5000-7000
    ])

    df_trim = trim_alignments_qry(df, _qry_fai(df))

    assert df_trim['align_index'].to_list() == [expected_kept]


@pytest.mark.parametrize('mapq_large,expected_kept', [(5, 0), (60, 1)])
def test_ref_trim_contained(tmp_path, mapq_large, expected_kept):
    """A record contained within another in reference coordinates (two different query sequences).

    The small record (chr1:1100-1600, score of 500 aligned bases) is contained in the large record (chr1:1000-3000,
    score of 2000 aligned bases).
    """
    df = _align_table(tmp_path, [
        ('q1', 0, 'chr1', 1101, 60, '500=1500S'),     # q1[0, 500) -> chr1:1100-1600
        ('q2', 0, 'chr1', 1001, mapq_large, '2000='),  # q2[0, 2000) -> chr1:1000-3000
    ])

    df_trim = trim_alignments_ref(df, _qry_fai(df))

    assert df_trim['align_index'].to_list() == [expected_kept]


# ---------------------------------------------------------------------------------------------------------------------
# Cut-site optimization: trimming removes the overlap where the least alignment score is lost
# ---------------------------------------------------------------------------------------------------------------------
#
# When two records overlap, the overlapping bases are removed from the end of one or both records. Of all exact cuts
# (the trimmed records abut with no residual overlap and no over-trimmed gap between them), trimming should choose the
# one that loses the least alignment score. Match scores are positive and mismatch and gap scores are negative, so this
# preferentially removes more mismatches, more gaps, and larger gaps.
#
# Cases are written as "head" CIGAR strings, which list operations starting from the overlapping end of each record
# (i.e. the left record's operations are reversed).

def _op_arr(cigar: str):
    from pav3.align import op
    return op.cigar_to_arr(cigar)


def _score_arr(op_arr, score_model) -> float:
    return float(sum(score_model.score_op(int(op_code), int(op_len)) for op_code, op_len in op_arr))


def _head_cuts(head_arr, score_model, match_qry: bool) -> list[tuple[int, float]]:
    """Enumerate every legal cut of a head-oriented operation array.

    A cut removes all operations before an "=" or "X" operation and 0 or more bases of that operation (at least one
    base of the operation is retained).

    :returns: List of (bases removed in the trimmed coordinate space, alignment score removed).
    """
    from pav3.align import op

    consumes = {op.EQ, op.X, op.I} if match_qry else {op.EQ, op.X, op.D}

    cuts = []
    bp = 0
    score = 0.0

    for op_code, op_len in head_arr:
        op_code, op_len = int(op_code), int(op_len)

        if op_code in (op.EQ, op.X):
            for k in range(op_len):
                cuts.append((bp + k, score + score_model.score_op(op_code, k)))

        if op_code in consumes:
            bp += op_len

        score += score_model.score_op(op_code, op_len)

    return cuts


def _min_score_lost(head_l, head_r, diff_bp: int, score_model, match_qry: bool) -> float | None:
    """Brute-force the minimum alignment score lost by any exact cut (None if no exact cut exists)."""
    cuts_r: dict[int, float] = {}
    for bp, score in _head_cuts(head_r, score_model, match_qry):
        cuts_r[bp] = min(score, cuts_r.get(bp, float('inf')))

    best = None
    for bp_l, score_l in _head_cuts(head_l, score_model, match_qry):
        if (score_r := cuts_r.get(diff_bp - bp_l)) is not None:
            if best is None or score_l + score_r < best:
                best = score_l + score_r

    return best


def _run_trim_record(head_l, head_r, diff_bp: int, score_model, match_qry: bool) -> tuple[float, int, str, str]:
    """Trim two forward-oriented records overlapping by `diff_bp` with `_trim_alignment_record()`.

    :returns: Tuple of (score lost, over-trimmed bases, left CIGAR after trimming, right CIGAR after trimming).
    """
    from pav3.align import op
    from pav3.align.trim import _trim_alignment_record

    ops_l = head_l[::-1].copy()  # Left record is trimmed at its right end
    ops_r = head_r.copy()

    def _len(op_arr, op_set):
        return int(sum(op_len for op_code, op_len in op_arr if op_code in op_set))

    qry_l, ref_l = _len(ops_l, {op.EQ, op.X, op.I}), _len(ops_l, {op.EQ, op.X, op.D})
    qry_r, ref_r = _len(ops_r, {op.EQ, op.X, op.I}), _len(ops_r, {op.EQ, op.X, op.D})

    if match_qry:  # Overlap in query coordinates, distant in reference coordinates
        row_l = {'qry_pos': 0, 'qry_end': qry_l, 'pos': 1000, 'end': 1000 + ref_l}
        row_r = {'qry_pos': qry_l - diff_bp, 'pos': 100_000}
    else:  # Overlap in reference coordinates, distant in query coordinates
        row_l = {'qry_pos': 0, 'qry_end': qry_l, 'pos': 1000, 'end': 1000 + ref_l}
        row_r = {'qry_pos': qry_l + 100_000, 'pos': 1000 + ref_l - diff_bp}

    row_r['qry_end'] = row_r['qry_pos'] + qry_r
    row_r['end'] = row_r['pos'] + ref_r

    for row, op_arr in ((row_l, ops_l), (row_r, ops_r)):
        row.update({'align_ops': op.arr_to_row(op_arr), 'is_rev': False, '_is_filtered': False})

    score_before = _score_arr(ops_l, score_model) + _score_arr(ops_r, score_model)

    _trim_alignment_record(
        row_l=row_l, row_r=row_r, rev_l=True, rev_r=False, match_qry=match_qry, score_model=score_model
    )

    op_arr_l, op_arr_r = op.row_to_arr(row_l), op.row_to_arr(row_r)

    score_lost = score_before - (_score_arr(op_arr_l, score_model) + _score_arr(op_arr_r, score_model))

    over_bp = (row_r['qry_pos'] - row_l['qry_end']) if match_qry else (row_r['pos'] - row_l['end'])

    return score_lost, over_bp, op.arr_to_cigar(op_arr_l), op.arr_to_cigar(op_arr_r)


# (left head CIGAR, right head CIGAR, overlap bp, expected minimum score lost)
_CUT_CASES = {
    # Reported example: PAV removes "6= 17I 19=" from the left (score lost 12) and keeps "25I 2X" on the right.
    # Removing "9= 25I 2X 6=" from the right gains score (lost -27) and keeps the smaller 17I on the left.
    'reported': ('6=17I580=', '9=25I2X51=', 42, -27.0),

    # Larger gap: The 30 bp insertion should be removed, not the 5 bp insertion.
    'gap_size_r': ('5=5I500=', '5=30I50=', 40, -34.0),
    'gap_size_l': ('5=30I50=', '5=5I500=', 40, -34.0),

    # More mismatches: Remove three mismatches instead of one.
    'mismatch_count_r': ('10=1X500=', '4=1X4=1X4=1X50=', 15, 12.0),
    'mismatch_count_l': ('4=1X4=1X4=1X50=', '10=1X500=', 15, 12.0),

    # Over-trimming: An exact cut exists (left "1= 7I", right "2="), but PAV removes "8= 4I" from the right, cutting
    # 2 bp past the overlap and leaving an unaligned query gap between the records.
    'over_trim': ('1=7I50=', '8=4I50=', 10, -12.0),
}


@pytest.mark.parametrize('case', list(_CUT_CASES.keys()))
def test_trim_record_min_score_lost(case):
    """Trimming two overlapping records removes the overlap where the least alignment score is lost."""
    from pav3.align.score import get_score_model

    score_model = get_score_model(None)

    cigar_l, cigar_r, diff_bp, expected_lost = _CUT_CASES[case]
    head_l, head_r = _op_arr(cigar_l), _op_arr(cigar_r)

    # Check the expected value against the brute-force search
    assert _min_score_lost(head_l, head_r, diff_bp, score_model, True) == expected_lost

    score_lost, over_bp, trim_cigar_l, trim_cigar_r = _run_trim_record(head_l, head_r, diff_bp, score_model, True)

    assert over_bp == 0, f'Over-trimmed by {over_bp} bp: L={trim_cigar_l}, R={trim_cigar_r}'
    assert score_lost == expected_lost, (
        f'Score lost {score_lost} (expected {expected_lost}): L={trim_cigar_l}, R={trim_cigar_r}'
    )


def test_qry_trim_removes_larger_gap(tmp_path):
    """End-to-end query trimming removes the larger of two insertions in the overlap.

    Left record q[0, 510) is "500= 5I 5=" (head "5= 5I 500="), and right record q[470, 555) is "5= 30I 50=". The 40
    query bases at q[470, 510) are in both records. Removing "5= 30I 5=" from the right record removes the 30 bp
    insertion and gains score (score lost -34), which is the best cut. Removing the left record's 5 bp insertion keeps
    the 30 bp insertion. Exactly where the records abut is a tie-break between equal-score cuts (e.g. the 4 matched
    bases before the left record's insertion may be moved to the right record's trimmed region), so it is not tested.
    """
    from pav3.align import op
    from pav3.align.score import get_score_model

    score_model = get_score_model(None)

    df = _align_table(tmp_path, [
        ('q1', 0, 'chr1', 1001, 60, '500=5I5=45S'),         # q[0, 510) -> chr1:1000-1505
        ('q1', 2048, 'chr1', 20001, 60, '470H5=30I50='),     # q[470, 555) -> chr1:20000-20055
    ], qry_len=555)

    df_trim = trim_alignments_qry(df, _qry_fai(df, 555))
    rows = _by_index(df_trim)

    ops = {index: op.row_to_arr(row) for index, row in rows.items()}
    ins = {index: sorted(int(n) for c, n in arr if c == op.I) for index, arr in ops.items()}

    assert rows[0]['qry_end'] == rows[1]['qry_pos']
    assert ins == {0: [5], 1: []}, f'Insertions after trimming: {ins}'

    score_before = sum(_score_arr(op.row_to_arr(row), score_model) for row in df.iter_rows(named=True))
    score_after = sum(_score_arr(arr, score_model) for arr in ops.values())
    assert score_before - score_after == -34.0


@pytest.mark.parametrize('match_qry', [True, False], ids=['qry', 'ref'])
def test_trim_record_min_score_lost_random(match_qry):
    """Randomized overlaps: trimming loses no more score than the best exact cut and does not over-trim.

    Each record's head is a random series of "=" runs separated by mismatches, insertions, or deletions, followed by a
    long "=" run. Cases where no exact cut exists (e.g. the overlap falls inside a gap on both sides) are skipped.
    """
    import random

    from pav3.align import op
    from pav3.align.score import get_score_model

    score_model = get_score_model(None)
    rng = random.Random(1)

    def rand_head():
        ops = []
        for _ in range(rng.randint(1, 8)):
            ops.append((op.EQ, rng.randint(1, 60)))
            ops.append((rng.choice([op.X, op.I, op.D]), rng.randint(1, 30) if rng.random() < 0.7 else 1))
        ops.append((op.EQ, rng.randint(151, 500)))  # Longer than the overlap (records are not contained)
        return np.array(ops)

    n_tested = 0
    failures = []

    for _ in range(500):
        head_l, head_r = rand_head(), rand_head()
        diff_bp = rng.randint(20, 150)

        expected_lost = _min_score_lost(head_l, head_r, diff_bp, score_model, match_qry)

        if expected_lost is None:
            continue

        n_tested += 1
        score_lost, over_bp, _, _ = _run_trim_record(head_l, head_r, diff_bp, score_model, match_qry)

        if over_bp != 0 or score_lost > expected_lost:
            failures.append((
                op.arr_to_cigar(head_l), op.arr_to_cigar(head_r), diff_bp, score_lost, expected_lost, over_bp
            ))

    assert n_tested > 300
    assert not failures, (
        f'{len(failures)} / {n_tested} overlaps trimmed sub-optimally '
        f'(head_l, head_r, diff_bp, score_lost, min_score_lost, over_bp), first 5: {failures[:5]}'
    )
