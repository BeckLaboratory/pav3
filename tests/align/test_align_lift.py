"""Tests for alignment lift utilities (pav3.align.lift)."""

from agglovar.align import op
import numpy as np
import polars as pl

from pav3.align.lift import AlignLift, LiftRange


def test_lift_range_op_char():
    """A lift range reports the character of its operation code, or None if the code is unknown."""
    assert LiftRange(0, 10, op.EQ).op_char == '='
    assert LiftRange(0, 10, op.D).op_char == 'D'
    assert LiftRange(0, 10, 99).op_char is None


def _lift_filtered() -> AlignLift:
    """Alignment lift over two identical 1 kbp records at chr1:1000-2000, the second filtered."""
    df_align = pl.DataFrame(
        [
            {
                'chrom': 'chr1', 'pos': 1000, 'end': 2000, 'align_index': align_index, 'filter': filter_,
                'qry_id': f'qry{align_index}', 'qry_pos': 0, 'qry_end': 1000, 'is_rev': False, 'score': 1000.0,
                'align_ops': op.arr_to_row(np.array([[op.EQ, 1000]])),
            }
            for align_index, filter_ in ((0, []), (1, ['MAPQ']))
        ]
    )

    return AlignLift(df_align, pl.DataFrame({'qry_id': ['qry0', 'qry1'], 'len': [1000, 1000]}))


def test_lift_align_pass():
    """Lifts skip filtered alignment records with `align_pass=True` (default) and include them otherwise."""
    lift = _lift_filtered()

    assert [(x['align_index'], x['qry_pos']) for x in lift.to_qry('chr1', 1500)] == [(0, 500)]
    lifts = lift.to_qry('chr1', 1500, align_pass=False)
    assert [(x['align_index'], x['qry_pos']) for x in lifts] == [(0, 500), (1, 500)]

    assert lift.to_ref('qry1', 500) == []
    assert [(x['align_index'], x['pos']) for x in lift.to_ref('qry1', 500, align_pass=False)] == [(1, 1500)]
