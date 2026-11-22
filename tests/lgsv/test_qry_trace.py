"""Tests for query trace strings of complex variants (pav3.lgsv.struct.qry_trace_str)."""

import polars as pl
import pytest

from pav3.lgsv.interval import SEGMENT_TABLE_SCHEMA
from pav3.lgsv.struct import qry_trace_str


class _Segments:
    """Build a segment table along one query, in query order.

    Query positions are assigned consecutively from 0. Aligned segments take their query length from the reference
    length unless `len_qry` is given.
    """

    def __init__(self):
        self.rows = []
        self.qry_pos = 0

    def _add(self, row: dict, len_qry: int) -> '_Segments':
        self.rows.append({
            'qry_id': 'q1', 'qry_pos': self.qry_pos, 'qry_end': self.qry_pos + len_qry, 'len_qry': len_qry,
            'gap_ref': 0, 'align_index': None, 'qry_order': None, 'seg_index': len(self.rows), 'score': 0.0,
            **row
        })
        self.qry_pos += len_qry

        return self

    def aligned(
            self, pos: int, end: int, chrom: str = 'chr1', is_rev: bool = False, is_anchor: bool = False,
            filter: tuple[str, ...] = (), len_qry: int = None
    ) -> '_Segments':
        """Add an aligned segment (or an anchor)."""
        return self._add(
            {
                'chrom': chrom, 'pos': pos, 'end': end, 'filter': list(filter), 'filter_pass': not filter,
                'is_anchor': is_anchor, 'is_aligned': True, 'is_rev': is_rev, 'len_ref': end - pos,
            },
            end - pos if len_qry is None else len_qry
        )

    def unaligned(self, len_qry: int) -> '_Segments':
        """Add unaligned query bases."""
        return self._add(
            {
                'chrom': None, 'pos': None, 'end': None, 'filter': None, 'filter_pass': None, 'is_anchor': False,
                'is_aligned': False, 'is_rev': None, 'len_ref': 0,
            },
            len_qry
        )

    def table(self) -> pl.DataFrame:
        """Segment table."""
        return pl.DataFrame(self.rows, schema=SEGMENT_TABLE_SCHEMA)


def test_ts_from_previous_segment():
    """A template switch is measured from the end of the previous aligned segment, starting at the left anchor."""
    df = _Segments().aligned(0, 100, is_anchor=True).aligned(200, 250).aligned(300, 400, is_anchor=True).table()

    assert qry_trace_str(df) == 'TS[100(+)]:DUP[50-50(+)]:TS[50(+)]'


def test_ts_chain():
    """Each switch in a chain of segments is measured from the segment before it."""
    df = (
        _Segments()
        .aligned(1_000, 2_000, is_anchor=True)
        .aligned(5_000, 5_500)
        .aligned(4_000, 4_100, is_rev=True)
        .aligned(2_100, 3_000, is_anchor=True)
        .table()
    )

    assert qry_trace_str(df) == 'TS[3,000(+)]:DUP[500-500(+)]:TS[-1,500(-)]:DUP[100-100(-)]:TS[-2,000(+)]'


def test_ts_other_chromosome():
    """A switch to another chromosome gives its position, and later switches on that chromosome are relative."""
    df = (
        _Segments()
        .aligned(0, 1_000, is_anchor=True)
        .aligned(50_000, 50_300, chrom='chr2')
        .aligned(50_500, 50_600, chrom='chr2')
        .aligned(1_000, 2_000, is_anchor=True)
        .table()
    )

    assert qry_trace_str(df) == (
        'TSCHR[chr2:50,000(+)]:DUP[300-300(+)]:TS[200(+)]:DUP[100-100(+)]:TSCHR[chr1:1,000(+)]'
    )


def test_reverse_anchors():
    """A reverse-complemented query is written in reference orientation, the same as the forward query."""
    df = (
        _Segments()
        .aligned(300, 400, is_rev=True, is_anchor=True)
        .aligned(200, 250, is_rev=True)
        .aligned(0, 100, is_rev=True, is_anchor=True)
        .table()
    )

    assert qry_trace_str(df) == 'TS[100(+)]:DUP[50-50(+)]:TS[50(+)]'


@pytest.mark.parametrize('is_pass', [None, True, False])
def test_unaligned(is_pass):
    """Unaligned query bases are written as inserted sequence whether or not the variant passes."""
    df = _Segments().aligned(0, 1_000, is_anchor=True).unaligned(284).aligned(3_063, 4_000, is_anchor=True).table()

    assert qry_trace_str(df, is_pass) == 'INS[284(.)]:TS[2,063(+)]'


def test_filtered_segment():
    """In a passing variant, a filtered aligned segment is inserted sequence merged with adjacent inserted sequence.

    A filtered variant reports the full structure.
    """
    df = (
        _Segments()
        .aligned(0, 1_000, is_anchor=True)
        .unaligned(100)
        .aligned(5_000, 5_150, filter=('LCALIGN',))
        .unaligned(25)
        .aligned(2_000, 2_400)
        .unaligned(10)
        .aligned(3_000, 4_000, is_anchor=True)
        .table()
    )

    assert qry_trace_str(df) == 'INS[275(.)]:TS[1,000(+)]:DUP[400-400(+)]:INS[10(.)]:TS[600(+)]'
    assert qry_trace_str(df, is_pass=False) == (
        'INS[100(.)]:TS[4,000(+)]:DUP[150-150(+)]:INS[25(.)]:TS[-3,150(+)]:DUP[400-400(+)]:INS[10(.)]:TS[600(+)]'
    )


def test_filtered_anchor():
    """A variant with a filtered anchor is not passing (is_pass None) and reports filtered segments."""
    df = (
        _Segments()
        .aligned(0, 1_000, is_anchor=True, filter=('MAPQ',))
        .aligned(2_000, 2_150, filter=('LCALIGN',))
        .aligned(3_000, 4_000, is_anchor=True)
        .table()
    )

    assert qry_trace_str(df) == 'TS[1,000(+)]:DUP[150-150(+)]:TS[850(+)]'
    assert qry_trace_str(df, is_pass=True) == 'INS[150(.)]:TS[2,000(+)]'
