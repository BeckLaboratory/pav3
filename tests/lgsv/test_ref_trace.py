"""Tests for merging and trimming reference trace intervals of complex variants."""

import polars as pl
import pytest

from pav3.lgsv.struct import REF_TRACE_SCHEMA, merge_ref_trace, ref_trace_str, trim_ref_trace

COUNTS = {
    'DEL': (0, 0),
    'NML': (1, 0),
    'INV': (0, 1),
    'DUP': (2, 0),
    'TRP': (3, 0),
}


def _trace(*intervals) -> pl.DataFrame:
    """Build a contiguous reference trace table starting at position 1000.

    :param intervals: Tuples of (type, length), (type, length, seg_index), or (type, length, seg_index, fwd_count,
        rev_count). Copy counts default to `COUNTS` by type.
    """
    rows, pos = [], 1000

    for i, interval in enumerate(intervals):
        var_type, length = interval[:2]
        seg_index = interval[2] if len(interval) > 2 else [i]
        fwd_count, rev_count = interval[3:5] if len(interval) > 3 else COUNTS[var_type]

        rows.append({
            'chrom': 'chr1', 'pos': pos, 'end': pos + length, 'depth': fwd_count + rev_count,
            'fwd_count': fwd_count, 'rev_count': rev_count, 'seg_index': seg_index, 'type': var_type,
        })

        pos += length

    return pl.DataFrame(rows, schema=REF_TRACE_SCHEMA)


def _str(df: pl.DataFrame) -> str:
    return ref_trace_str(df, with_len=True)


def test_merge_adjacent_same_type():
    """Adjacent intervals of the same type are one interval spanning both, with the segments of both."""
    df = merge_ref_trace(_trace(('DUP', 200, [3, 0]), ('DUP', 100, [0, 1])), sv_len=1000)

    assert _str(df) == 'DUP[300]'
    assert df.row(0, named=True) == {
        'chrom': 'chr1', 'pos': 1000, 'end': 1300, 'depth': 2, 'fwd_count': 2, 'rev_count': 0,
        'seg_index': [0, 1, 3], 'type': 'DUP',
    }
    assert df.schema == pl.Schema(REF_TRACE_SCHEMA)


@pytest.mark.parametrize('length, sv_len, expected', [
    (1, 1000, 'DUP[601]'),  # Junction jitter
    (49, 5000, 'DUP[649]'),  # Below 50 bp and below 5% of the variant
    (50, 5000, 'DUP[300]:NML[50]:DUP[300]'),  # At least 50 bp: kept at any variant length
    (15, 300, 'DUP[615]'),  # 5% of the variant
    (16, 300, 'DUP[300]:NML[16]:DUP[300]'),  # More than 5% of the variant: kept below 50 bp
])
def test_absorb_between_same_type(length, sv_len, expected):
    """A short interval between two neighbors of the same type is absorbed if < 50 bp and <= 5% of the variant."""
    assert _str(merge_ref_trace(_trace(('DUP', 300), ('NML', length), ('DUP', 300)), sv_len=sv_len)) == expected


def test_keep_ends_and_different_neighbors():
    """Short intervals at the ends of the trace or between neighbors of different types are kept."""
    df = _trace(('NML', 2), ('DUP', 300), ('NML', 1), ('DEL', 300), ('DUP', 3))

    assert merge_ref_trace(df, sv_len=10_000) is df


def test_absorb_cascade():
    """Merging can flank another short interval with neighbors of the same type."""
    df = _trace(('DUP', 300), ('NML', 3), ('DUP', 4), ('TRP', 5), ('DUP', 300))

    assert _str(merge_ref_trace(df, sv_len=1000)) == 'DUP[612]'


def test_absorb_shortest_first():
    """The shortest interval is absorbed first, which decides the result when absorbing one removes the other."""
    df = _trace(('DUP', 100), ('NML', 3), ('DUP', 4), ('NML', 100))

    assert _str(merge_ref_trace(df, sv_len=1000)) == 'DUP[107]:NML[100]'


def test_merge_same_type_different_counts():
    """Types covering more than one copy-number state merge; counts come from the longest part."""
    df = merge_ref_trace(
        _trace(('INVDUP', 10, [0], 1, 1), ('INVDUP', 30, [1], 0, 2), ('NML', 100)),
        sv_len=1000
    )

    assert _str(df) == 'INVDUP[40]:NML[100]'
    assert df.select('depth', 'fwd_count', 'rev_count').row(0) == (2, 0, 2)


def test_merge_run_counts_from_longest():
    """A run of more than two intervals takes its counts from its longest interval, not from merged pairs."""
    df = merge_ref_trace(
        _trace(('HDUP', 10, [0], 5, 0), ('HDUP', 10, [1], 6, 0), ('HDUP', 15, [2], 7, 0)),
        sv_len=1000
    )

    assert _str(df) == 'HDUP[35]'
    assert df.select('depth', 'fwd_count', 'rev_count', 'seg_index').row(0) == (7, 7, 0, [0, 1, 2])


def test_absorbed_counts_from_neighbors():
    """An absorbed interval takes the type and counts of its neighbors."""
    df = merge_ref_trace(_trace(('TRP', 20), ('DUP', 7), ('TRP', 30)), sv_len=1000)

    assert _str(df) == 'TRP[57]'
    assert df.select('depth', 'fwd_count', 'rev_count', 'seg_index').row(0) == (3, 3, 0, [0, 1, 2])


@pytest.mark.parametrize('intervals, sv_len, expected', [
    ((('DEL', 19_620), ('INV', 2_279), ('DEL', 17)), 21_916, 'DEL[19,620]:INV[2,279]'),  # Breakpoint feature
    ((('DEL', 49), ('INV', 10_000)), 10_000, 'INV[10,000]'),  # Below 50 bp and below 1% of the variant
    ((('DEL', 50), ('INV', 10_000)), 10_000, 'DEL[50]:INV[10,000]'),  # At least 50 bp
    ((('DEL', 10), ('DUP', 2)), 1_000, 'DEL[10]'),  # At least 1% of the variant
    ((('DEL', 9), ('NML', 2), ('INV', 300), ('DEL', 4), ('DUP', 1)), 1_000, 'INV[300]'),  # Repeated from both ends
    ((('DEL', 300), ('NML', 2), ('INV', 300)), 1_000, 'DEL[300]:NML[2]:INV[300]'),  # Interior intervals are kept
])
def test_trim_ends(intervals, sv_len, expected):
    """Intervals at the ends shorter than 50 bp and 1% of the variant are removed until both ends are kept."""
    assert _str(trim_ref_trace(_trace(*intervals), sv_len=sv_len)) == expected


@pytest.mark.parametrize('intervals', [(('DUP', 2),), (('DEL', 9), ('DUP', 2))])
def test_trim_whole_trace(intervals):
    """A trace of only short intervals becomes empty, an insertion site with no reference structure."""
    df = trim_ref_trace(_trace(*intervals), sv_len=110_000)

    assert df.height == 0
    assert df.schema == pl.Schema(REF_TRACE_SCHEMA)
    assert _str(df) == ''
