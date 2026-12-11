"""Tests for alignment trimming filters on variant tables (TRIMQRY and TRIMREF)."""

import polars as pl
import pytest

from pav3 import schema
from pav3.call.integrate import apply_trim_filter, read_trim_table


def _align(qry_pos: int, qry_end: int) -> pl.LazyFrame:
    return pl.LazyFrame(
        {'align_index': [0], 'qry_id': ['q1'], 'qry_pos': [qry_pos], 'qry_end': [qry_end]},
        schema={col: schema.ALIGN[col] for col in ('align_index', 'qry_id', 'qry_pos', 'qry_end')},
    )


@pytest.fixture
def df_trim() -> pl.DataFrame:
    """One record on query [0, 100), reference trimming keeps [10, 90) (no query trimming)."""
    return read_trim_table(_align(0, 100), _align(0, 100), _align(10, 90))


def _filter(df_trim: pl.DataFrame, vartype: str, qry_pos: int, qry_end: int, align_index: int = 0) -> list[str]:
    df = pl.LazyFrame(
        {
            'vartype': [vartype], 'qry_pos': [qry_pos], 'qry_end': [qry_end], 'align_source': [[align_index]],
            'filter': [[]],
        },
        schema={col: schema.VARIANT[col] for col in ('vartype', 'qry_pos', 'qry_end', 'align_source', 'filter')},
    )

    return apply_trim_filter(df, df_trim.lazy()).collect()['filter'].to_list()[0]


@pytest.mark.parametrize('qry_pos, expected', [
    (10, ['TRIMREF']),  # Between query bases 9 (trimmed) and 10 (kept): trimming cut where the deletion ends
    (11, []),           # Between kept bases 10 and 11
    (89, []),           # Between kept bases 88 and 89
    (90, ['TRIMREF']),  # Between query bases 89 (kept) and 90 (trimmed)
])
def test_trim_filter_del_boundary(df_trim, qry_pos, expected):
    """A deletion is kept only if both flanking query bases are in the trimmed record."""
    assert _filter(df_trim, 'DEL', qry_pos, qry_pos + 1) == expected


@pytest.mark.parametrize('qry_pos, qry_end, expected', [
    (7, 10, ['TRIMREF']),
    (10, 13, []),
    (87, 90, []),
    (90, 93, ['TRIMREF']),
])
def test_trim_filter_ins(df_trim, qry_pos, qry_end, expected):
    """Insertions are filtered by their query bases only (as are SNVs)."""
    assert _filter(df_trim, 'INS', qry_pos, qry_end) == expected


def test_trim_filter_del_qry():
    """A deletion where only query trimming cut the record gets TRIMQRY alone."""
    df_trim = read_trim_table(_align(0, 100), _align(10, 90), _align(10, 90))

    assert _filter(df_trim, 'DEL', 10, 11) == ['TRIMQRY']
    assert _filter(df_trim, 'DEL', 90, 91) == ['TRIMQRY']
    assert _filter(df_trim, 'DEL', 11, 12) == []


def test_trim_filter_untrimmed():
    """Ends of a record trimming did not cut filter nothing, even a deletion on the record's first or last base."""
    df_trim = read_trim_table(_align(0, 100), _align(0, 100), _align(0, 100))

    assert df_trim.is_empty()
    assert _filter(df_trim, 'DEL', 0, 1) == []
    assert _filter(df_trim, 'DEL', 100, 101) == []


def test_trim_filter_whole_record():
    """Every variant of a record removed by trimming is filtered."""
    df_trim = read_trim_table(_align(0, 100), _align(0, 100), _align(0, 100).clear())

    assert _filter(df_trim, 'DEL', 50, 51) == ['TRIMREF']
    assert _filter(df_trim, 'SNV', 50, 51) == ['TRIMREF']
    assert _filter(df_trim, 'INV', 20, 80) == ['TRIMREF']


@pytest.mark.parametrize('qry_pos, qry_end, expected', [
    (5, 50, []),             # Center 27 kept, though trimming removed query bases 5-9
    (60, 100, []),           # Center 80 kept, though trimming removed query bases 90-99
    (80, 100, ['TRIMREF']),  # Center 90 trimmed
    (0, 10, ['TRIMREF']),    # Whole inversion trimmed
    (20, 80, []),            # Nothing trimmed
])
def test_trim_filter_inv_center(df_trim, qry_pos, qry_end, expected):
    """An inversion is filtered only if the query base at its center is trimmed."""
    assert _filter(df_trim, 'INV', qry_pos, qry_end) == expected


@pytest.mark.parametrize('cut', range(55, 96))
def test_trim_filter_inv_redundant(cut):
    """Of two calls of one inversion from redundant records, exactly one passes wherever trimming cuts the overlap.

    Records 0 and 1 align query bases [0, 100) and [50, 150), so query trimming keeps [0, cut) in record 0 and
    [cut, 150) in record 1. Both records call an inversion on query bases [55, 95).
    """
    def _align2(end_0: int, pos_1: int) -> pl.LazyFrame:
        return pl.LazyFrame(
            {'align_index': [0, 1], 'qry_id': ['q1', 'q1'], 'qry_pos': [0, pos_1], 'qry_end': [end_0, 150]},
            schema={col: schema.ALIGN[col] for col in ('align_index', 'qry_id', 'qry_pos', 'qry_end')},
        )

    df_trim = read_trim_table(_align2(100, 50), _align2(cut, cut), _align2(cut, cut))

    filters = [_filter(df_trim, 'INV', 55, 95, align_index) for align_index in (0, 1)]

    assert sorted(filters) == [[], ['TRIMQRY']]
