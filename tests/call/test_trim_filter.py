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


def _filter(df_trim: pl.DataFrame, vartype: str, qry_pos: int, qry_end: int) -> list[str]:
    df = pl.LazyFrame(
        {'vartype': [vartype], 'qry_pos': [qry_pos], 'qry_end': [qry_end], 'align_source': [[0]], 'filter': [[]]},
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
