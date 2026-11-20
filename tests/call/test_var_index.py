"""Tests for variant indexes ("var_index"), deterministic ID versions, and call table checks."""

import polars as pl
import pytest

from pav3 import const, schema
from pav3.call.integrate import check_call_tables, id_and_version, number_derived
from pav3.call.intra import _SeqWindow
from pav3.call.util import add_var_index, sort_total, var_index_source_expr, var_index_start


#
# Variant index ranges
#

def test_var_index_start():
    """Each source starts its own range."""
    assert var_index_start('inter') == 0
    assert var_index_start('intra_snv') == 1 << const.VAR_INDEX_SOURCE_SHIFT
    assert var_index_start('derived') == const.VAR_INDEX_SOURCE['derived'] << const.VAR_INDEX_SOURCE_SHIFT

    starts = sorted(var_index_start(source) for source in const.VAR_INDEX_SOURCE)
    assert len(set(starts)) == len(starts)
    assert starts[-1] + (1 << const.VAR_INDEX_SOURCE_SHIFT) - 1 <= 2**32 - 1  # Fits "var_index" (UInt32)

    with pytest.raises(ValueError, match='Unknown variant index source'):
        var_index_start('intra')


@pytest.mark.parametrize('lazy', [False, True])
def test_add_var_index(lazy):
    """Variants are numbered in table order from the source's start plus the offset.

    The source can be read back from the index.
    """
    df = pl.DataFrame({'id': ['a', 'b', 'c'], 'var_index': [9, 9, 9]})

    df_index = add_var_index(df.lazy() if lazy else df, 'inner_insdel', offset=10)
    df_index = df_index.collect() if lazy else df_index

    start = var_index_start('inner_insdel')

    assert df_index.columns == ['var_index', 'id']
    assert df_index.schema['var_index'] == schema.VARIANT['var_index']
    assert df_index['var_index'].to_list() == [start + 10, start + 11, start + 12]
    assert df_index.select(var_index_source_expr())['var_index_source'].to_list() == ['inner_insdel'] * 3


def test_add_var_index_overflow():
    """A source cannot number more variants than its range holds."""
    df = pl.DataFrame({'id': ['a', 'b', 'c']})

    add_var_index(df, 'intra_snv', offset=(1 << const.VAR_INDEX_SOURCE_SHIFT) - 3)

    with pytest.raises(ValueError, match='Too many variants'):
        add_var_index(df, 'intra_snv', offset=(1 << const.VAR_INDEX_SOURCE_SHIFT) - 2)


#
# ID versions
#

def _versioned(df: pl.DataFrame, **kwargs) -> dict[int, str]:
    """Version IDs and return them by variant index."""
    return dict(id_and_version(df, **kwargs).select('var_index', 'id').collect().iter_rows())


def test_id_and_version_deterministic():
    """Versions do not depend on table order: passing variants first, then by variant index."""
    df = pl.DataFrame({
        'var_index': [5, 3, 8, 1, 7],
        'chrom': ['chr1'] * 5,
        'pos': [99, 99, 99, 99, 199],
        'vartype': ['INS'] * 5,
        'varlen': [10] * 5,
        'filter': [['TRIMREF'], ['TRIMREF'], [], ['MAPQ', 'TRIMREF'], ['TRIMREF']],
    }, schema_overrides={'var_index': pl.UInt32})

    expected = {
        8: 'chr1-100-INS-10',  # Passing
        3: 'chr1-100-INS-10.1',  # One filter, lower index
        5: 'chr1-100-INS-10.2',
        1: 'chr1-100-INS-10.3',  # Two filters
        7: 'chr1-200-INS-10',
    }

    for seed in range(10):
        assert _versioned(df.sample(fraction=1.0, shuffle=True, seed=seed)) == expected

    # Versions continue after existing IDs
    df_existing = pl.DataFrame({'id': ['chr1-100-INS-10', 'chr1-100-INS-10.1']})

    assert _versioned(df, existing_ids=[df_existing]) == {
        8: 'chr1-100-INS-10.2', 3: 'chr1-100-INS-10.3', 5: 'chr1-100-INS-10.4', 1: 'chr1-100-INS-10.5',
        7: 'chr1-200-INS-10',
    }


#
# Derived variants
#

def test_number_derived():
    """Derived variants are numbered by content, not input order, continuing from the offset."""
    df = pl.DataFrame({
        'chrom': ['chr1', 'chr1', 'chr2', 'chr1'],
        'pos': [100, 100, 50, 100],
        'end': [200, 200, 80, 200],
        'vartype': ['DUP'] * 4,
        'derived': ['chr1-1-CPX-5', 'chr1-1-CPX-5', 'chr2-1-INS-30', 'chr1-9-INS-100'],
        'qry_id': ['q1', 'q1', 'q2', 'q3'],
        'qry_pos': [10, 500, None, None],
        'qry_end': [110, 600, None, None],
        'align_source': [[4], [6], [], []],
        'filter': [['DERIVED']] * 4,
    })

    start = var_index_start('derived')

    expected = {
        ('chr1-1-CPX-5', 10): start + 7,
        ('chr1-1-CPX-5', 500): start + 8,
        ('chr1-9-INS-100', None): start + 9,
        ('chr2-1-INS-30', None): start + 10,
    }

    for seed in range(5):
        df_num, offset = number_derived([df.sample(fraction=1.0, shuffle=True, seed=seed)], offset=7)

        assert offset == 11
        assert {
            (derived, qry_pos): var_index
            for derived, qry_pos, var_index in df_num.select('derived', 'qry_pos', 'var_index').collect().iter_rows()
        } == expected


#
# Call table checks
#

def _tables() -> dict[str, pl.DataFrame]:
    """Get consistent call tables.

    The tables have an insertion, a complex variant, a duplication derived from the insertion, and SNVs inside the
    insertion (inner) and inside the complex variant (discordant).
    """
    return {
        'insdel': pl.DataFrame({
            'var_index': [var_index_start('intra_insdel')], 'id': ['chr1-10-INS-500'], 'derived': [None],
            'inner': [[]], 'discord': [[]],
        }),
        'cpx': pl.DataFrame({'var_index': [0], 'id': ['chr1-90-CPX-800']}),
        'dup': pl.DataFrame({
            'var_index': [var_index_start('derived')], 'id': ['chr2-5-DUP-500'], 'derived': ['chr1-10-INS-500'],
        }),
        'snv': pl.DataFrame({
            'var_index': [var_index_start('inner_snv'), var_index_start('intra_snv')],
            'id': ['chr2-7-SNV-A-C', 'chr1-95-SNV-G-T'],
            'inner': [['chr1-10-INS-500'], []],
            'discord': [[], ['chr1-90-CPX-800']],
        }),
    }


def test_check_call_tables():
    """Consistent tables pass; missing or repeated indexes and IDs, and unresolved links, are all reported."""
    check_call_tables(_tables())

    tables = _tables()
    tables['cpx'] = tables['cpx'].with_columns(pl.lit(var_index_start('intra_insdel')).alias('var_index'))
    tables['dup'] = tables['dup'].with_columns(pl.lit('chr1-10-INS-999').alias('derived'))
    tables['snv'] = tables['snv'].with_columns(
        pl.Series('discord', [[], ['chr1-90-CPX-801']]),
        pl.Series('id', ['chr2-7-SNV-A-C', None]),
    )

    with pytest.raises(RuntimeError) as exc_info:
        check_call_tables(tables)

    message = str(exc_info.value)

    assert 'Duplicate var_index: 2' in message
    assert 'Missing ID: 1' in message
    assert 'Unresolved "derived" link: 1' in message
    assert 'Unresolved "discord" link: 1' in message
    assert 'inner' not in message


#
# Total sort order
#

def test_sort_total():
    """Rows tied on the sort columns are ordered by their content, not by input order."""
    df = pl.DataFrame({
        'pos': [10, 10, 10, 5],
        'outer': [{'pos': 3}, {'pos': 1}, {'pos': 2}, {'pos': 9}],
        'filter': [['A'], ['B'], [], []],
    })

    expected = sort_total(df, 'pos').rows()

    assert expected[0] == (5, {'pos': 9}, [])

    for seed in range(10):
        assert sort_total(df.sample(fraction=1.0, shuffle=True, seed=seed), 'pos').rows() == expected


def test_seq_window():
    """A record's query window is indexed by sequence coordinates and rejects positions outside it."""
    window = _SeqWindow('ACGTA', 100)

    assert (window[100], window[104], window[101:104]) == ('A', 'A', 'CGT')

    for key in (99, 105, slice(98, 102), slice(103, 106)):
        with pytest.raises(IndexError, match='outside sequence region'):
            window[key]
