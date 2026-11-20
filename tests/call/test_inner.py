"""Tests for inner variants of remapped insertions (pav3.call.integrate.remap_inner_link and apply_inner_link)."""

import polars as pl

from pav3 import schema
from pav3.call.integrate import apply_inner_link, remap_inner_link
from pav3.lgsv.remap import REMAP_ACTION_SCHEMA


def _remap() -> pl.LazyFrame:
    """Records mapped from three insertions (two records for the first)."""
    return pl.LazyFrame({
        'align_index': [100, 101, 102, 103],
        'var_align_index': [1, 1, 2, 3],
        'var_qry_pos': [1000, 1000, 5000, 9000],
        'var_qry_end': [1500, 1500, 5300, 9400],
    }, schema_overrides={'align_index': pl.Int32, 'var_align_index': pl.Int32})


def _insdel() -> pl.LazyFrame:
    """Intra-alignment calls. The third insertion was replaced by a large variant call and is not in the table."""
    return pl.LazyFrame({
        'id': ['chr1-10-INS-500', 'chr1-20-INS-300', 'chr1-30-DEL-10'],
        'vartype': ['INS', 'INS', 'DEL'],
        'qry_pos': [1000, 5000, 5300],
        'qry_end': [1500, 5300, 5301],
        'align_source': [[1], [2], [2]],
        'filter': [[], ['DISCORD', 'TRIMREF'], []],
        'discord': [[], ['chr1-15-DEL-1000'], []],
    }, schema_overrides={
        'align_source': pl.List(pl.Int32), 'filter': pl.List(pl.String), 'discord': pl.List(pl.String),
    })


def _action() -> pl.LazyFrame:
    return pl.DataFrame([{
        'var_align_index': 3, 'var_qry_pos': 9000, 'var_qry_end': 9400, 'vartype': 'INS', 'action': 'REPLACE',
        'lg_vartype': 'CPX', 'var_index': 7, 'dup': None,
    }], schema=REMAP_ACTION_SCHEMA).lazy()


def _call() -> pl.LazyFrame:
    return pl.LazyFrame({
        'var_index': [7, 8], 'id': ['chr1-30-CPX-400', 'chr1-90-DEL-100'], 'filter': [['LCALIGN'], []],
    }, schema_overrides={'var_index': pl.UInt32, 'filter': pl.List(pl.String)})


def test_remap_inner_link():
    """Records link to their insertion, or to the call replacing it."""
    df = remap_inner_link(_remap(), _insdel(), _action(), _call()).collect()

    assert df.sort('align_index').rows() == [
        (100, 'chr1-10-INS-500', [], []),
        (101, 'chr1-10-INS-500', [], []),
        (102, 'chr1-20-INS-300', ['DISCORD', 'TRIMREF'], ['chr1-15-DEL-1000']),
        (103, 'chr1-30-CPX-400', ['LCALIGN'], None),
    ]


def test_apply_inner_link():
    """Inner variants are never PASS, take the filters (and discordant variants) of the call they belong to, and link
    to it."""
    df_link = remap_inner_link(_remap(), _insdel(), _action(), _call())

    df = pl.LazyFrame({
        'id': ['chr5-1-SNV-A-C', 'chr5-2-SNV-A-G', 'chr5-3-SNV-A-T', 'chr5-4-SNV-G-T'],
        'align_source': [[100], [102], [103], [999]],
        'filter': [[], ['MAPQ'], [], []],
    }, schema_overrides={'align_source': pl.List(pl.Int32), 'filter': pl.List(pl.String)})

    df = apply_inner_link(df, df_link).collect()

    assert df.columns == ['id', 'align_source', 'filter', 'inner', 'discord']
    assert df.schema['inner'] == schema.VARIANT['inner']

    assert df.select('id', 'filter', 'inner', 'discord').rows() == [
        ('chr5-1-SNV-A-C', ['INNER'], ['chr1-10-INS-500'], []),
        ('chr5-2-SNV-A-G', ['DISCORD', 'INNER', 'MAPQ', 'TRIMREF'], ['chr1-20-INS-300'], ['chr1-15-DEL-1000']),
        ('chr5-3-SNV-A-T', ['INNER', 'LCALIGN'], ['chr1-30-CPX-400'], []),
        ('chr5-4-SNV-G-T', ['INNER'], [], []),  # Record not linked to a call
    ]
