"""Tests for merging haplotype callsets (pav3.workflow.call.merge_haplotypes)."""

import polars as pl
import pysam
import pytest

from pav3.call.util import var_index_start
from pav3.workflow.call import _merged_id_version_expr, get_merge_params, merge_haplotypes


def _snv(var_index: int, pos: int, alt: str) -> dict:
    """SNV call ("var_index" relative to the intra SNV range)."""
    return {
        'var_index': var_index_start('intra_snv') + var_index, 'chrom': 'chr1', 'pos': pos, 'end': pos + 1,
        'id': f'chr1-{pos + 1}-SNV-A-{alt}', 'vartype': 'SNV', 'ref': 'A', 'alt': alt, 'filter': [],
    }


def test_merge_var_index(tmp_path):
    """Merged variants link to their source variants by "var_index", which is not a column of the merged table."""
    ref_fa = tmp_path / 'ref.fa'
    ref_fa.write_text('>chr1\n' + 'A' * 1000 + '\n')
    pysam.faidx(str(ref_fa))

    hap_calls = {
        'h1': [_snv(5, 10, 'C'), _snv(2, 20, 'G')],
        'h2': [_snv(9, 10, 'C')],
    }

    callsets = [
        (
            pl.DataFrame(rows, schema_overrides={'var_index': pl.UInt32, 'filter': pl.List(pl.String)}).lazy()
            .with_columns(pl.col('var_index').alias('_index')),
            f'S-{hap}',
            {'sample': 'S', 'hap': hap},
        )
        for hap, rows in hap_calls.items()
    ]

    out_path = tmp_path / 'merged.parquet'

    merge_haplotypes('snv', callsets, ref_fa, out_path, merge_params=get_merge_params('snv'))

    df = pl.read_parquet(out_path)

    assert 'var_index' not in df.columns

    start = var_index_start('intra_snv')

    assert [
        (row['id'], [(src['hap'], src['var_index'] - start) for src in row['mg_src']])
        for row in df.sort('pos').iter_rows(named=True)
    ] == [
        ('chr1-11-SNV-A-C', [('h1', 5), ('h2', 9)]),
        ('chr1-21-SNV-A-G', [('h1', 2)]),
    ]


def test_merged_id_version():
    """Merged IDs are versioned by filter count, then by lead source variant, independent of table order."""
    def src(hap_index: int, var_index: int) -> dict:
        return {'src_index': hap_index, 'sample': 'S', 'hap': f'h{hap_index + 1}', 'var_index': var_index,
                'var_id': 'x'}

    df = pl.DataFrame({
        'id': ['chr1-11-INS-10', 'chr1-11-INS-10.1', 'chr1-11-INS-10', 'chr1-11-INS-10', 'chr1-50-INS-5'],
        'filter': [['TRIMREF'], ['TRIMREF'], [], ['TRIMREF'], ['TRIMREF']],
        'mg_src': [[src(0, 734)], [src(0, 733)], [src(1, 900)], [src(0, 2), src(1, 1)], [src(1, 7)]],
        'mg_src_lead': [0, 0, 0, 1, 0],
    })

    expected = {
        (1, 900): 'chr1-11-INS-10',  # Passing
        (0, 733): 'chr1-11-INS-10.1',
        (0, 734): 'chr1-11-INS-10.2',
        (1, 1): 'chr1-11-INS-10.3',  # Lead is the second source
        (1, 7): 'chr1-50-INS-5',
    }

    for seed in range(10):
        df_ver = df.sample(fraction=1.0, shuffle=True, seed=seed).lazy().with_columns(_merged_id_version_expr())

        assert {
            (lead['src_index'], lead['var_index']): var_id
            for var_id, lead in df_ver.select(
                'id', pl.col('mg_src').list.get(pl.col('mg_src_lead')).alias('lead')
            ).collect().iter_rows()
        } == expected


def test_merge_index_check(tmp_path):
    """Source variant indexes must be set and unique (agglovar joins merged variants to their lead on them)."""
    ref_fa = tmp_path / 'ref.fa'
    ref_fa.write_text('>chr1\n' + 'A' * 1000 + '\n')
    pysam.faidx(str(ref_fa))

    df = pl.DataFrame(
        [_snv(5, 10, 'C'), _snv(2, 20, 'G')], schema_overrides={'var_index': pl.UInt32, 'filter': pl.List(pl.String)}
    ).with_columns(pl.Series('_index', [7, None], dtype=pl.UInt32))

    with pytest.raises(ValueError, match='1 null and 0 repeated'):
        merge_haplotypes(
            'snv', [(df.lazy(), 'S-h1', {'sample': 'S', 'hap': 'h1'})], ref_fa, tmp_path / 'merged.parquet',
            merge_params=get_merge_params('snv'),
        )

    # A table written before every variant had "var_index" (the workflow sets "_index" from "var_index")
    df_stale = df.drop('var_index', '_index').lazy().with_columns(pl.col('var_index').alias('_index'))

    with pytest.raises(ValueError, match='re-run variant call integration'):
        merge_haplotypes(
            'snv', [(df_stale, 'S-h1', {'sample': 'S', 'hap': 'h1'})], ref_fa, tmp_path / 'merged.parquet',
            merge_params=get_merge_params('snv'),
        )
