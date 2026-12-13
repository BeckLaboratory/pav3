"""Tests for intra-alignment inversion signatures and inversion regions (pav3.inv)."""

import polars as pl
import pytest

from pav3 import schema
from pav3.call.intra import variant_flag_inv
from pav3.inv import cluster_table_sig, inv_table_to_regions, merge_sig_regions
from pav3.params import PavParams
from pav3.region import Region

REF_LEN = 100_000_000
REF_FAI = pl.DataFrame({'chrom': ['chr1'], 'len': [REF_LEN]})


def _snv(positions: list[int], align_index: int = 0, chrom: str = 'chr1') -> pl.DataFrame:
    """SNV table with one SNV at each position, all from one alignment record."""
    return pl.DataFrame(
        {
            'chrom': chrom,
            'pos': positions,
            'end': [pos + 1 for pos in positions],
            'align_source': [[align_index]] * len(positions),
        },
        schema={'chrom': pl.String, 'pos': pl.Int64, 'end': pl.Int64, 'align_source': pl.List(pl.Int32)},
    )


def _sig(df: pl.DataFrame, **kwargs) -> list[tuple[int, int]]:
    """Signature windows for `df` as (pos, end) tuples."""
    return [
        (row['pos'], row['end'])
        for row in cluster_table_sig(df, REF_FAI, **kwargs).iter_rows(named=True)
    ]


#
# cluster_table_sig
#

def test_sig_window_is_extended_variant():
    """A window spans each variant extended by the flank on both sides (end included)."""
    assert _sig(_snv([1000]), cluster_flank=100, min_depth=1, min_window_size=0) == [(900, 1101)]


def test_sig_dense_cluster_in_sparse_background():
    """A dense SNV cluster in a long record with sparse background SNVs gives one window over the cluster.

    Depth counts the extended variants covering a position, so background SNVs never accumulate into a window that
    covers the rest of the record.
    """
    background = [500 + 1000 * i for i in range(3000)]  # 1 SNV/kbp over 3 Mbp
    cluster = [1_500_000 + 5 * i for i in range(120)]  # 120 SNVs in 600 bp

    df_sig = cluster_table_sig(_snv(sorted(background + cluster)), REF_FAI)

    assert df_sig.height == 1

    row = df_sig.row(0, named=True)

    assert 1_499_900 <= row['pos'] <= 1_500_100
    assert 1_500_500 <= row['end'] <= 1_500_700
    assert row['depth_max'] < 50


def test_sig_sparse_snvs_no_window():
    """Sparse SNVs never form a window, and depth does not accumulate along the record."""
    assert _sig(_snv([200_000 * i for i in range(15)])) == []


def test_sig_below_min_depth_not_emitted():
    """Only positions with at least `min_depth` extended variants form a window."""
    assert _sig(_snv(list(range(1000, 1019))), min_depth=20, min_window_size=0) == []  # 19 SNVs
    assert _sig(_snv(list(range(1000, 1020))), min_depth=20, min_window_size=0) == [(919, 1101)]  # 20 SNVs


def test_sig_min_window_size():
    """Windows shorter than `min_window_size` are dropped."""
    df = _snv(list(range(1000, 1020)))

    assert _sig(df, min_depth=20, min_window_size=182) == [(919, 1101)]
    assert _sig(df, min_depth=20, min_window_size=183) == []


def test_sig_reference_coordinates():
    """Windows are in reference coordinates and are not limited by query length."""
    assert _sig(_snv([50_000_000]), min_depth=1, min_window_size=0) == [(49_999_900, 50_000_101)]


def test_sig_clip_to_reference():
    """Windows are clipped to the reference sequence."""
    assert _sig(_snv([10]), min_depth=1, min_window_size=0) == [(0, 111)]
    assert _sig(_snv([REF_LEN - 10]), min_depth=1, min_window_size=0) == [(REF_LEN - 110, REF_LEN)]


def test_sig_alignment_records_separate():
    """Depth is counted per alignment record."""
    df = pl.concat([_snv(list(range(1000, 1010)), align_index=0), _snv(list(range(1000, 1010)), align_index=1)])

    assert _sig(df, min_depth=20, min_window_size=0) == []
    assert _sig(df, min_depth=10, min_window_size=0) == [(909, 1101), (909, 1101)]


#
# merge_sig_regions
#

def _regions(*regions: tuple) -> pl.DataFrame:
    """Signature regions from (pos, end, flag) or (pos, end, flag, align_index) tuples."""
    return pl.DataFrame(
        [
            {
                'chrom': 'chr1', 'pos': region[0], 'end': region[1], 'flag': [region[2]],
                'align_index': region[3] if len(region) > 3 else 0,
            }
            for region in regions
        ],
        schema={
            'chrom': pl.String, 'pos': pl.Int64, 'end': pl.Int64, 'flag': pl.List(pl.String), 'align_index': pl.Int32,
        },
    )


def _merged(df: pl.DataFrame, merge_flank: int = 1000) -> list[tuple]:
    return [
        (row['pos'], row['end'], row['align_index'], tuple(row['flag']), row['clusters'])
        for row in merge_sig_regions(df, merge_flank).iter_rows(named=True)
    ]


def test_merge_lone_region_kept():
    """A region that merges with no other region is kept."""
    assert _merged(_regions((5000, 5300, 'MATCH_INSDEL'))) == [(5000, 5300, 0, ('MATCH_INSDEL',), 1)]


def test_merge_chain():
    """Regions linked through other regions merge into one group (A-B, B-C)."""
    df = _regions(
        (0, 100, 'CLUSTER_SNV'),
        (1000, 1100, 'CLUSTER_INSDEL'),
        (2050, 2100, 'MATCH_INSDEL'),
        (10_000, 10_100, 'CLUSTER_SNV'),
    )

    assert _merged(df) == [
        (0, 2100, 0, ('CLUSTER_INSDEL', 'CLUSTER_SNV', 'MATCH_INSDEL'), 3),
        (10_000, 10_100, 0, ('CLUSTER_SNV',), 1),
    ]


def test_merge_nested():
    """A region inside an earlier region does not end the group."""
    df = _regions(
        (0, 10_000, 'CLUSTER_SNV'),
        (100, 200, 'MATCH_INSDEL'),
        (5000, 5100, 'CLUSTER_INSDEL'),
        (10_500, 10_600, 'CLUSTER_SNV'),
    )

    assert _merged(df) == [(0, 10_600, 0, ('CLUSTER_INSDEL', 'CLUSTER_SNV', 'MATCH_INSDEL'), 4)]


def test_merge_flank_distance():
    """Regions merge if they are no more than `merge_flank` bp apart."""
    assert len(_merged(_regions((0, 100, 'CLUSTER_SNV'), (1100, 1200, 'CLUSTER_SNV')))) == 1
    assert len(_merged(_regions((0, 100, 'CLUSTER_SNV'), (1101, 1200, 'CLUSTER_SNV')))) == 2


def test_merge_alignment_records_separate():
    """Regions of different alignment records are not merged."""
    df = _regions((0, 100, 'CLUSTER_SNV', 0), (50, 150, 'CLUSTER_INSDEL', 1))

    assert _merged(df) == [
        (0, 100, 0, ('CLUSTER_SNV',), 1),
        (50, 150, 1, ('CLUSTER_INSDEL',), 1),
    ]


#
# variant_flag_inv
#

def _variants(rows: list[tuple]) -> tuple[pl.DataFrame, pl.DataFrame]:
    """SNV and INS/DEL tables from (vartype, pos, varlen, align_index) tuples."""
    records = [
        {
            'chrom': 'chr1',
            'pos': pos,
            'end': pos + (varlen if vartype == 'DEL' else 1),
            'id': f'chr1-{pos + 1}-{vartype}-{varlen}',
            'vartype': vartype,
            'varlen': varlen,
            'filter': [],
            'qry_id': f'qry{align_index}',
            'qry_pos': pos,
            'qry_end': pos + (varlen if vartype == 'INS' else 1),
            'qry_rev': False,
            'call_source': 'INTRA',
            'var_score': 0.0,
            'align_source': [align_index],
        }
        for vartype, pos, varlen, align_index in rows
    ]

    df = pl.DataFrame(records, schema={col: schema.VARIANT[col] for col in records[0]})

    return (
        df.filter(pl.col('vartype') == 'SNV').drop('varlen'),
        df.filter(pl.col('vartype') != 'SNV'),
    )


def _flagged(rows: list[tuple]) -> list[tuple]:
    df_snv, df_insdel = _variants(rows)

    return [
        (row['align_index'], tuple(row['flag']))
        for row in variant_flag_inv(df_snv, df_insdel, REF_FAI, PavParams()).iter_rows(named=True)
    ]


def _snv_cluster(pos: int, align_index: int = 0) -> list[tuple]:
    return [('SNV', pos + 5 * i, 1, align_index) for i in range(120)]


def _indel_cluster(pos: int, align_index: int = 0) -> list[tuple]:
    return [('DEL' if i % 2 else 'INS', pos + 10 * i, 2, align_index) for i in range(60)]


def test_flag_lone_matched_insdel():
    """A matched INS and DEL with no other signature nearby is flagged."""
    assert _flagged([('DEL', 100_000, 300, 0), ('INS', 100_400, 300, 0)]) == [(0, ('MATCH_INSDEL',))]


def test_flag_snv_only_not_flagged():
    """A region with only SNV clusters is not flagged."""
    assert _flagged(_snv_cluster(100_000)) == []


def test_flag_snv_with_indel_cluster():
    """An SNV cluster merged with an indel cluster of the same record is flagged."""
    assert _flagged(_snv_cluster(100_000) + _indel_cluster(101_000)) == [(0, ('CLUSTER_INSDEL', 'CLUSTER_SNV'))]


def test_flag_snv_cluster_other_record():
    """An SNV cluster does not merge with an indel cluster of another alignment record."""
    assert _flagged(_snv_cluster(100_000, 0) + _indel_cluster(101_000, 1)) == [(1, ('CLUSTER_INSDEL',))]


#
# inv_table_to_regions
#

REGION_QRY = Region('qry1', 10_000, 11_000, False, 3, 3)


def _inv_table(states: list[int], index_start: list[int], index_end: list[int]) -> pl.DataFrame:
    return pl.DataFrame({'inv_state': states, 'index_start': index_start, 'index_end': index_end})


def test_inv_regions_inverted_repeats():
    """With inverted repeats, the inner region is the inverted state only and the outer region includes the repeats."""
    inner, outer = inv_table_to_regions(
        _inv_table([0, 1, 2, 3, 4], [0, 100, 200, 500, 600], [99, 199, 499, 599, 999]),
        REGION_QRY,
    )

    assert (inner.chrom, inner.pos, inner.end) == ('qry1', 10_200, 10_500)
    assert (outer.chrom, outer.pos, outer.end) == ('qry1', 10_100, 10_600)
    assert (inner.pos_align_index, inner.end_align_index) == (3, 3)


def test_inv_regions_no_inverted_repeats():
    """Without inverted repeats, the inner and outer regions are the same."""
    inner, outer = inv_table_to_regions(_inv_table([0, 5, 4], [0, 100, 500], [99, 499, 999]), REGION_QRY)

    assert (inner.pos, inner.end) == (outer.pos, outer.end) == (10_100, 10_500)


@pytest.mark.parametrize('states', [[0, 2, 4], [0, 1, 2, 4]])
def test_inv_regions_unexpected_states(states):
    """An unexpected state progression gives no regions."""
    n = len(states)

    assert inv_table_to_regions(
        _inv_table(states, [i * 100 for i in range(n)], [i * 100 + 99 for i in range(n)]),
        REGION_QRY,
    ) == (None, None)
