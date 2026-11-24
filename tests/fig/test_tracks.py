"""Tests for UCSC track tables (pav3.fig.tracks)."""

from pathlib import Path

import polars as pl
import pytest

from pav3 import const
from pav3 import schema
from pav3.align.remap import INS_LINK_SCHEMA
from pav3.call.util import var_index_start
from pav3.fig import const as fig_const
from pav3.fig import tracks
from pav3.fig import util as fig_util
from pav3.lgsv.interval import SEGMENT_TABLE_SCHEMA
from pav3.lgsv.remap import REMAP_ACTION_SCHEMA
from pav3.lgsv.struct import REF_TRACE_SCHEMA

DF_FAI = pl.DataFrame({'chrom': ['chr1', 'chr2'], 'len': [1_000_000, 1_000_000]})

CPX_A = 'chr1-2001-CPX-1000'
CPX_B = 'chr2-2001-CPX-100'
CPX_C = 'chr1-501001-CPX-500'

FEATURE_SCHEMA = {col: pl.Float32 for col in ('score', 'score_prop', 'match_prop', 'qry_prop')}


#
# Helpers
#

def _write(
        tmp_path: Path,
        name: str,
        rows: list[dict],
        table_schema: dict,
) -> Path:
    """Write rows to a Parquet file with column types from a schema."""
    path = tmp_path / f'{name}.parquet'

    cols = list(dict.fromkeys(col for row in rows for col in row))

    pl.DataFrame(
        [{col: row.get(col, None) for col in cols} for row in rows],
        schema={col: table_schema[col] for col in cols},
        orient='row',
    ).write_parquet(path)

    return path


def _collect(chunk_iter) -> pl.DataFrame:
    """Collect track chunks (all fields are strings after `set_default_as_types`)."""
    return pl.concat([chunk.collect() for chunk in chunk_iter])


def _by_id(df: pl.DataFrame, key: str = 'id') -> dict[str, dict]:
    return {row[key]: row for row in df.iter_rows(named=True)}


def _as_fields(as_lines: list[str]) -> list[str]:
    return [line.split()[1].rstrip(';') for line in as_lines[3:-1]]


def _as_types(as_lines: list[str]) -> list[str]:
    return [line.split()[0] for line in as_lines[3:-1]]


def _var_color(vartype: str, is_pass: bool) -> str:
    color = fig_const.COLOR_VARTYPE[vartype]
    return fig_util.color_to_ucsc_string(
        color if is_pass else fig_util.lighten_color(color, fig_const.FILTER_LIGHTEN)
    )


def _struct_color(struct_type: str, level: int) -> str:
    color = fig_const.CPX_STRUCT_COLOR[struct_type]

    if struct_type in {'DEL', 'NML'}:
        return fig_util.color_to_ucsc_string(color)

    return fig_util.color_to_ucsc_string(fig_util.tint_color(color, fig_const.CPX_STRUCT_INTENSITY[level]))


def _align_row(**kwargs) -> dict:
    """Alignment record with defaults."""
    return {
        'chrom': 'chr1', 'pos': 0, 'end': 1000, 'align_index': 0, 'filter': [], 'qry_id': 'q1', 'qry_pos': 0,
        'qry_end': 1000, 'qry_order': 0, 'rg': None, 'mapq': 60, 'is_rev': False, 'flags': 0,
        'align_ops': {'op_code': [7], 'op_len': [1000]}, 'alignment_source': const.ALIGNMENT_SOURCE_ALIGNER,
        'score': 1000.0, 'score_prop': 1.0, 'match_prop': 1.0, 'qry_prop': 1.0,
        **kwargs,
    }


#
# Field tables
#

def test_schema_fields_in_track_tables():
    """Every variant and alignment table column is a track field or deliberately left out.

    A new column fails this test until it is added to a track field table or to the exclusion list.
    """
    var_fields = set(tracks._read_df_as(tracks.VAR_TRACK_TABLE_FILENAME)['field'])
    align_fields = set(tracks._read_df_as(tracks.ALIGN_TRACK_TABLE_FILENAME)['field'])

    assert set(schema.VARIANT) - var_fields - tracks.VARIANT_EXCLUDED_FIELDS == set()
    assert set(schema.ALIGN) - align_fields - tracks.ALIGN_EXCLUDED_FIELDS == set()

    assert tracks.VARIANT_EXCLUDED_FIELDS <= set(schema.VARIANT)
    assert tracks.ALIGN_EXCLUDED_FIELDS <= set(schema.ALIGN)


@pytest.mark.parametrize('filename', [
    tracks.ALIGN_TRACK_TABLE_FILENAME,
    tracks.ALIGN_FILL_TRACK_TABLE_FILENAME,
    tracks.ALIGN_INSREMAP_TRACK_TABLE_FILENAME,
    tracks.VAR_TRACK_TABLE_FILENAME,
    tracks.CPX_STRUCT_TRACK_TABLE_FILENAME,
])
def test_field_table_format(filename):
    """Field tables have unique fields and AS names, and AS-safe descriptions."""
    df_as = tracks._read_df_as(filename)

    assert df_as.schema['required'] == pl.Boolean
    assert df_as['field'].is_unique().all()
    assert df_as['name'].is_unique().all()
    assert not df_as['desc'].str.contains(r'["\t;]').any()


#
# INS/DEL/SNV tracks
#

def _insdel_table(tmp_path: Path) -> Path:
    return _write(tmp_path, 'call_insdel', [
        {
            'chrom': 'chr1', 'pos': 100, 'end': 101, 'id': 'chr1-101-INS-500', 'vartype': 'INS',
            'varsubtype': 'DUP:TANDEM', 'varlen': 500, 'filter': [], 'qry_id': 'q1', 'qry_pos': 1000,
            'qry_end': 1500, 'qry_rev': False, 'call_source': 'INTRA', 'align_source': [1],
            'dup': [{'chrom': 'chr1', 'pos': 2000, 'end': 2500, 'is_rev': False, 'is_tandem': True}],
            'var_index': var_index_start('intra_insdel'), 'derived': None, 'discord': [], 'inner': [],
        },
        {
            'chrom': 'chr1', 'pos': 2200, 'end': 2300, 'id': 'chr1-2201-DEL-100', 'vartype': 'DEL',
            'varsubtype': None, 'varlen': 100, 'filter': ['INNER'], 'qry_id': 'q2', 'qry_pos': 50, 'qry_end': 51,
            'qry_rev': False, 'call_source': 'INTRA', 'align_source': [100], 'dup': None,
            'var_index': var_index_start('inner_insdel'), 'derived': None, 'discord': [],
            'inner': ['chr1-101-INS-500'],
        },
        {
            'chrom': 'chr1', 'pos': 3000, 'end': 3100, 'id': 'chr1-3001-DEL-100', 'vartype': 'DEL',
            'varsubtype': None, 'varlen': 100, 'filter': ['DERIVED'], 'qry_id': 'q1', 'qry_pos': None,
            'qry_end': None, 'qry_rev': False, 'call_source': 'DERIVED', 'align_source': [1, 2], 'dup': None,
            'var_index': var_index_start('derived'), 'derived': CPX_A, 'discord': [], 'inner': [],
        },
    ], schema.VARIANT)


def test_insdel_inner_derived(tmp_path):
    """Inner and derived variants are drawn faded and carry the variant they belong to."""
    chunk_iter, as_lines = tracks.call_hap_insdelsnv(
        {'asm_name': 'S1', 'hap': 'h1', 'callset_path': _insdel_table(tmp_path), 'varclass': 'svindel',
         'vartype': 'insdel'},
        df_fai=DF_FAI,
    )

    df = _collect(chunk_iter)
    assert len(df.columns) == len(_as_fields(as_lines))

    rec = _by_id(df)

    ins = rec['chr1-101-INS-500']
    assert ins['var_index_source'] == 'intra_insdel'
    assert ins['filter'] == ''
    assert ins['dup'] == 'chr1:2000-2500(+,TD)'
    assert ins['varsubtype'] == 'DUP:TANDEM'
    assert ins['color'] == _var_color('INS', True)

    inner = rec['chr1-2201-DEL-100']
    assert inner['var_index_source'] == 'inner_insdel'
    assert inner['inner'] == 'chr1-101-INS-500'
    assert inner['color'] == _var_color('DEL', False)

    derived = rec['chr1-3001-DEL-100']
    assert derived['var_index_source'] == 'derived'
    assert derived['derived'] == CPX_A
    assert derived['qry_region'] == '.'
    assert derived['color'] == _var_color('DEL', False)


@pytest.mark.parametrize('center_ins, expected', [
    (True, ('0', '351')),  # 101 + 500 // 2 = 351, 351 - 500 clipped to the chromosome start
    (False, ('100', '600')),
])
def test_insdel_ins_lines(tmp_path, center_ins, expected):
    """Insertions have a thick 1 bp insertion site and thin lines adding up to the insertion length."""
    chunk_iter, _ = tracks.call_hap_insdelsnv(
        {'asm_name': 'S1', 'hap': 'h1', 'callset_path': _insdel_table(tmp_path), 'varclass': 'sv',
         'vartype': 'insdel'},
        df_fai=DF_FAI,
        center_ins=center_ins,
    )

    ins = _by_id(_collect(chunk_iter))['chr1-101-INS-500']

    assert (ins['pos'], ins['end'], ins['pos_thick'], ins['end_thick']) == (*expected, '100', '101')


#
# INV/DUP track
#

def test_invdup(tmp_path):
    """Every inversion and duplication is drawn, including those derived from complex variants."""
    outer = {'chrom': 'chr1', 'pos': 9900, 'end': 11100}

    path_inv = _write(tmp_path, 'call_inv', [
        {
            'chrom': 'chr1', 'pos': 10000, 'end': 11000, 'id': 'chr1-10001-INV-1000', 'vartype': 'INV',
            'varlen': 1000, 'filter': [], 'qry_id': 'q1', 'qry_pos': 0, 'qry_end': 1000, 'qry_rev': False,
            'call_source': 'INTER', 'align_source': [1, 2, 3], 'outer_ref': outer,
            'outer_qry': {'chrom': 'q1', 'pos': 0, 'end': 1200}, 'align_gap': 5, 'var_index': 1, 'derived': None,
        },
        {
            'chrom': 'chr1', 'pos': 5000, 'end': 5500, 'id': 'chr1-5001-INV-500', 'vartype': 'INV',
            'varlen': 500, 'filter': ['DERIVED'], 'qry_id': 'q1', 'qry_pos': 1000, 'qry_end': 1500, 'qry_rev': False,
            'call_source': 'DERIVED', 'align_source': [11], 'outer_ref': {'chrom': 'chr1', 'pos': 5000, 'end': 5500},
            'outer_qry': {'chrom': 'q1', 'pos': 1000, 'end': 1500}, 'align_gap': None,
            'var_index': var_index_start('derived'), 'derived': CPX_A,
        },
    ], schema.VARIANT)

    path_dup = _write(tmp_path, 'call_dup', [
        {
            'chrom': 'chr1', 'pos': start, 'end': start + 100, 'id': f'chr1-{start + 1}-DUP-100', 'vartype': 'DUP',
            'varsubtype': subtype, 'varlen': 100, 'filter': ['DERIVED'], 'qry_id': 'q1', 'qry_pos': None,
            'qry_end': None, 'qry_rev': False, 'call_source': 'DERIVED', 'align_source': [1],
            'var_index': var_index_start('derived') + i + 1, 'derived': derived,
        }
        for i, (start, subtype, derived) in enumerate([
            (2000, 'DUP:TANDEM', CPX_A),
            (5000, 'DUP', CPX_A),
            (7000, 'DUP:INV', 'chr1-101-INS-500'),
        ])
    ], schema.VARIANT)

    chunk_iter, as_lines = tracks.call_hap_invdup(
        {'asm_name': 'S1', 'hap': 'h1', 'callset_path_inv': path_inv, 'callset_path_dup': path_dup,
         'varclass': 'sv', 'vartype': 'invdup'},
    )

    assert as_lines[1] == '"PAV Call Hap (S1-h1: SV INV/DUP)"'

    rec = _by_id(_collect(chunk_iter))

    assert set(rec) == {
        'chr1-10001-INV-1000', 'chr1-5001-INV-500', 'chr1-2001-DUP-100', 'chr1-5001-DUP-100', 'chr1-7001-DUP-100',
    }

    inv = rec['chr1-10001-INV-1000']
    assert (inv['pos'], inv['end'], inv['pos_thick'], inv['end_thick']) == ('9900', '11100', '10000', '11000')
    assert inv['align_gap'] == '5'
    assert inv['color'] == _var_color('INV', True)

    assert rec['chr1-5001-INV-500']['derived'] == CPX_A
    assert rec['chr1-5001-INV-500']['color'] == _var_color('INV', False)

    for dup_id, subtype in (('chr1-2001-DUP-100', 'DUP:TANDEM'), ('chr1-5001-DUP-100', 'DUP')):
        assert rec[dup_id]['derived'] == CPX_A
        assert rec[dup_id]['varsubtype'] == subtype
        assert rec[dup_id]['var_index_source'] == 'derived'
        assert rec[dup_id]['color'] == _var_color('DUP', False)


#
# CPX track
#

def _cpx_tables(tmp_path: Path) -> tuple[Path, Path]:
    cpx_base = {
        'vartype': 'CPX', 'qry_id': 'q1', 'qry_pos': 0, 'qry_end': 1000, 'var_score': 1.0, 'seg': [], 'dup': [],
        'seg_n': 3, 'trace_qry': '', 'trace_ref': '',
    }

    path_cpx = _write(tmp_path, 'call_cpx', [
        {
            **cpx_base, 'chrom': 'chr1', 'pos': 2000, 'end': 2100, 'id': CPX_A, 'varsubtype': 'DEL', 'varlen': 1000,
            'filter': [], 'qry_rev': False, 'call_source': 'INTER', 'align_source': [10, 14], 'var_index': 1,
            'seq_ref_pos': 2000, 'seq_ref_end': 2100,
        },
        {
            **cpx_base, 'chrom': 'chr2', 'pos': 2000, 'end': 3000, 'id': CPX_B, 'varsubtype': '', 'varlen': 100,
            'filter': ['LCALIGN'], 'qry_rev': True, 'call_source': 'INTRA', 'align_source': [20, 22],
            'var_index': 2, 'seq_ref_pos': 2000, 'seq_ref_end': 3000,
        },
        {
            **cpx_base, 'chrom': 'chr1', 'pos': 501000, 'end': 501000, 'id': CPX_C, 'varsubtype': 'DUP',
            'varlen': 500, 'filter': ['MAPQ'], 'qry_rev': False, 'call_source': 'INTER', 'align_source': [30, 32],
            'var_index': 3, 'seq_ref_pos': 501000, 'seq_ref_end': 501000,
        },
    ], schema.VARIANT)

    seg_schema = SEGMENT_TABLE_SCHEMA | {'var_index': schema.VARIANT['var_index'], 'id': pl.String}

    def seg(var_index, seg_index, chrom, pos, end, qry_pos, qry_end, is_rev, is_anchor=False, filt=(),
            align_index=None):
        is_aligned = chrom is not None
        return {
            'chrom': chrom, 'pos': pos, 'end': end, 'filter': list(filt) if is_aligned else None,
            'filter_pass': is_aligned and not filt, 'is_anchor': is_anchor, 'is_aligned': is_aligned,
            'qry_id': 'q1', 'qry_pos': qry_pos, 'qry_end': qry_end, 'is_rev': is_rev,
            'len_ref': (end - pos) if is_aligned else 0, 'len_qry': qry_end - qry_pos, 'gap_ref': 0,
            'align_index': align_index, 'qry_order': 0, 'seg_index': seg_index, 'score': 1.0,
            'var_index': var_index, 'id': None,
        }

    path_seg = _write(tmp_path, 'inter_segment', [
        # A: forward, aligned segment, unaligned segment, aligned segment failing filters (anchors pass)
        seg(1, 0, 'chr1', 1000, 2000, 0, 1000, False, is_anchor=True, align_index=10),
        seg(1, 1, 'chr1', 5000, 5500, 1000, 1500, False, align_index=11),
        seg(1, 2, None, None, None, 1500, 1800, None),
        seg(1, 3, 'chr1', 8000, 8200, 1800, 2000, False, filt=('LCALIGN',), align_index=12),
        seg(1, 4, 'chr1', 2100, 3000, 2000, 2900, False, is_anchor=True, align_index=14),

        # B: reverse, unaligned segment
        seg(2, 0, 'chr2', 3000, 4000, 0, 1000, True, is_anchor=True, align_index=20),
        seg(2, 1, None, None, None, 1000, 1100, None),
        seg(2, 2, 'chr2', 1000, 2000, 1100, 2100, True, is_anchor=True, align_index=22),

        # C: an anchor fails filters, so aligned segments failing filters are in the structure
        seg(3, 0, 'chr1', 500000, 501000, 0, 1000, False, is_anchor=True, filt=('MAPQ',), align_index=30),
        seg(3, 1, 'chr1', 600000, 600500, 1000, 1500, False, filt=('LCALIGN',), align_index=31),
        seg(3, 2, 'chr1', 501000, 502000, 1500, 2500, False, is_anchor=True, align_index=32),

        # Not a complex variant
        seg(99, 0, 'chr2', 9000, 10000, 0, 1000, False, is_anchor=True, align_index=40),
        seg(99, 1, 'chr2', 10000, 11000, 1000, 2000, True, align_index=41),
        seg(99, 2, 'chr2', 11000, 12000, 2000, 3000, False, is_anchor=True, align_index=42),
    ], seg_schema)

    return path_cpx, path_seg


def test_cpx(tmp_path):
    """Complex variants and their segments."""
    path_cpx, path_seg = _cpx_tables(tmp_path)

    chunk_iter, as_lines = tracks.call_hap_cpx(
        {'asm_name': 'S1', 'hap': 'h1', 'callset_path_cpx': path_cpx, 'callset_path_segment': path_seg,
         'varclass': 'sv', 'vartype': 'cpx'},
        df_fai=DF_FAI,
    )

    df = _collect(chunk_iter)
    rec = _by_id(df)

    def coords(rec_id):
        r = rec[rec_id]
        return tuple(int(r[col]) for col in ('pos', 'end', 'pos_thick', 'end_thick')) + (r['chrom'], r['vartype'])

    assert set(rec) == {
        CPX_A, f'{CPX_A}:1', f'{CPX_A}:2', f'{CPX_A}:3', CPX_B, f'{CPX_B}:1', CPX_C, f'{CPX_C}:1',
    }

    # Complex variant: thick between anchors, thin to the variant length
    assert coords(CPX_A) == (1550, 2550, 2000, 2100, 'chr1', 'CPX')
    assert rec[CPX_A]['seq_ref_region'] == 'chr1:2001-2100'
    assert rec[CPX_A]['varsubtype'] == 'DEL'
    assert rec[CPX_B]['varsubtype'] == '.'

    # Aligned segment in the structure
    assert coords(f'{CPX_A}:1') == (5000, 5500, 5000, 5500, 'chr1', 'CPX_DUP')
    assert rec[f'{CPX_A}:1']['cpx_info'] == 'Segment 1/3, len_ref=500, len_qry=500'
    assert rec[f'{CPX_A}:1']['varlen'] == '500'
    assert rec[f'{CPX_A}:1']['align_source'] == '11'

    # Unaligned segment after the aligned segment (forward): thick 1 bp at its end, 300 bp centered
    assert coords(f'{CPX_A}:2') == (5351, 5651, 5500, 5501, 'chr1', 'CPX_INS')
    assert rec[f'{CPX_A}:2']['varlen'] == '300'
    assert rec[f'{CPX_A}:2']['cpx_info'].startswith('Segment 2/3,')

    # Aligned segment failing filters with passing anchors: inserted sequence at the same breakpoint
    assert coords(f'{CPX_A}:3') == (5401, 5601, 5500, 5501, 'chr1', 'CPX_INS')
    assert rec[f'{CPX_A}:3']['cpx_info'] == (
        'Segment 3/3, len_ref=200, len_qry=200, not in structure, aligned=chr1:8001-8200(+), align_filter=LCALIGN'
    )

    for seg_id in (f'{CPX_A}:1', f'{CPX_A}:2', f'{CPX_A}:3'):
        assert rec[seg_id]['filter'] == ''
        assert rec[seg_id]['seq_ref_region'] == '.'
        assert rec[seg_id]['varsubtype'] == '.'
        assert rec[seg_id]['var_index'] == '1'

    assert rec[f'{CPX_A}:2']['color'] == _var_color('CPX_INS', True)

    # Reverse complex variant: the upstream anchor ends on the query at its reference start
    assert coords(f'{CPX_B}:1') == (2951, 3051, 3000, 3001, 'chr2', 'CPX_INS')
    assert rec[f'{CPX_B}:1']['color'] == _var_color('CPX_INS', False)
    assert rec[f'{CPX_B}:1']['call_source'] == 'INTRA'

    # Failed anchors: aligned segments failing filters are in the structure
    assert coords(f'{CPX_C}:1') == (600000, 600500, 600000, 600500, 'chr1', 'CPX_DUP')
    assert rec[f'{CPX_C}:1']['cpx_info'] == 'Segment 1/1, len_ref=500, len_qry=500, align_filter=LCALIGN'

    # Records are sorted within each chromosome
    for chrom in ('chr1', 'chr2'):
        pos_list = df.filter(pl.col('chrom') == chrom)['pos'].cast(pl.Int64).to_list()
        assert pos_list == sorted(pos_list)


def test_cpx_long_subtype(tmp_path):
    """A complex variant subtype longer than 255 characters (bedToBigBed's limit for "string" fields)."""
    path_cpx, path_seg = _cpx_tables(tmp_path)

    subtype = ':'.join(['DEL', 'INV'] * 50)

    pl.read_parquet(path_cpx).with_columns(
        pl.when(pl.col('id') == CPX_A)
        .then(pl.lit(subtype))
        .otherwise(pl.col('varsubtype'))
        .alias('varsubtype')
    ).write_parquet(path_cpx)

    chunk_iter, as_lines = tracks.call_hap_cpx(
        {'asm_name': 'S1', 'hap': 'h1', 'callset_path_cpx': path_cpx, 'callset_path_segment': path_seg,
         'varclass': 'sv', 'vartype': 'cpx'},
        df_fai=DF_FAI,
    )

    df = _collect(chunk_iter)

    assert len(subtype) > 255
    assert _by_id(df)[CPX_A]['varsubtype'] == subtype
    assert len(df.columns) == len(_as_types(as_lines))

    for col, as_type, as_name in zip(df.columns, _as_types(as_lines), _as_fields(as_lines)):
        if as_type == 'string':
            assert df[col].str.len_chars().max() <= 255, f'Field {as_name} exceeds 255 characters'


#
# CPX structure track
#

def _struct_tables(tmp_path: Path) -> tuple[Path, Path]:
    trace_schema = REF_TRACE_SCHEMA | {'var_index': schema.VARIANT['var_index'], 'id': pl.String}

    def trace(var_index, chrom, start, end, depth, trace_type):
        return {
            'chrom': chrom, 'pos': start, 'end': end, 'depth': depth, 'fwd_count': depth, 'rev_count': 0,
            'seg_index': [1], 'type': trace_type, 'var_index': var_index, 'id': None,
        }

    # The example of the track specification (pass): adjacent intervals in 100 bp steps
    example = [
        (2, 'DUP'), (3, 'MIXTRP'), (4, 'MIXQUAD'), (5, 'MIXHDUP'), (4, 'MIXQUAD'), (5, 'MIXHDUP'), (6, 'MIXHDUP'),
        (5, 'MIXHDUP'), (4, 'MIXQUAD'), (3, 'MIXTRP'), (2, 'MIXDUP'), (1, 'INV'),
    ]

    rows = [
        trace(1, 'chr1', 1000 + 100 * i, 1100 + 100 * i, depth, trace_type)
        for i, (depth, trace_type) in enumerate(example)
    ] + [
        # Filtered
        trace(2, 'chr1', 4900, 5000, 0, 'DEL'),
        trace(2, 'chr1', 5000, 5100, 2, 'DUP'),
        trace(2, 'chr1', 5100, 5200, 1, 'NML'),
        trace(2, 'chr1', 5200, 5300, 2, 'DUP'),
        trace(2, 'chr1', 5300, 5400, 2, 'DUP'),
        trace(2, 'chr1', 5500, 5600, 2, 'DUP'),  # Not adjacent
    ]

    path_trace = _write(tmp_path, 'inter_reftrace_cpx', rows, trace_schema)

    path_cpx = _write(tmp_path, 'call_cpx', [
        {'chrom': 'chr1', 'pos': 1000, 'end': 2200, 'id': 'chr1-1001-CPX-1200', 'vartype': 'CPX',
         'varsubtype': ':'.join(t for _, t in example), 'filter': [], 'var_index': 1},
        {'chrom': 'chr1', 'pos': 4900, 'end': 5600, 'id': 'chr1-4901-CPX-700', 'vartype': 'CPX',
         'varsubtype': 'DEL:DUP:NML:DUP:DUP', 'filter': ['LCALIGN'], 'var_index': 2},
        {'chrom': 'chr1', 'pos': 9000, 'end': 9000, 'id': 'chr1-9001-CPX-50', 'vartype': 'CPX',
         'varsubtype': '', 'filter': [], 'var_index': 3},
    ], schema.VARIANT)

    return path_cpx, path_trace


def test_cpx_struct(tmp_path):
    """Adjacent trace intervals of the same type and color are joined.

    Copy numbers at the darkest color are joined into a range.
    """
    path_cpx, path_trace = _struct_tables(tmp_path)

    def track(is_pass):
        chunk_iter, as_lines = tracks.call_hap_cpx_struct(
            {'asm_name': 'S1', 'hap': 'h1', 'callset_path_cpx': path_cpx, 'callset_path_ref_trace': path_trace,
             'varclass': 'sv'},
            is_pass=is_pass,
        )

        return _collect(chunk_iter), as_lines

    df, as_lines = track(True)

    assert as_lines[1] == '"PAV Call Hap (S1-h1: SV CPX structure, PASS)"'
    assert _as_fields(as_lines)[3] == 'name'

    var_id = 'chr1-1001-CPX-1200'

    assert df.select('label', 'pos', 'end', 'color').rows() == [
        (f'{var_id} (DUP 2x)', '1000', '1100', _struct_color('DUP', 2)),
        (f'{var_id} (MIX 3x)', '1100', '1200', _struct_color('MIX', 3)),
        (f'{var_id} (MIX 4-6x)', '1200', '1900', _struct_color('MIX', 4)),
        (f'{var_id} (MIX 3x)', '1900', '2000', _struct_color('MIX', 3)),
        (f'{var_id} (MIX 2x)', '2000', '2100', _struct_color('MIX', 2)),
        (f'{var_id} (INV 1x)', '2100', '2200', _struct_color('INV', 1)),
    ]

    mix = df.row(2, named=True)
    assert (mix['struct_type'], mix['copy_min'], mix['copy_max']) == ('MIX', '4', '6')
    assert mix['trace_type'] == 'MIXQUAD:MIXHDUP:MIXQUAD:MIXHDUP:MIXHDUP:MIXHDUP:MIXQUAD'
    assert (mix['pos_thick'], mix['end_thick'], mix['strand']) == ('1200', '1900', '.')
    assert mix['id'] == var_id
    assert mix['filter'] == ''

    # Filtered complex variants, no copy number for DEL and NML, intervals joined only if adjacent
    df, _ = track(False)

    var_id = 'chr1-4901-CPX-700'

    assert df.select('label', 'pos', 'end', 'color').rows() == [
        (f'{var_id} (DEL)', '4900', '5000', _struct_color('DEL', 0)),
        (f'{var_id} (DUP 2x)', '5000', '5100', _struct_color('DUP', 2)),
        (f'{var_id} (NML)', '5100', '5200', _struct_color('NML', 0)),
        (f'{var_id} (DUP 2x)', '5200', '5400', _struct_color('DUP', 2)),
        (f'{var_id} (DUP 2x)', '5500', '5600', _struct_color('DUP', 2)),
    ]

    assert set(df['filter']) == {'LCALIGN'}


def test_cpx_struct_colors():
    """Structure colors darken with copy number up to the maximum level."""
    color_table = tracks._read_cpx_struct_color_table().collect()

    for struct_type in ('DUP', 'INV', 'MIX'):
        levels = color_table.filter(pl.col('struct_type') == struct_type).sort('_level')

        assert levels['_level'].to_list() == list(range(1, fig_const.CPX_STRUCT_MAX_LEVEL + 1))

        brightness = [sum(int(c) for c in color.split(',')) for color in levels['color']]
        assert brightness == sorted(brightness, reverse=True)
        assert len(set(brightness)) == len(brightness)


#
# Alignment tracks
#

def test_align_source(tmp_path):
    """Alignment records report how they were produced."""
    align_schema = schema.ALIGN | FEATURE_SCHEMA

    path = _write(tmp_path, 'align_trim-qryref', [
        _align_row(align_index=0, pos=0, end=1000),
        _align_row(align_index=5, pos=2000, end=3000, alignment_source=const.ALIGNMENT_SOURCE_MERGE, is_rev=True),
    ], align_schema)

    df, as_lines = tracks.align([{'asm_name': 'S1', 'hap': 'h1', 'align_path': path, 'trim': 'qryref'}])
    df = df.collect()

    assert as_lines[0] == 'table PavAlignQryref'
    assert df['alignment_source'].to_list() == ['ALIGNER', 'MERGE']
    assert df['id'].to_list() == ['q1, hap=h1, idx=0, qry_ord=0', 'q1, hap=h1, idx=5, qry_ord=0, src=MERGE']
    assert df['strand'].to_list() == ['+', '-']
    assert 'alignSource' in _as_fields(as_lines)


def test_align_filled(tmp_path):
    """Filled loci are colored by haplotype and dimmed by trimming."""
    def recs(name, rows):
        return _write(tmp_path, name, [_align_row(**row) for row in rows], schema.ALIGN | FEATURE_SCHEMA)

    rec_1 = {'align_index': 1, 'pos': 1000, 'end': 10000, 'qry_pos': 0, 'qry_end': 9000}
    rec_2 = {'align_index': 2, 'pos': 20000, 'end': 30000, 'qry_pos': 0, 'qry_end': 10000, 'is_rev': True}
    rec_3 = {'align_index': 3, 'pos': 40000, 'end': 50000, 'qry_pos': 0, 'qry_end': 10000, 'filter': ['DEPTH']}

    align_def = {
        'asm_name': 'S1', 'hap': 'h1',
        'align_path_none': recs('none', [rec_1, rec_2, rec_3]),
        'align_path_qry': recs('qry', [rec_1, rec_2]),
        'align_path_qryref': recs('qryref', [rec_1, {**rec_2, 'pos': 25000, 'qry_end': 5000}]),
    }

    def locus(align_index, pos, end, qry_pos, qry_end):
        return {
            'chrom': 'chr1', 'pos': pos, 'end': end, 'qry_id': 'q1', 'qry_pos': qry_pos, 'qry_end': qry_end,
            'align_index': align_index, 'flank_align_index': {'up': 100 + align_index, 'dn': 200 + align_index},
            'merge_pass': 1,
        }

    from pav3.align.merge import FILLED_LOCI_SCHEMA

    align_def['filled_path'] = _write(tmp_path, 'filled', [
        locus(1, 2000, 3000, 1000, 2000),
        locus(1, 5000, 5000, 4000, 4500),
        locus(2, 21000, 22000, 8000, 9000),
        locus(3, 41000, 42000, 1000, 2000),
    ], FILLED_LOCI_SCHEMA)

    df, as_lines = tracks.align_filled([align_def])
    df = df.collect()

    assert as_lines[0] == 'table PavAlignFill'

    rows = {row['pos']: row for row in df.iter_rows(named=True)}

    assert [rows[pos]['trim_status'] for pos in ('2000', '5000', '21000', '41000')] == [
        'QRYREF', 'QRYREF', 'QRY', 'NONE'
    ]

    color = tracks._hap_colors(1)[0]
    assert rows['2000']['color'] == fig_util.color_to_ucsc_string(color)
    assert rows['21000']['color'] == fig_util.color_to_ucsc_string(
        fig_util.tint_color(color, fig_const.ALIGN_FILL_DIM_QRY)
    )
    assert rows['41000']['color'] == fig_util.color_to_ucsc_string(
        fig_util.lighten_color(color, fig_const.ALIGN_FILL_DIM_NONE)
    )
    assert len({rows[pos]['color'] for pos in ('2000', '21000', '41000')}) == 3

    # Zero-length loci are drawn as 1 bp
    zero = rows['5000']
    assert (zero['end'], zero['pos_thick'], zero['end_thick'], zero['len_ref'], zero['len_qry']) == (
        '5001', '5000', '5001', '0', '500'
    )

    assert rows['2000']['strand'] == '+'
    assert rows['21000']['strand'] == '-'
    assert (rows['21000']['flank_up'], rows['21000']['flank_dn']) == ('102', '202')
    assert rows['41000']['filter'] == 'DEPTH'
    assert rows['2000']['id'] == 'q1, hap=h1, idx=1, pass=1'
    assert rows['2000']['qry_region'] == 'q1:1001-2000'


def test_align_ins_remap(tmp_path):
    """Remapped insertion records link to the insertion, or the large variant call replacing it."""
    ins_kept = var_index_start('intra_insdel')
    ins_replaced = ins_kept + 1

    path_remap = _write(tmp_path, 'ins_remapped', [
        _align_row(
            align_index=100, pos=5000, end=5400, qry_pos=1000, qry_end=1400,
            alignment_source=const.ALIGNMENT_SOURCE_INS, var_index=ins_kept, var_id='chr1-10-INS-400',
            var_align_index=1, var_qry_pos=1000, var_qry_end=1400,
        ),
        _align_row(
            align_index=101, pos=8000, end=8300, qry_pos=3000, qry_end=3300, filter=['LCALIGN'],
            alignment_source=const.ALIGNMENT_SOURCE_INS, var_index=ins_replaced, var_id='chr1-30-INS-300',
            var_align_index=2, var_qry_pos=3000, var_qry_end=3300,
        ),
    ], schema.ALIGN | FEATURE_SCHEMA | INS_LINK_SCHEMA)

    path_insdel = _write(tmp_path, 'call_insdel', [
        {'var_index': ins_kept, 'id': 'chr1-10-INS-400', 'vartype': 'INS', 'filter': [], 'discord': []},
    ], schema.VARIANT)

    path_inv = _write(tmp_path, 'call_inv', [
        {'var_index': 3, 'id': 'chr1-90-INV-100', 'vartype': 'INV', 'filter': []},
    ], schema.VARIANT)

    path_cpx = _write(tmp_path, 'call_cpx', [
        {'var_index': 7, 'id': 'chr1-30-CPX-400', 'vartype': 'CPX', 'filter': ['LCALIGN']},
    ], schema.VARIANT)

    path_action = _write(tmp_path, 'inter_remap_ins', [
        {'var_index': ins_replaced, 'vartype': 'INS', 'action': 'REPLACE', 'lg_vartype': 'CPX', 'lg_var_index': 7,
         'dup': None},
    ], REMAP_ACTION_SCHEMA)

    df, as_lines = tracks.align_ins_remap([{
        'asm_name': 'S1', 'hap': 'h1', 'align_path': path_remap, 'callset_path_insdel': path_insdel,
        'callset_path_inv': path_inv, 'callset_path_cpx': path_cpx, 'remap_action_path': path_action,
    }])
    df = df.collect()

    assert as_lines[0] == 'table PavAlignInsRemap'
    assert {'callId', 'insVarIndex', 'insAlignIndex', 'insQryRegion', 'alignSource'} <= set(_as_fields(as_lines))

    assert df.select('align_index', 'call_id', 'ins_align_index', 'ins_qry_region', 'alignment_source').rows() == [
        ('100', 'chr1-10-INS-400', '1', 'q1:1001-1400', 'INS'),
        ('101', 'chr1-30-CPX-400', '2', 'q1:3001-3300', 'INS'),
    ]
    assert df['ins_var_index'].to_list() == [str(ins_kept), str(ins_replaced)]
    assert df['id'][0] == 'q1, hap=h1, idx=100, qry_ord=0, src=INS'
    assert df['trim'].to_list() == ['None', 'None']


#
# Output
#

def test_write_track_bed_unquoted(tmp_path):
    """Empty and other string fields are written without quotes ("bedToBigBed -tab" does not parse quotes)."""
    bed_path = tmp_path / 'track.bed'

    n = tracks.write_track_bed(
        [pl.LazyFrame({'chrom': ['chr1'], 'pos': ['0'], 'filter': [''], 'desc': ['a,b "c"']})],
        bed_path,
    )

    assert n == 1
    assert bed_path.read_text() == 'chr1\t0\t\ta,b "c"\n'
