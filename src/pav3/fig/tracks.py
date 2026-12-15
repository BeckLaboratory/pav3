"""Routines for creating tracks."""

__all__ = [
    'TRACK_RESOURCE',
    'ALIGN_EXCLUDED_FIELDS',
    'VARIANT_EXCLUDED_FIELDS',
    'call_hap_insdelsnv',
    'call_hap_invdup',
    'call_hap_cpx',
    'call_hap_cpx_struct',
    'cpx_struct_table',
    'align',
    'align_filled',
    'align_ins_remap',
    'get_track_desc_align',
    'rotate_map',
    'set_default_as_types',
    'write_track_bed',
]

from collections.abc import (
    Iterable,
    Iterator,
)
import itertools
import importlib.resources
from pathlib import Path
import re
from typing import Optional

import polars as pl

from . import const as fig_const
from . import util as fig_util
from ..call import expr
from ..call import integrate as call_integrate
from ..call import util as call_util

from .. import const
from .. import schema
from .. import util

TRACK_RESOURCE = 'pav3.data.tracks'

MG_STAT_FIELDS: tuple[str, ...] = tuple(
    struct_field.name for struct_field in schema.VARIANT['mg_stat'].inner.fields
)
"""Merge statistic fields in the order they are formatted into the "mg_stat" track column."""

CONTROL_CHAR_PATTERN = r'[\x00-\x1f\x7f]'
"""Control characters (including tab, newline, and carriage return) stripped from BED track fields."""

NUMERIC_AS_TYPES: frozenset[str] = frozenset({'int', 'uint', 'short', 'ushort', 'byte', 'ubyte', 'float'})
"""AutoSQL types that must be backed by a numeric column (array suffixes stripped before matching)."""

ITEM_RGB_FIELDS: frozenset[str] = frozenset({'color'})
"""Fields exempt from the numeric check: UCSC itemRgb fields are declared "uint" but hold "R,G,B" strings."""

ALIGN_TRACK_TABLE_FILENAME = 'alignment_track_fields.tsv'

ALIGN_FILL_TRACK_TABLE_FILENAME = 'align_fill_track_fields.tsv'

ALIGN_INSREMAP_TRACK_TABLE_FILENAME = 'align_insremap_track_fields.tsv'
"""Fields of the remapped insertion track added to the alignment track fields."""

VAR_TRACK_TABLE_FILENAME = 'variant_track_fields.tsv'

CPX_STRUCT_TRACK_TABLE_FILENAME = 'cpx_struct_track_fields.tsv'

ALIGN_EXCLUDED_FIELDS: frozenset[str] = frozenset({
    'qry_id', 'qry_pos', 'qry_end',  # Formatted into "qry_region"
    'is_rev',  # Formatted into "strand"
    'align_ops',
})
"""Alignment table columns (:const:`pav3.schema.ALIGN`) left out of alignment tracks."""

VARIANT_EXCLUDED_FIELDS: frozenset[str] = frozenset({
    'qry_id', 'qry_pos', 'qry_end',  # Formatted into "qry_region"
    'qry_rev',  # Variant track records are unstranded
    'outer_ref', 'outer_qry',  # Formatted into "inv_outer"
    'seq_ref_pos', 'seq_ref_end',  # Formatted into "seq_ref_region"
    'seq',
})
"""Variant table columns (:const:`pav3.schema.VARIANT`) left out of variant tracks."""

ALIGNMENT_SOURCE_LABEL: dict[int, str] = {
    const.ALIGNMENT_SOURCE_ALIGNER: 'ALIGNER',
    const.ALIGNMENT_SOURCE_MERGE: 'MERGE',
    const.ALIGNMENT_SOURCE_UNALIGNED: 'UNALIGNED',
    const.ALIGNMENT_SOURCE_INS: 'INS',
    const.ALIGNMENT_SOURCE_EXTEND: 'EXTEND',
}
"""Alignment track labels for "alignment_source" values."""

TRIM_DESC = {
    'none': 'None',
    'qry': 'Qry',
    'qryref': 'Qry-Ref',
}

VARCLASS_FMT = {
    'sv': 'SV',
    'indel': 'Indel',
    'svindel': 'SV/Indel',
    'snv': 'SNV',
}

VARTYPE_FMT = {
    'ins': 'INS',
    'del': 'DEL',
    'insdel': 'INS/DEL',
    'snv': 'SNV',
    'cpx': 'CPX',
    'inv': 'INV',
    'dup': 'DUP',
    'invdup': 'INV/DUP',
    'cpxstructpass': 'CPX structure, PASS',
    'cpxstructfail': 'CPX structure, filtered',
}


#
# Track output
#

def write_track_bed(
        chunks: Iterable[pl.LazyFrame],
        bed_path: Path | str,
) -> int:
    """Write track chunks to a BED file for conversion to BigBed.

    Each chunk is collected and appended in turn, so peak memory is bounded by the largest chunk
    instead of the whole track. The track builders emit one chunk per reference chromosome in the
    order "bedToBigBed" expects (chromosomes sorted lexicographically, records sorted by position
    within each chromosome), so appending chunks in order yields a correctly sorted BED.

    :param chunks: Track chunks in output order. Every chunk must have the same columns, already
        cast to strings by `set_default_as_types`.
    :param bed_path: Path of the BED file to write.

    :return: Number of records written.
    """
    n_record = 0

    with open(bed_path, 'wb') as out_file:
        for chunk in chunks:
            df_chunk = chunk.collect()

            if df_chunk.height == 0:
                continue

            # Fields are written as-is: "bedToBigBed -tab" does not parse quotes, so a quoted value (Polars quotes
            # empty strings by default) reaches the BigBed with the quote characters. Tabs and line breaks are
            # stripped from string fields (`set_default_as_types`).
            df_chunk.write_csv(out_file, separator='\t', include_header=False, quote_style='never')

            n_record += df_chunk.height

    return n_record


#
# Variant tracks
#

def call_hap_insdelsnv(
        callset_def: dict[str, str | Path],
        df_fai: pl.LazyFrame | pl.DataFrame,
        field_path: Optional[Path | str] = None,
        thick_lines: bool = False,
        center_ins: bool = True,
) -> tuple[Iterator[pl.LazyFrame], list[str]]:
    """Create a track of variant calls.

    The track is returned as one chunk per reference chromosome in output order (see
    `write_track_bed`) rather than as a single frame. Sorting is a blocking operation, so a
    whole-track frame must be fully materialized before it can be written, and every column is
    converted to a string for BED output, which costs far more than the source table (each string
    column carries an 8-byte offset per row). Chunking by chromosome bounds peak memory to the
    largest chromosome.

    :param callset_def: Callset definition.
    :param df_fai: Reference table with "chrom" and "len" columns.
    :param field_path: Path to field table describing track fields.
    :param thick_lines: If True, draw variants with thick lines. Otherwise, use thick for insertion site.
    :param center_ins: If True, center insertions on the variant position. Otherwise, use the start position.

    :return: Tuple of an iterator over per-chromosome variant LazyFrames and AS file lines.
    """
    asm_name, hap, varclass, vartype = _callset_desc(callset_def, 'svindel')
    df_fai = _chrom_len_table(df_fai)

    df_as = _read_df_as(VAR_TRACK_TABLE_FILENAME, field_path)
    color_table = _read_var_color_table()

    # Read callset
    callset_path = _callset_path(callset_def, 'callset_path')

    # Format table
    filter_list = []

    if varclass == 'sv':
        filter_list.append(pl.col('varlen') >= 50)
    elif varclass == 'indel':
        filter_list.append(pl.col('varlen') < 50)
    elif varclass not in {'svindel', 'snv'}:
        raise ValueError(f'Unknown variant class: {varclass}')

    df = (
        pl.scan_parquet(callset_path)
        .filter(*filter_list)
        .with_columns((pl.col('filter').list.len() == 0).alias('_is_pass'))
        .join(color_table, on=['vartype', '_is_pass'], how='left')
        .join(df_fai, on='chrom', how='left')
    )

    # Add standard fields
    df = df.with_columns(
        *_var_fields(df, asm_name, hap)
    )

    # Set POS and END (including thick lines)
    df = _set_lines(
        df,
        thick_lines,
        center_ins,
        vartype == 'snv',
    )

    df = df.drop(
        '_is_pass', '_chrom_len',
        strict=False,
    )

    return _var_track(df, df_as, asm_name, hap, varclass, vartype, _chrom_list(callset_path))


def call_hap_invdup(
        callset_def: dict[str, str | Path],
        field_path: Optional[Path | str] = None,
) -> tuple[Iterator[pl.LazyFrame], list[str]]:
    """Create a track of inversion and duplication calls.

    Every inversion and duplication is drawn, including those derived from other variants ("derived"), which are drawn
    in the lighter color of filtered variants. Duplications and inversions derived from complex variants are in this
    track, and the complex variants are in a separate track (`call_hap_cpx`).

    See `call_hap_insdelsnv` for why the track is chunked by chromosome.

    :param callset_def: Callset definition with keys "callset_path_inv" and "callset_path_dup".
    :param field_path: Path to field table describing track fields.

    :return: Tuple of an iterator over per-chromosome variant LazyFrames and AS file lines.
    """
    asm_name, hap, varclass, vartype = _callset_desc(callset_def, 'sv', 'invdup')

    df_as = _read_df_as(VAR_TRACK_TABLE_FILENAME, field_path)
    color_table = _read_var_color_table()

    callset_path = {key: _callset_path(callset_def, f'callset_path_{key}') for key in ('inv', 'dup')}

    # Inversions: thick inner coordinates, thin outer coordinates
    df_inv = (
        pl.scan_parquet(callset_path['inv'])
        .with_columns(
            pl.concat_str(
                pl.lit('REF='),
                pl.col('chrom'), pl.lit(':'), pl.col('pos'), pl.lit('-'), pl.col('end'),
                pl.lit(' - QRY='),
                expr.qry_region_expr()
            ).alias('inv_inner'),
            pl.concat_str(
                pl.lit('REF='),
                pl.col('outer_ref').struct.field('chrom'),
                pl.lit(':'),
                pl.col('outer_ref').struct.field('pos'),
                pl.lit('-'),
                pl.col('outer_ref').struct.field('end'),
                pl.lit(' - QRY='),
                pl.col('outer_qry').struct.field('chrom'),
                pl.lit(':'),
                pl.col('outer_qry').struct.field('pos'),
                pl.lit('-'),
                pl.col('outer_qry').struct.field('end')
            ).alias('inv_outer'),
            pl.col('pos').alias('pos_thick'),
            pl.col('end').alias('end_thick'),
            pl.col('outer_ref').struct.field('pos').fill_null(pl.col('pos')).alias('pos'),
            pl.col('outer_ref').struct.field('end').fill_null(pl.col('end')).alias('end'),
            pl.col('align_gap').cast(pl.String),
        )
    )

    df_dup = pl.scan_parquet(callset_path['dup'])

    df = (
        pl.concat([df_inv, df_dup], how='diagonal')
        .with_columns(
            (pl.col('filter').list.len() == 0).alias('_is_pass'),
            pl.col('pos_thick').fill_null(pl.col('pos')),
            pl.col('end_thick').fill_null(pl.col('end')),
        )
        .join(color_table, on=['vartype', '_is_pass'], how='left')
    )

    df = df.with_columns(*_var_fields(df, asm_name, hap))

    return _var_track(
        df, df_as, asm_name, hap, varclass, vartype,
        _chrom_list(*callset_path.values())
    )


def call_hap_cpx(
        callset_def: dict[str, str | Path],
        df_fai: pl.LazyFrame | pl.DataFrame,
        field_path: Optional[Path | str] = None,
) -> tuple[Iterator[pl.LazyFrame], list[str]]:
    """Create a track of complex variant calls and their segments.

    Each complex variant is drawn with a thick line over the reference region between its anchors and thin lines
    extending it to the variant length. Each segment between the anchors is drawn as its own record:

        * Aligned segments in the variant structure are drawn over the reference region they are aligned to
          ("CPX_DUP", or "CPX_INVDUP" if inverted relative to the complex variant).
        * Inserted sequence ("CPX_INS") is drawn like an insertion call: a 1 bp thick line at the breakpoint and thin
          lines on either side adding up to the inserted length. The breakpoint is the reference position where the
          previous segment in the structure ends on the query. Inserted sequence is an unaligned segment, or an aligned
          segment failing alignment filters if the complex variant's anchors pass (the variant structure excludes
          these segments, see :func:`pav3.lgsv.struct.qry_trace_str`).

    Segments are drawn in the color of the complex variant's filter. Duplications and inversions derived from complex
    variants are in the inversion and duplication track (`call_hap_invdup`).

    See `call_hap_insdelsnv` for why the track is chunked by chromosome.

    :param callset_def: Callset definition with keys "callset_path_cpx" and "callset_path_segment".
    :param df_fai: Reference table with "chrom" and "len" columns.
    :param field_path: Path to field table describing track fields.

    :return: Tuple of an iterator over per-chromosome variant LazyFrames and AS file lines.
    """
    asm_name, hap, varclass, vartype = _callset_desc(callset_def, 'sv', 'cpx')
    df_fai = _chrom_len_table(df_fai)

    df_as = _read_df_as(VAR_TRACK_TABLE_FILENAME, field_path)
    color_table = _read_var_color_table()

    callset_path = {key: _callset_path(callset_def, f'callset_path_{key}') for key in ('cpx', 'segment')}

    df_cpx_src = pl.scan_parquet(callset_path['cpx'])

    # Complex variants: thick reference region, thin lines extending to the variant length
    df_cpx = (
        df_cpx_src
        .join(df_fai, on='chrom', how='left')
        .with_columns(
            pl.col('pos').alias('pos_thick'),
            pl.col('end').alias('end_thick'),
            (
                (pl.col('pos') + pl.col('end')) // 2 + pl.col('varlen') // 2
            ).clip(
                pl.col('end'), pl.col('_chrom_len')
            ).alias('end')
        )
        .with_columns(
            (pl.col('end') - pl.col('varlen')).clip(0, pl.col('pos_thick')).alias('pos')
        )
        .drop('_chrom_len')
    )

    df = (
        pl.concat(
            [
                df_cpx,
                _cpx_segments(pl.scan_parquet(callset_path['segment']), df_cpx_src, df_fai),
            ],
            how='diagonal',
        )
        .with_columns(
            (pl.col('filter').list.len() == 0).alias('_is_pass'),
        )
        .join(color_table, on=['vartype', '_is_pass'], how='left')
    )

    df = df.with_columns(*_var_fields(df, asm_name, hap))

    return _var_track(
        df, df_as, asm_name, hap, varclass, vartype,
        _chrom_list(*callset_path.values())
    )


def call_hap_cpx_struct(
        callset_def: dict[str, str | Path],
        is_pass: bool,
        field_path: Optional[Path | str] = None,
) -> tuple[Iterator[pl.LazyFrame], list[str]]:
    """Create a track of the reference structure of complex variants.

    Each record is an interval of the complex variant's reference trace (the elements of "varsubtype") colored by its
    structure type and copy number:

        * DEL: Deleted (no copies), light red.
        * NML: Normal (one forward copy), light gray.
        * DUP: Duplicated (forward copies), blue.
        * INV: Inverted (reverse copies and at most one forward copy), green.
        * MIX: Mixed (reverse copies and more than one forward copy), purple.

    DUP, INV, and MIX are darker for more copies, from one copy to :const:`pav3.fig.const.CPX_STRUCT_MAX_LEVEL` or more
    copies. Adjacent intervals of a variant with the same type and color are joined into one record. Intervals at the
    darkest color are joined across copy numbers, and the record is labeled with the range (e.g. "MIX 4-6x").

    The track is meant to be displayed in dense mode. Complex variants with no reference context (empty "varsubtype")
    have no records.

    :param callset_def: Callset definition with keys "callset_path_cpx" and "callset_path_ref_trace".
    :param is_pass: If True, the track has complex variants passing filters. If False, it has filtered complex
        variants.
    :param field_path: Path to field table describing track fields.

    :return: Tuple of an iterator over per-chromosome LazyFrames and AS file lines.
    """
    asm_name, hap, varclass, vartype = _callset_desc(
        callset_def, 'sv', 'cpxstructpass' if is_pass else 'cpxstructfail'
    )

    df_as = _read_df_as(CPX_STRUCT_TRACK_TABLE_FILENAME, field_path)

    callset_path = {key: _callset_path(callset_def, f'callset_path_{key}') for key in ('cpx', 'ref_trace')}

    df = cpx_struct_table(
        pl.scan_parquet(callset_path['ref_trace']),
        pl.scan_parquet(callset_path['cpx']),
        is_pass=is_pass,
    ).with_columns(
        pl.lit(asm_name).alias('asm_name'),
        pl.lit(hap).alias('hap'),
    )

    return _var_track(df, df_as, asm_name, hap, varclass, vartype, _chrom_list(callset_path['ref_trace']))


def cpx_struct_table(
        df_ref_trace: pl.LazyFrame,
        df_cpx: pl.LazyFrame,
        is_pass: Optional[bool] = None,
) -> pl.LazyFrame:
    """Get complex variant structure track records from reference trace intervals.

    See `call_hap_cpx_struct`.

    :param df_ref_trace: Reference trace table (:const:`pav3.lgsv.struct.REF_TRACE_SCHEMA` with "var_index").
    :param df_cpx: Complex variant table ("var_index", "id", "filter", and "varsubtype").
    :param is_pass: Complex variants passing filters if True, filtered complex variants if False, or all if None.

    :return: Track records (before AS field selection).
    """
    max_level = fig_const.CPX_STRUCT_MAX_LEVEL

    df = (
        df_ref_trace
        .drop('id', 'filter', 'varsubtype', strict=False)
        .join(
            df_cpx.select('var_index', 'id', 'filter', 'varsubtype'),
            on='var_index', how='inner',
        )
    )

    if is_pass is not None:
        df = df.filter((pl.col('filter').list.len() == 0) == is_pass)

    struct_type = (
        pl.when(pl.col('type') == 'DEL').then(pl.lit('DEL'))
        .when(pl.col('type') == 'NML').then(pl.lit('NML'))
        .when(pl.col('type').str.starts_with('MIX')).then(pl.lit('MIX'))
        .when(pl.col('type').str.starts_with('INV')).then(pl.lit('INV'))
        .otherwise(pl.lit('DUP'))
    )

    is_cn_type = ~ pl.col('struct_type').is_in(['DEL', 'NML'])

    df = (
        df
        .with_columns(struct_type.alias('struct_type'))
        .with_columns(
            # Color level: copy number up to the maximum (0 for DEL and NML, which have one color)
            pl.when(is_cn_type)
            .then(pl.col('depth').clip(1, max_level))
            .otherwise(pl.lit(0))
            .cast(pl.Int32)
            .alias('_level')
        )
        .sort('var_index', 'pos', 'end', maintain_order=True)
        .with_columns(
            # Join adjacent intervals of a variant with the same type and color
            (
                (pl.col('var_index') != pl.col('var_index').shift(1))
                | (pl.col('chrom') != pl.col('chrom').shift(1))
                | (pl.col('struct_type') != pl.col('struct_type').shift(1))
                | (pl.col('_level') != pl.col('_level').shift(1))
                | (pl.col('pos') != pl.col('end').shift(1))
            ).fill_null(True).cum_sum().alias('_run')
        )
        .group_by('_run', maintain_order=True)
        .agg(
            pl.col('chrom').first(),
            pl.col('pos').first(),
            pl.col('end').last(),
            pl.col('var_index').first(),
            pl.col('id').first(),
            pl.col('filter').first(),
            pl.col('varsubtype').first(),
            pl.col('struct_type').first(),
            pl.col('_level').first(),
            pl.col('depth').min().alias('copy_min'),
            pl.col('depth').max().alias('copy_max'),
            pl.col('type').str.join(':').alias('trace_type'),
        )
        .drop('_run')
        .join(_read_cpx_struct_color_table(), on=['struct_type', '_level'], how='left')
        .with_columns(
            (
                pl.when(~ is_cn_type)
                .then(pl.format('{} ({})', 'id', 'struct_type'))
                .when(pl.col('copy_min') == pl.col('copy_max'))
                .then(pl.format('{} ({} {}x)', 'id', 'struct_type', 'copy_min'))
                .otherwise(pl.format('{} ({} {}-{}x)', 'id', 'struct_type', 'copy_min', 'copy_max'))
            ).alias('label'),
            pl.col('pos').alias('pos_thick'),
            pl.col('end').alias('end_thick'),
            pl.lit(1000).alias('track_score'),
            pl.lit('.').alias('strand'),
            pl.col('color').fill_null(fig_util.color_to_ucsc_string((0, 0, 0))),
            pl.col('filter').list.join(',').alias('filter'),
        )
        .drop('_level')
    )

    return df


#
# Alignment tracks
#

def align(
        align_defs: list[dict[str, str | Path]],
        field_path: Optional[Path | str] = None,
) -> tuple[pl.LazyFrame, list[str]]:
    """Create alignment track.

    Each haplotype has its own color (see `rotate_map`), lighter for records with filters.

    :param align_defs: Alignment definitions, one per haplotype in track color order. Each has keys "asm_name", "hap",
        "align_path", and "trim" (none, qry, or qryref).
    :param field_path: Path to field table describing track fields.

    :return: Tuple of alignment DataFrame and AS file lines.
    """
    track_desc_short, track_desc_long = get_track_desc_align(
        'PAV Align',
        {
            re.sub(r'[^a-zA-Z0-9_]', '', str(d.get('trim', None)).strip().lower())
            for d in align_defs if d.get('trim', None) is not None
        }
    )

    df_as = _read_df_as(ALIGN_TRACK_TABLE_FILENAME, field_path)

    df_list = [
        _align_def_frame(align_def, i, color)
        for i, (align_def, color) in enumerate(zip(align_defs, _hap_colors(len(align_defs))))
    ]

    return _align_track(df_list, df_as, track_desc_short, track_desc_long)


def align_ins_remap(
        align_defs: list[dict[str, str | Path]],
        field_path: Optional[Path | str] = None,
) -> tuple[pl.LazyFrame, list[str]]:
    """Create a track of remapped insertion records.

    Records map the inserted sequence of intra-alignment insertions to the reference
    (:func:`pav3.align.remap.map_insertions`). Each record is linked to the call it belongs to ("call_id"): the
    insertion, or the large variant call replacing it, which is the call variants on the record are inner variants of
    (:func:`pav3.call.integrate.remap_inner_link`). Colors are the same as the alignment track (`align`).

    :param align_defs: Alignment definitions, one per haplotype in track color order. Each has keys "asm_name", "hap",
        "align_path" (remapped insertion records), "callset_path_insdel", "callset_path_inv", "callset_path_cpx", and
        "remap_action_path" (results of large variant calls over remapped insertions).
    :param field_path: Path to field table describing track fields. If None, the alignment track fields and the
        remapped insertion fields are used.

    :return: Tuple of alignment DataFrame and AS file lines.
    """
    if field_path is None:
        df_as = pl.concat([
            _read_df_as(ALIGN_TRACK_TABLE_FILENAME),
            _read_df_as(ALIGN_INSREMAP_TRACK_TABLE_FILENAME),
        ])
    else:
        df_as = _read_df_as(ALIGN_TRACK_TABLE_FILENAME, field_path)

    df_list = []

    for i, (align_def, color) in enumerate(zip(align_defs, _hap_colors(len(align_defs)))):
        path = {
            key: _callset_path(align_def, f'callset_path_{key}')
            for key in ('insdel', 'inv', 'cpx')
        }

        df_link = call_integrate.remap_inner_link(
            df_remap=pl.scan_parquet(_callset_path(align_def, 'align_path')),
            df_insdel=pl.scan_parquet(path['insdel']),
            df_action=pl.scan_parquet(_callset_path(align_def, 'remap_action_path')),
            df_call=pl.concat([
                pl.scan_parquet(path[key]).select('var_index', 'id', 'filter')
                for key in ('inv', 'cpx')
            ]),
        ).select('align_index', pl.col('_inner_id').alias('call_id'))

        df_list.append(
            _align_def_frame({**align_def, 'trim': 'none'}, i, color)
            .join(df_link, on='align_index', how='left')
            .with_columns(
                pl.col('var_index').alias('ins_var_index'),
                pl.col('var_align_index').alias('ins_align_index'),
                pl.concat_str(
                    'qry_id', pl.lit(':'), pl.col('var_qry_pos') + 1, pl.lit('-'), pl.col('var_qry_end')
                ).alias('ins_qry_region'),
            )
        )

    return _align_track(df_list, df_as, 'PavAlignInsRemap', 'PAV Align (Remapped insertions)')


def align_filled(
        align_defs: list[dict[str, str | Path]],
        field_path: Optional[Path | str] = None,
) -> tuple[pl.LazyFrame, list[str]]:
    """Create a track of filled loci in merged alignment records.

    A filled locus is a region of a merged alignment record aligned by PAV across a gap between aligner records
    (:const:`pav3.align.merge.FILLED_LOCI_SCHEMA`). Loci are drawn in the color of the haplotype in the alignment
    track (`align`), dimmed by how much of the locus is left after trimming:

        * Complete in query-reference-trimmed alignments: Full color.
        * Complete in query-trimmed alignments, but not in query-reference-trimmed alignments: Slightly dimmed by
          blending with white (:const:`pav3.fig.const.ALIGN_FILL_DIM_QRY`).
        * Not complete in query-trimmed alignments: Dimmed to the color of filtered records
          (:const:`pav3.fig.const.ALIGN_FILL_DIM_NONE`).

    A locus is complete in a trimmed table if the record with the same alignment index contains it on the reference and
    the query. Loci with no reference bases (flanking records overlap on the reference) are drawn as 1 bp.

    :param align_defs: Definitions, one per haplotype in track color order. Each has keys "asm_name", "hap",
        "filled_path" (filled loci), and "align_path_none", "align_path_qry", and "align_path_qryref" (alignment
        tables by trim level).
    :param field_path: Path to field table describing track fields.

    :return: Tuple of filled loci DataFrame and AS file lines.
    """
    df_as = _read_df_as(ALIGN_FILL_TRACK_TABLE_FILENAME, field_path)

    df_list = []

    for i, (align_def, color) in enumerate(zip(align_defs, _hap_colors(len(align_defs)))):
        hap = _align_def_hap(align_def, i)

        color_status = {
            'QRYREF': fig_util.color_to_ucsc_string(color),
            'QRY': fig_util.color_to_ucsc_string(fig_util.tint_color(color, fig_const.ALIGN_FILL_DIM_QRY)),
            'NONE': fig_util.color_to_ucsc_string(fig_util.lighten_color(color, fig_const.ALIGN_FILL_DIM_NONE)),
        }

        df = (
            pl.scan_parquet(_callset_path(align_def, 'filled_path'))
            .with_row_index('_index')
            .join(
                pl.scan_parquet(_callset_path(align_def, 'align_path_none'))
                .select('align_index', 'is_rev', pl.col('filter').alias('_align_filter')),
                on='align_index', how='left',
            )
        )

        for trim in ('qry', 'qryref'):
            df = _filled_complete(df, _callset_path(align_def, f'align_path_{trim}'), f'_in_{trim}')

        df_list.append(
            df
            .with_columns(
                pl.lit(str(align_def.get('asm_name', ''))).alias('asm_name'),
                pl.lit(hap).alias('hap'),
                pl.lit(i).alias('_align_def_index'),
                (
                    pl.when('_in_qryref').then(pl.lit('QRYREF'))
                    .when('_in_qry').then(pl.lit('QRY'))
                    .otherwise(pl.lit('NONE'))
                ).alias('trim_status'),
            )
            .with_columns(
                pl.col('trim_status').replace_strict(color_status, return_dtype=pl.String).alias('color'),
            )
        )

    df = (
        pl.concat(df_list)
        .sort('chrom', 'pos', 'end', '_align_def_index', '_index')
        .with_columns(
            pl.concat_str(
                'qry_id',
                pl.lit(', hap='), 'hap',
                pl.lit(', idx='), 'align_index',
                pl.lit(', pass='), 'merge_pass',
            ).alias('id'),
            (pl.col('end') - pl.col('pos')).alias('len_ref'),
            (pl.col('qry_end') - pl.col('qry_pos')).alias('len_qry'),
            pl.max_horizontal('end', pl.col('pos') + 1).alias('end'),
            pl.col('flank_align_index').struct.field('up').cast(pl.String).alias('flank_up'),
            pl.col('flank_align_index').struct.field('dn').cast(pl.String).alias('flank_dn'),
            pl.col('_align_filter').list.join(',').alias('filter'),
            pl.lit(1000).alias('track_score'),
            (
                pl.when(pl.col('is_rev').is_null()).then(pl.lit('.'))
                .when('is_rev').then(pl.lit('-'))
                .otherwise(pl.lit('+'))
            ).alias('strand'),
            expr.qry_region_expr().alias('qry_region'),
        )
        .with_columns(
            pl.col('pos').alias('pos_thick'),
            pl.col('end').alias('end_thick'),
        )
        .collect()
    )

    return _finish_table_track(df, df_as, 'PavAlignFill', 'PAV Align (Filled loci)')


def get_track_desc_align(
        track_desc: str = 'PAV Align',
        trim: Iterable[str] | str = (),
) -> tuple[str, str]:
    """Get track description with trim levels.

    :param track_desc: Track description.
    :param trim: Trim levels.

    :return: Tuple of short and long track descriptions.
    """

    trim_list = list(dict.fromkeys(
        [
            t2 for t2 in {
                str(t).strip() for t in
                ((trim,) if isinstance(trim, str) else trim)
                if t is not None
            } if t2
        ]
    ).keys())

    trim_list = [  # Each element is a tuple of the identifier and a description
        (t, TRIM_DESC.get(t.lower(), 'Unknown'))
        for t in trim_list
    ]

    track_desc_list = [
        t for t in re.split(r'[^A-Za-z_]+', track_desc) if t
    ]

    # Get track description
    if len(trim_list) == 1:
        trim, trim_desc = trim_list[0]
        trim_desc_short = trim.capitalize()

    elif len(trim_list) > 1:
        trim_desc_short = 'Multi'
        trim_desc = '/'.join(t[1] for t in trim_list)

    else:
        trim_desc_short = 'Unknown'
        trim_desc = 'Unknown'

    track_desc_short = f'{"".join([t.capitalize() for t in track_desc_list])}{trim_desc_short}'
    track_desc_long = f'{" ".join(track_desc_list)} (Trim {trim_desc})'

    return track_desc_short, track_desc_long


#
# Track utilities
#

def rotate_map() -> Iterator[float]:
    """Generate intervals in the range 0.0-1.0.

    This function aims to accomplish two goals:
    1) Iterate through a colormap in a way such that haplotype "n" always has the same color
        independent of the number of haplotypes in the callset.
    2) Separate colors as much as possible.

    The naive solution is to iterate through the colormap linearly in steps of 1/n, but this does
    not accomplish the second goal possibly coloring haplotypes in unexpected ways. For example,
    if a sample has a third "unphased" haplotype, then all colors for that sample would be
    different from samples with two haplotypes making it more difficult to visualize.

    :return: Infinite iterator of intervals in the range 0.0-1.0.
    """
    next_offset_iter = itertools.cycle([4, 8, 16, 32, 64])

    width = next(next_offset_iter)
    step = 1 / width

    i = 0.0

    while True:
        if i >= 1.0:
            width = next(next_offset_iter)
            step = 1 / width
            i = step / 2

        yield i
        i += step


def set_default_as_types(
        df: pl.LazyFrame | pl.DataFrame,
        df_as: pl.DataFrame | pl.LazyFrame,
        strict: bool = True,
) -> pl.LazyFrame:
    """Set default values for BED table columns based on AutoSQL types.

    Each column is coerced to the type specified in the AutoSQL table and missing values are
    filled with an appropriate default value for the type ("." for string/char, 0 for integer,
    and 0.0 for float types).

    Columns typed as numbers in the AutoSQL table must hold numeric values, which is checked before
    the cast to string. A column name passed as a string literal to a Polars expression promotes the
    whole column to strings and reaches "bedToBigBed" as a field it cannot parse. UCSC itemRgb fields
    (`ITEM_RGB_FIELDS`) are exempt: they are declared "uint" but hold "R,G,B" strings.

    Control characters are stripped from string-typed columns. A tab or newline reaching a BED
    field breaks "bedToBigBed -tab", which splits records on raw tabs and newlines and knows
    nothing about the CSV quoting Polars applies when writing such a value. An embedded newline
    splits one record across two lines and surfaces as "Expecting N words line L ... got M",
    where M is the 1-based index of the offending field.

    :param df: Table of the BED track table to be converted to BigBed format.
    :param df_as: Table of the data types including columns "field" (column name in `df` and
        "type" (AutoSQL type as a string).
    :param strict: Whether to raise an error if a column is missing in the AutoSQL table. If False,
        unknown columns are skipped.
    """
    if isinstance(df, pl.DataFrame):
        df = df.lazy()

    if isinstance(df_as, pl.LazyFrame):
        df_as = df_as.collect()

    schema = df.collect_schema()

    bracket_pattern = re.compile(r'\[[1-9]\d*]$')

    for col_name, col_type in schema.items():
        try:
            as_select = df_as.filter(pl.col('field') == col_name).select('type')
        except pl.exceptions.ColumnNotFoundError:
            raise ValueError('AS table is missing "field" or "type" columns')

        if as_select.is_empty():
            if strict:
                raise ValueError(f'Missing column "{col_name}" (dtype {col_type}) in AS table')
            continue

        try:
            as_type = as_select.item()
        except ValueError:
            raise ValueError(f'Multiple values for column "{col_name}" in AS table')

        as_base_type = bracket_pattern.sub('', as_type)

        default_value = {
            'string': '.',
            'lstring': '.',
            'char': '.',
            'int': '0',
            'uint': '0',
            'short': '0',
            'ushort': '0',
            'byte': '0',
            'ubyte': '0',
            'float': '0',
        }.get(
            as_base_type,
            None
        )

        if default_value is None:
            raise ValueError(f'Unsupported column type in AS table: {as_type} (column "{col_name}")')

        if (
            as_base_type in NUMERIC_AS_TYPES
            and col_name not in ITEM_RGB_FIELDS
            and not col_type.is_numeric()
        ):
            raise ValueError(
                f'Column "{col_name}" is typed "{as_type}" in the AS table but holds {col_type} values. A '
                f'non-numeric value reaching a numeric BED field surfaces as "Trailing characters parsing '
                f'integer in field N" from "bedToBigBed"'
            )

        col_expr = pl.col(col_name).cast(pl.String)

        if as_base_type in {'string', 'lstring', 'char'}:
            col_expr = col_expr.str.replace_all(CONTROL_CHAR_PATTERN, ' ')

        df = df.with_columns(
            col_expr.fill_null(default_value)
        )

    return df


def _as_lines(
        df_as: pl.DataFrame,
        track_desc_short: str,
        track_desc_long: str,
) -> list[str]:
    """Get AutoSQL file lines for a track.

    :param df_as: Field table filtered to the fields in the track.
    :param track_desc_short: Table name.
    :param track_desc_long: Table description.

    :return: AS file lines.
    """
    return [
        f'table {track_desc_short}',
        f'"{track_desc_long}"',
        '('
    ] + [
        '{type} {name}; "{desc}"'.format(**row)
        for row in df_as.iter_rows(named=True)
    ] + [
        ')'
    ]


def _check_as_fields(
        col_set: Iterable[str],
        df_as: pl.DataFrame,
        track_type: str,
) -> pl.DataFrame:
    """Check that a track has every required field and get the field table of the fields it has.

    :param col_set: Track columns.
    :param df_as: Field table.
    :param track_type: Track type for error messages.

    :return: Field table filtered to the fields in `col_set`.

    :raises ValueError: If a required field is missing.
    """
    col_set = set(col_set)

    if missing_cols := set(df_as.filter('required').select('field').to_series()) - col_set:
        n = len(missing_cols)
        missing_str = ', '.join(sorted(missing_cols)[:3]) + ('...' if n > 3 else '')

        raise ValueError(f'Missing {n} required column(s) in {track_type} track: {missing_str}')

    return df_as.filter(pl.col('field').is_in(col_set))


def _var_track(
        df: pl.LazyFrame,
        df_as: pl.DataFrame,
        asm_name: str,
        hap: str,
        varclass: str,
        vartype: str,
        chrom_list: list[str],
) -> tuple[Iterator[pl.LazyFrame], list[str]]:
    """Check fields of a variant track and get its chunks and AS file lines.

    :param df: Track table.
    :param df_as: Field table.
    :param asm_name: Assembly name.
    :param hap: Haplotype.
    :param varclass: Variant class (key of `VARCLASS_FMT`).
    :param vartype: Variant type (key of `VARTYPE_FMT`).
    :param chrom_list: Chromosomes in output order.

    :return: Tuple of an iterator over per-chromosome LazyFrames and AS file lines.
    """
    df_as = _check_as_fields(df.collect_schema().names(), df_as, 'variant')

    track_desc_short = f'PAVCallHap{asm_name}{hap}{varclass.capitalize()}{vartype.capitalize()}'
    track_desc_long = f'PAV Call Hap ({asm_name}-{hap}: {VARCLASS_FMT[varclass]} {VARTYPE_FMT[vartype]})'

    return _chrom_chunks(df, df_as, chrom_list), _as_lines(df_as, track_desc_short, track_desc_long)


def _finish_table_track(
        df: pl.DataFrame,
        df_as: pl.DataFrame,
        track_desc_short: str,
        track_desc_long: str,
) -> tuple[pl.LazyFrame, list[str]]:
    """Check fields of a collected track, select and format them, and get AS file lines.

    :param df: Track table sorted for output.
    :param df_as: Field table.
    :param track_desc_short: Table name.
    :param track_desc_long: Table description.

    :return: Tuple of the track LazyFrame and AS file lines.
    """
    df_as = _check_as_fields(df.columns, df_as, 'alignment')

    df = df.select(df_as.select('field').to_series().to_list())
    df = set_default_as_types(df, df_as, strict=True)

    return df, _as_lines(df_as, track_desc_short, track_desc_long)


def _hap_colors(n: int) -> list[tuple[float, float, float]]:
    """Get haplotype colors for alignment tracks.

    :param n: Number of haplotypes.

    :return: A color for each haplotype in track order (see `rotate_map`).
    """
    mpl = util.require_optional_module('matplotlib')

    colormap = mpl.colormaps[fig_const.ALIGN_COLORMAP]

    return [colormap(val)[:3] for val in itertools.islice(rotate_map(), n)]


def _align_def_hap(
        align_def: dict[str, str | Path],
        i: int,
) -> str:
    """Get the haplotype of an alignment track definition.

    :param align_def: Alignment track definition.
    :param i: Definition index for error messages.

    :return: Haplotype name.

    :raises ValueError: If the haplotype is missing.
    """
    hap = align_def.get('hap', None)

    if hap is None or not (hap := str(hap).strip()):
        raise ValueError(f'Haplotype not found for alignment definition index {i}')

    return hap


def _align_def_frame(
        align_def: dict[str, str | Path],
        i: int,
        color: tuple[float, float, float],
) -> pl.LazyFrame:
    """Read the alignment records of one haplotype for an alignment track.

    :param align_def: Alignment definition with keys "asm_name", "hap", "align_path", and "trim".
    :param i: Definition index (sort order of haplotypes for records at the same position).
    :param color: Haplotype color.

    :return: Alignment records with track columns "asm_name", "hap", "trim", "color", and "qry_region" added.
    """
    hap = _align_def_hap(align_def, i)
    align_path = _callset_path(align_def, 'align_path')

    color_pass = pl.lit(fig_util.color_to_ucsc_string(color)).cast(pl.String)
    color_fail = pl.lit(
        fig_util.color_to_ucsc_string(fig_util.lighten_color(color, fig_const.FILTER_LIGHTEN))
    ).cast(pl.String)

    return (
        pl.scan_parquet(align_path)
        .with_row_index('_index')
        .drop('asm_name', 'hap', 'trim', 'align_ops', strict=False)
        .with_columns(
            pl.lit(str(align_def.get('asm_name', ''))).alias('asm_name'),
            pl.lit(hap).alias('hap'),
            pl.lit(TRIM_DESC.get(align_def.get('trim', None), 'Unknown')).alias('trim'),
            (
                pl.when(pl.col('filter').list.len() == 0)
                .then(color_pass)
                .otherwise(color_fail)
            ).alias('color'),
            pl.lit(i).alias('_align_def_index'),
            expr.qry_region_expr().alias('qry_region'),
        )
    )


def _align_track(
        df_list: list[pl.LazyFrame],
        df_as: pl.DataFrame,
        track_desc_short: str,
        track_desc_long: str,
) -> tuple[pl.LazyFrame, list[str]]:
    """Merge haplotype alignment records into a track.

    :param df_list: Alignment records for each haplotype (see `_align_def_frame`).
    :param df_as: Field table.
    :param track_desc_short: Table name.
    :param track_desc_long: Table description.

    :return: Tuple of the track LazyFrame and AS file lines.
    """
    df = pl.concat(df_list, how='diagonal')

    if 'alignment_source' in df.collect_schema().names():
        df = df.with_columns(
            pl.col('alignment_source').replace_strict(
                ALIGNMENT_SOURCE_LABEL, default='UNKNOWN', return_dtype=pl.String
            )
        )
        id_src = (
            pl.when(pl.col('alignment_source') != ALIGNMENT_SOURCE_LABEL[const.ALIGNMENT_SOURCE_ALIGNER])
            .then(pl.concat_str(pl.lit(', src='), 'alignment_source'))
            .otherwise(pl.lit(''))
        )
    else:
        id_src = pl.lit('')

    df = (
        df
        .sort('chrom', 'pos', 'end', '_align_def_index', '_index')
        .with_columns(
            pl.col('pos').alias('pos_thick'),
            pl.col('end').alias('end_thick'),
            pl.col('filter').list.join(',').cast(pl.String).alias('filter'),
            pl.concat_str(
                'qry_id',
                pl.lit(', hap='),
                'hap',
                pl.lit(', idx='),
                'align_index',
                pl.lit(', qry_ord='),
                'qry_order',
                id_src,
            ).alias('id'),
            (pl.col('match_prop') * 1000).clip(0.0, 1000.0).cast(pl.Int32).alias('track_score'),
            pl.col('rg').fill_null('.').cast(pl.String).alias('rg'),
            (pl.when('is_rev').then(pl.lit('-')).otherwise(pl.lit('+'))).cast(pl.String).alias('strand'),
        )
        .drop('_align_def_index', '_index', 'qry_id', 'qry_pos', 'qry_end', 'is_rev')
        .collect()
    )

    return _finish_table_track(df, df_as, track_desc_short, track_desc_long)


def _filled_complete(
        df: pl.LazyFrame,
        align_path: Path,
        col_name: str,
) -> pl.LazyFrame:
    """Add a column marking filled loci complete in an alignment table.

    :param df: Filled loci.
    :param align_path: Alignment table.
    :param col_name: Name of the column to add.

    :return: `df` with a boolean column `col_name`, True if the record with the locus' alignment index contains the
        locus on the reference and the query.
    """
    return (
        df
        .join(
            pl.scan_parquet(align_path).select(
                'align_index',
                pl.col('pos').alias('_rec_pos'),
                pl.col('end').alias('_rec_end'),
                pl.col('qry_pos').alias('_rec_qry_pos'),
                pl.col('qry_end').alias('_rec_qry_end'),
            ),
            on='align_index', how='left',
        )
        .with_columns(
            (
                (pl.col('_rec_pos') <= pl.col('pos'))
                & (pl.col('end') <= pl.col('_rec_end'))
                & (pl.col('_rec_qry_pos') <= pl.col('qry_pos'))
                & (pl.col('qry_end') <= pl.col('_rec_qry_end'))
            ).fill_null(False).alias(col_name)
        )
        .drop('_rec_pos', '_rec_end', '_rec_qry_pos', '_rec_qry_end')
    )


def _cpx_segments(
        df_segment: pl.LazyFrame,
        df_cpx: pl.LazyFrame,
        df_fai: pl.LazyFrame,
) -> pl.LazyFrame:
    """Get track records for the segments of complex variants.

    See `call_hap_cpx`.

    :param df_segment: Segment table (:const:`pav3.lgsv.interval.SEGMENT_TABLE_SCHEMA` with "var_index").
    :param df_cpx: Complex variant table.
    :param df_fai: Chromosome lengths ("chrom" and "_chrom_len").

    :return: Segment records with "pos_thick" and "end_thick".
    """
    is_ins = pl.col('vartype') == 'CPX_INS'

    seg_strand = pl.when(pl.col('is_rev')).then(pl.lit('-')).otherwise(pl.lit('+'))

    return (
        df_segment
        .drop('id', 'score', strict=False)
        .rename({'filter': '_seg_filter'})
        .join(  # Complex variant segments only
            df_cpx.select(
                'var_index',
                pl.col('id').alias('_cpx_id'),
                pl.col('qry_rev').alias('_cpx_is_rev'),
                'filter', 'call_source', 'var_score',
            ),
            on='var_index', how='inner',
        )
        .sort('var_index', 'seg_index')
        .with_columns(
            pl.col('filter_pass').fill_null(False),
            pl.col('is_aligned').fill_null(False),
        )
        .with_columns(
            # Segments in the variant structure: anchors and aligned segments, excluding aligned segments failing
            # filters if the anchors pass (pav3.lgsv.struct)
            (~ pl.col('is_anchor') | pl.col('filter_pass')).all().over('var_index').alias('_anchor_pass'),
        )
        .with_columns(
            (
                pl.col('is_anchor')
                | (pl.col('is_aligned') & (pl.col('filter_pass') | ~ pl.col('_anchor_pass')))
            ).alias('_is_struct'),
        )
        .with_columns(
            # Breakpoint: reference position where the last segment in the structure ends on the query
            pl.when('_is_struct').then(
                pl.when('is_rev').then('pos').otherwise('end')
            ).alias('_bp'),
            pl.when('_is_struct').then('chrom').alias('_bp_chrom'),
        )
        .with_columns(
            pl.col('_bp').fill_null(strategy='forward').over('var_index'),
            pl.col('_bp_chrom').fill_null(strategy='forward').over('var_index'),
        )
        .filter(~ pl.col('is_anchor'))
        .with_columns(
            pl.col('seg_index').rank('ordinal').over('var_index').alias('_seg_num'),
            pl.len().over('var_index').alias('_seg_count'),
            (
                pl.when(~ pl.col('_is_struct')).then(pl.lit('CPX_INS'))
                .when(pl.col('is_rev') ^ pl.col('_cpx_is_rev')).then(pl.lit('CPX_INVDUP'))
                .otherwise(pl.lit('CPX_DUP'))
            ).alias('vartype'),
            pl.when('is_aligned').then(
                pl.concat_str(
                    'chrom', pl.lit(':'), pl.col('pos') + 1, pl.lit('-'), 'end', pl.lit('('), seg_strand, pl.lit(')')
                )
            ).alias('_seg_ref'),
        )
        .with_columns(
            pl.concat_str(pl.col('_cpx_id'), pl.lit(':'), '_seg_num').alias('id'),
            pl.concat_str(
                pl.lit('Segment '), '_seg_num', pl.lit('/'), '_seg_count',
                pl.lit(', len_ref='), pl.col('len_ref').cast(pl.String).fill_null('.'),
                pl.lit(', len_qry='), pl.col('len_qry').cast(pl.String).fill_null('.'),
                (
                    pl.when(pl.col('is_aligned') & ~ pl.col('_is_struct'))
                    .then(pl.concat_str(pl.lit(', not in structure, aligned='), '_seg_ref'))
                    .otherwise(pl.lit(''))
                ),
                (
                    pl.when(pl.col('_seg_filter').list.len() > 0)
                    .then(pl.concat_str(pl.lit(', align_filter='), pl.col('_seg_filter').list.join(',')))
                    .otherwise(pl.lit(''))
                ),
            ).alias('cpx_info'),
            (
                pl.when(pl.col('align_index').is_not_null())
                .then(pl.concat_list('align_index'))
                .otherwise(pl.lit([], dtype=schema.VARIANT['align_source']))
            ).cast(schema.VARIANT['align_source']).alias('align_source'),
            pl.when(is_ins).then('_bp_chrom').otherwise('chrom').alias('chrom'),
        )
        .join(df_fai, on='chrom', how='left')
        .with_columns(
            pl.when(is_ins)
            .then(pl.col('_bp').clip(0, pl.col('_chrom_len') - 1))
            .otherwise('pos')
            .alias('pos'),
            pl.when(is_ins)
            .then(pl.max_horizontal('len_qry', pl.lit(1)))
            .otherwise(pl.col('end') - pl.col('pos'))
            .alias('varlen'),
        )
        .with_columns(
            pl.when(is_ins).then(pl.col('pos') + 1).otherwise('end').alias('end'),
        )
        .with_columns(
            pl.col('pos').alias('pos_thick'),
            pl.col('end').alias('end_thick'),
        )
        .pipe(_ins_span, is_ins, True)
        .select(
            'chrom', 'pos', 'end', 'pos_thick', 'end_thick', 'id', 'vartype', 'varlen',
            'qry_id', 'qry_pos', 'qry_end',
            'filter', 'call_source', 'var_score', 'align_source', 'cpx_info', 'var_index',
        )
    )


def _callset_desc(
        callset_def: dict[str, str | Path],
        default_varclass: str,
        default_vartype: str = 'unknown',
) -> tuple[str, str, str, str]:
    """Get the assembly, haplotype, variant class, and variant type of a callset definition.

    :param callset_def: Callset definition.
    :param default_varclass: Variant class if not in the definition.
    :param default_vartype: Variant type if not in the definition.

    :return: Tuple of assembly name, haplotype, variant class, and variant type.
    """
    asm_name = asm_name if (asm_name := str(callset_def.get('asm_name', '')).strip()) else 'Unknown'
    hap = hap if (hap := str(callset_def.get('hap', '')).strip()) else 'Unknown'
    vartype = (vartype if (vartype := str(callset_def.get('vartype', '')).strip()) else default_vartype).lower()
    varclass = (varclass if (varclass := str(callset_def.get('varclass', '')).strip()) else default_varclass).lower()

    return asm_name, hap, varclass, vartype


def _callset_path(
        callset_def: dict[str, str | Path],
        key: str,
) -> Path:
    """Get an input file path from a callset or alignment definition.

    :param callset_def: Definition.
    :param key: Path key.

    :return: Path.

    :raises FileNotFoundError: If the path is missing or not a file.
    """
    path = Path(p) if (p := callset_def.get(key, None)) is not None else None

    if path is None or not path.is_file():
        raise FileNotFoundError(f'Input file not found for {key}: {path}')

    return path


def _chrom_len_table(
        df_fai: pl.LazyFrame | pl.DataFrame,
) -> pl.LazyFrame:
    """Get chromosome lengths for joining to track tables.

    :param df_fai: Reference table with "chrom" and "len" columns.

    :return: Table with columns "chrom" and "_chrom_len".
    """
    return df_fai.lazy().select('chrom', pl.col('len').alias('_chrom_len'))


def _chrom_list(
        *callset_paths: Path | str,
) -> list[str]:
    """Get the sorted list of reference chromosomes present in one or more callsets.

    The list is taken from the callsets rather than from the reference index so that no records are
    silently dropped when a track is chunked by chromosome. Chromosomes are sorted lexicographically
    to match the order "bedToBigBed" expects.

    :param callset_paths: Paths of callset Parquet files. Each must have a "chrom" column.

    :return: Sorted list of chromosome names.
    """
    chrom_set: set[str] = set()

    for callset_path in callset_paths:
        chrom_set |= set(
            pl.scan_parquet(callset_path)
            .select(pl.col('chrom').unique().drop_nulls())
            .collect()
            .to_series()
            .to_list()
        )

    return sorted(chrom_set)


def _chrom_chunks(
        df: pl.LazyFrame,
        df_as: pl.DataFrame,
        chrom_list: Iterable[str],
) -> Iterator[pl.LazyFrame]:
    """Split a track into one sorted chunk per chromosome.

    Records are sorted by position within each chromosome and chunks are emitted in chromosome
    order, which together give the record order "bedToBigBed" expects. The sort is stable, so
    records tied on position keep their order in the source callset.

    :param df: Track table before the AS field selection.
    :param df_as: AS field table filtered to the fields present in `df`.
    :param chrom_list: Chromosomes in output order.

    :return: Iterator over per-chromosome track chunks.
    """
    field_list = df_as.select('field').to_series().to_list()

    for chrom in chrom_list:
        yield set_default_as_types(
            (
                df
                .filter(pl.col('chrom') == chrom)
                .sort('pos', 'end', maintain_order=True)
                .select(field_list)
            ),
            df_as,
            strict=True,
        )


def _read_df_as(
        track_table_filename: str,
        field_path: Optional[Path | str] = None,
) -> pl.DataFrame:
    """Get the table of fields for variant tracks.

    :param track_table_filename: Name of the default track table file in the resource.
    :param field_path: Path to the field table file. If None, the default track table file is used.

    :return: DataFrame of the field table.
    """
    # Read field table
    if field_path is None:
        if not importlib.resources.is_resource(TRACK_RESOURCE, track_table_filename):
            raise FileNotFoundError(f'Track field table not found in resource: {TRACK_RESOURCE}.{track_table_filename}')

        field_path = importlib.resources.files(TRACK_RESOURCE).joinpath(track_table_filename)
    else:
        field_path = Path(field_path)

    if not field_path.is_file():
        raise FileNotFoundError(f'Field table not found: {field_path}')

    return pl.read_csv(field_path, separator='\t')


def _read_var_color_table():
    return pl.DataFrame(
        [
            {
                'vartype': vartype,
                '_is_pass': is_pass,
                'color': (
                    fig_util.color_to_ucsc_string(
                        color if is_pass else fig_util.lighten_color(color, fig_const.FILTER_LIGHTEN)
                    )
                )
            }
            for vartype, color in fig_const.COLOR_VARTYPE.items()
            for is_pass in (True, False)
        ],
        orient='row',
        schema={
            'vartype': pl.String,
            '_is_pass': pl.Boolean,
            'color': pl.String,
        },
    ).lazy()


def _read_cpx_struct_color_table() -> pl.LazyFrame:
    """Get complex variant structure colors by structure type and color level.

    :return: Table with columns "struct_type", "_level" (copy number up to the maximum level, 0 for DEL and NML), and
        "color".
    """
    row_list = []

    for struct_type, color in fig_const.CPX_STRUCT_COLOR.items():
        if struct_type in {'DEL', 'NML'}:
            row_list.append((struct_type, 0, fig_util.color_to_ucsc_string(color)))
            continue

        for level, amount in fig_const.CPX_STRUCT_INTENSITY.items():
            row_list.append((struct_type, level, fig_util.color_to_ucsc_string(fig_util.tint_color(color, amount))))

    return pl.DataFrame(
        row_list,
        orient='row',
        schema={
            'struct_type': pl.String,
            '_level': pl.Int32,
            'color': pl.String,
        },
    ).lazy()


def _var_fields(
        df: pl.LazyFrame,
        asm_name: str,
        hap: str,
) -> list[pl.Expr]:
    col_set = set()

    if df is not None:
        col_set |= set(df.collect_schema().names())

    field_list = [
        pl.col('color').fill_null(fig_util.color_to_ucsc_string((0, 0, 0))),
        pl.col('filter').list.join(',').cast(pl.String).alias('filter'),
        pl.lit(asm_name).alias('asm_name'),
        pl.lit(hap).alias('hap'),
        expr.qry_region_expr().alias('qry_region'),
        pl.col('align_source').cast(pl.List(pl.String)).list.join(',').cast(pl.String).alias('align_source'),
        pl.lit(1000).alias('track_score'),
    ]

    # Variants have no strand: an INV or a reverse-oriented CPX segment is a property of the call, not an
    # orientation of the reference feature, so every variant track record is unstranded.
    field_list.append(
        pl.lit('.').alias('strand')
    )

    if 'call_source' in col_set:
        field_list.append(
            pl.col('call_source').fill_null('.')
        )

    if 'varsubtype' in col_set:
        # Empty for complex variants with no reference context
        field_list.append(
            pl.when(pl.col('varsubtype').is_null() | (pl.col('varsubtype') == ''))
            .then(pl.lit('.'))
            .otherwise(pl.col('varsubtype'))
            .alias('varsubtype')
        )

    if 'var_index' in col_set:
        field_list.append(
            call_util.var_index_source_expr()
        )

    if 'hom_ref' in col_set:
        field_list.append(
            pl.when(pl.col('hom_ref').is_not_null())
            .then(pl.concat_str(
                pl.col('hom_ref').struct.field('up'),
                pl.lit(','),
                pl.col('hom_ref').struct.field('dn'),
            ))
            .otherwise(pl.lit('.'))
            .alias('hom_ref')
        )

    if 'hom_qry' in col_set:
        field_list.append(
            pl.when(pl.col('hom_qry').is_not_null())
            .then(pl.concat_str(
                pl.col('hom_qry').struct.field('up'),
                pl.lit(','),
                pl.col('hom_qry').struct.field('dn'),
            ))
            .otherwise(pl.lit('.'))
            .alias('hom_qry')
        )

    if 'discord' in col_set:
        field_list.append(pl.col('discord').fill_null([]).list.join(','))

    if 'inner' in col_set:
        field_list.append(pl.col('inner').fill_null([]).list.join(','))

    if 'dup' in col_set:
        field_list.append(
            pl.col('dup').fill_null([]).list.eval(
                pl.concat_str(
                    pl.element().struct.field('chrom'),
                    pl.lit(':'),
                    pl.element().struct.field('pos'),
                    pl.lit('-'),
                    pl.element().struct.field('end'),
                    pl.lit('('),
                    (
                        pl.when(pl.element().struct.field('is_rev'))
                        .then(pl.lit('-'))
                        .otherwise(pl.lit('+'))
                    ),
                    (
                        pl.when(pl.element().struct.field('is_tandem').fill_null(False))
                        .then(pl.lit(',TD'))
                        .otherwise(pl.lit(''))
                    ),
                    pl.lit(')'),
                )
            ).list.join(',')
        )

    if 'seg' in col_set:
        field_list.append(
            pl.col('seg').fill_null([]).list.eval(
                pl.concat_str(
                    pl.element().struct.field('chrom'),
                    pl.lit(':'),
                    pl.element().struct.field('pos'),
                    pl.lit('-'),
                    pl.element().struct.field('end'),
                    pl.lit('('),
                    (
                        pl.when(pl.element().struct.field('is_rev'))
                        .then(pl.lit('-'))
                        .otherwise(pl.lit('+'))
                    ),
                    pl.lit(')>'),
                    pl.element().struct.field('qry_id'),
                    pl.lit(':'),
                    pl.element().struct.field('qry_pos'),
                    pl.lit('-'),
                    pl.element().struct.field('qry_end'),
                )
            ).list.join(',')
        )

    if 'seq_ref_pos' in col_set and 'seq_ref_end' in col_set:
        field_list.append(
            pl.concat_str(
                'chrom', pl.lit(':'), pl.col('seq_ref_pos') + 1, pl.lit('-'), 'seq_ref_end'
            ).alias('seq_ref_region')
        )

    # Merge fields (merged callsets only, see pav3.schema.VARIANT)
    if 'mg_src' in col_set:
        field_list.append(
            pl.col('mg_src').fill_null([]).list.eval(
                pl.concat_str(
                    pl.element().struct.field('sample'),
                    pl.lit(':'),
                    pl.element().struct.field('hap'),
                    pl.lit(':'),
                    pl.element().struct.field('var_id'),
                )
            ).list.join(',')
        )

    if 'mg_stat' in col_set:
        stat_expr_list: list[pl.Expr] = []

        for stat_field in MG_STAT_FIELDS:
            if stat_expr_list:
                stat_expr_list.append(pl.lit(':'))

            stat_expr_list.append(pl.element().struct.field(stat_field))

        field_list.append(
            pl.col('mg_stat').fill_null([]).list.eval(
                # Statistics a merge does not compute are null (e.g. "match_prop" for variant types merged without
                # sequence matching). "ignore_nulls" leaves an empty slot between separators instead of nulling the
                # whole entry, which would drop it from the joined list and misalign the remaining fields.
                pl.concat_str(*stat_expr_list, ignore_nulls=True)
            ).list.join(',')
        )

    return field_list


def _set_lines(
        df: pl.LazyFrame,
        thick_lines: bool = False,
        center_ins: bool = True,
        is_snv: bool = False,
) -> pl.LazyFrame:
    """
    Set POS, END, POS_THICK, END_THICK based on variant type and thick-line settings.

    :param df: Input DataFrame
    :param thick_lines: Whether to use thick lines
    :param center_ins: Whether to center INS variants (only if thick_lines is False)

    :return: Table with positions set for a track.
    """

    if is_snv:
        return df.with_columns(
            pl.col('pos').alias('pos_thick'),
            pl.col('end').alias('end_thick'),
        )

    is_ins = pl.col('vartype') == 'INS'

    if thick_lines:
        return (
            df
            .with_columns(
                (
                    pl.when(is_ins)
                    .then(pl.col('pos') + pl.col('varlen'))
                    .otherwise(pl.col('end'))
                )
                .clip(0, pl.col('_chrom_len'))
                .alias('end'),
            )
            .with_columns(
                pl.min_horizontal('pos', 'end').alias('pos_thick'),
                pl.max_horizontal('pos', 'end').alias('end_thick'),
            )
        )

    # Thin lines: Thick line at the insertion site, no thick part for other variants
    return _ins_span(
        df.with_columns(
            pl.col('pos').alias('pos_thick'),
            pl.when(is_ins).then('end').otherwise('pos').alias('end_thick'),
        ),
        is_ins,
        center_ins,
    )


def _ins_span(
        df: pl.LazyFrame,
        is_ins: pl.Expr,
        center: bool = True,
) -> pl.LazyFrame:
    """Extend insertion records to the insertion length.

    Insertion records span the 1 bp insertion site ("pos" to "end"), which is the thick part of the record
    ("pos_thick" and "end_thick" are already set). Thin lines on either side of the site (`center`) or after it add up
    to the insertion length ("varlen"), clipped to the chromosome ("_chrom_len").

    :param df: Track table.
    :param is_ins: Expression selecting insertion records. Other records are unchanged.
    :param center: If True, center insertions on the insertion site. Otherwise, extend insertions from the insertion
        site.

    :return: Table with "pos" and "end" of insertion records extended.
    """
    if center:
        return (
            df
            .with_columns(
                pl.when(is_ins)
                .then((pl.col('end') + pl.col('varlen') // 2).clip(0, pl.col('_chrom_len')))
                .otherwise('end')
                .alias('end')
            )
            .with_columns(
                pl.when(is_ins)
                .then((pl.col('end') - pl.col('varlen')).clip(0))
                .otherwise('pos')
                .alias('pos')
            )
        )

    return df.with_columns(
        pl.when(is_ins)
        .then(pl.max_horizontal(pl.col('pos') + pl.col('varlen'), 'end').clip(0, pl.col('_chrom_len')))
        .otherwise('end')
        .alias('end')
    )
