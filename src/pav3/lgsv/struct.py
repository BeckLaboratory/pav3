"""Generate structure annotations for inter-alignment variants."""

__all__ = [
    'get_ref_trace',
    'merge_ref_trace',
    'qry_trace_str',
    'ref_trace_str',
    'trim_ref_trace',
]

import itertools
from typing import Optional

import polars as pl

from ..align.tables import align_depth_table
from ..const import (
    DEFAULT_LG_TRACE_MERGE_LEN,
    DEFAULT_LG_TRACE_MERGE_PROP,
    DEFAULT_LG_TRACE_TRIM_LEN,
    DEFAULT_LG_TRACE_TRIM_PROP,
)

from .interval import AnchoredInterval

REF_TRACE_SCHEMA = {
    'chrom': pl.String,
    'pos': pl.Int32,
    'end': pl.Int32,
    'depth': pl.Int32,
    'fwd_count': pl.Int32,
    'rev_count': pl.Int32,
    'seg_index': pl.List(pl.Int32),
    'type': pl.String,
}
"""Schema for reference trace tables."""


def _is_structure() -> pl.Expr:
    """Segments in the structure of a passing variant: the anchors and aligned segments passing filters."""
    return pl.col('is_anchor') | (pl.col('filter_pass') & pl.col('is_aligned'))


def get_ref_trace(
        interval: AnchoredInterval,
        df_ref_fai: pl.DataFrame = None,
        is_pass: Optional[bool] = None,
        varlen: Optional[int] = None,
):
    """Get a table representing the trace across the reference locus for this SV.

    This only covers the locus of the SV and omits distal template switches.

    In some cases, a complex SV has no reference context. If there is a clean insertion site (no deleted or duplicated
    bases at the SV site), but the SV is templated from multiple locations (or contains templated and untemplated
    insertions). In these cases, an empty table is returned.

    Adjacent intervals of the same type are merged, and short intervals between two neighbors of the same type are
    absorbed into them (see :func:`merge_ref_trace`). Short intervals at the ends of the trace are then removed (see
    :func:`trim_ref_trace`).

    :param interval: Interval to generate a reference trace for.
    :param df_ref_fai: Reference FASTA index table.
    :param is_pass: Variant passed filters. If True, poor alignment segments are removed from the variant call,
        otherwise, they are retained and the full erroneous CSV structure is reported as a filtered variant. If `None`,
        the variant is assumed to pass if both anchors are not filtered.
    :param varlen: Variant length (query bases between the anchors plus bases duplicated at the variant site for a
        complex variant). Short intervals are absorbed and trimmed relative to the larger of this length and the
        reference bases the trace spans, which measures variants that are mostly deleted reference bases. If `None`,
        only the reference span is used.

    :returns: A reference trace table. Has no rows if there is no reference context at the SV site.
    """
    df_segment = interval.df_segment

    if is_pass is None:
        is_pass = interval.all_anchor_pass

    if interval.n_anchor != 2:
        raise ValueError(f'Interval must have exactly two anchors, got {interval.n_anchor}')

    if is_pass:
        df_segment = df_segment.filter(_is_structure())

    # Set local template switch boundaries
    # Distance from reference positions (pos & end) must be no more half of:
    #   * CPX event in query bases.
    #   * Distance between reference anchoring breakpoints.
    # May not expand beyond anchoring alignments.
    local_dist = max([len(interval.region_ref), len(interval.region_qry)]) // 2

    local_pos = max([
        interval.region_ref.pos - local_dist,
        min([
            df_segment[0, 'pos'],
            df_segment[0, 'end'],
            df_segment[-1, 'pos'],
            df_segment[-1, 'end']
        ])
    ])

    local_end = min([
        interval.region_ref.end + local_dist,
        max([
            df_segment[0, 'pos'],
            df_segment[0, 'end'],
            df_segment[-1, 'pos'],
            df_segment[-1, 'end']
        ])
    ])

    # Get reference trace table
    df_ref_trace = (
        align_depth_table(
            df_segment.filter('is_aligned'),
            df_fai=df_ref_fai,
            retain_filtered=not interval.all_anchor_pass
        )
        .lazy()

        # Remove distal regions
        .with_columns(
            pl.col('pos').clip(lower_bound=local_pos),
            pl.col('end').clip(upper_bound=local_end)
        )
        .filter(
            (pl.col('chrom') == interval.chrom) & (pl.col('end') - pl.col('pos') > 0)
        )

        # Rename  & drop
        .rename({'index': '_index_aligned'})
        .drop('depth')
    )

    df_ref_trace = (
        df_ref_trace

        # Add annotations from the segment table
        .with_row_index('_index_trace')
        .join(
            (
                df_ref_trace
                .with_row_index('_index_trace')
                .explode('_index_aligned')
                .join(
                    (
                        (
                            df_segment
                            .lazy()
                            .with_columns(
                                pl.when(pl.col('is_aligned'))
                                .then(pl.col('is_aligned').cum_sum().over(pl.col('is_aligned')) - 1)
                                .otherwise(None)
                                .alias('_index_aligned')
                            )
                        )
                        .select(['_index_aligned', 'is_rev', 'is_anchor', 'seg_index'])
                    ),
                    on='_index_aligned',
                    how='left'
                )
                .with_columns(
                    pl.col('is_rev') ^ interval.is_rev
                )
                .group_by('_index_trace')
                .agg(
                    (
                        pl.col('is_rev').drop_nulls().sum() +
                        (~ pl.col('is_rev').drop_nulls()).sum()
                    ).alias('depth'),
                    (~ pl.col('is_rev').drop_nulls()).sum().alias('fwd_count'),
                    pl.col('is_rev').drop_nulls().sum().alias('rev_count'),
                    (pl.col('is_anchor').sum() == pl.len()).alias('_all_anchor'),
                    pl.col('seg_index').drop_nulls().explode().alias('seg_index'),
                )
            ),
            on='_index_trace'
        )
        .drop(['_index_aligned', '_index_trace'])

        # Adjust anchor-only segments at the edges to include only segments that are a single fwd copy
        .with_columns(
            (pl.col('_all_anchor') & (
                (pl.col('fwd_count') == 1) & (pl.col('rev_count') == 0)
            )).alias('_all_anchor')
        )

        # Drop anchor-only segments at the edges
        .filter(
            ~pl.col('_all_anchor') | (
                (pl.col('_all_anchor').rle_id() > 0) & (pl.col('_all_anchor').reverse().rle_id().reverse() > 0)
            )
        )
        .drop('_all_anchor')

        # Annotate segment types
        .with_columns(
            (
                pl.when(pl.col('depth') == 0)
                .then(pl.lit('DEL'))
                .when((pl.col('fwd_count') == 1) & (pl.col('rev_count') == 0))
                .then(pl.lit('NML'))
                .when((pl.col('fwd_count') == 0) & (pl.col('rev_count') == 1))
                .then(pl.lit('INV'))
                .when(pl.col('depth') == 2)
                .then(pl.lit('DUP'))
                .when(pl.col('depth') == 3)
                .then(pl.lit('TRP'))
                .when(pl.col('depth') == 4)
                .then(pl.lit('QUAD'))
                .otherwise(pl.lit('HDUP'))
            ).alias('type')
        )
        .with_columns(
            pl.when((pl.col('depth') < 2) | (pl.col('rev_count') == 0))
            .then(pl.col('type'))
            .when(pl.col('fwd_count') <= 1)
            .then(pl.concat_str(pl.lit('INV'), pl.col('type')))
            .when(pl.col('fwd_count') > 1)
            .then(pl.concat_str(pl.lit('MIX'), pl.col('type')))
            .alias('type')
        )

        # Complete table
        .collect()
    )

    df_ref_trace = (
        df_ref_trace
        .cast(REF_TRACE_SCHEMA)
        .select(REF_TRACE_SCHEMA.keys())
    )

    if df_ref_trace.height == 0:
        return df_ref_trace

    sv_len = max(varlen or 0, df_ref_trace[-1, 'end'] - df_ref_trace[0, 'pos'])

    return trim_ref_trace(merge_ref_trace(df_ref_trace, sv_len=sv_len), sv_len=sv_len)


def merge_ref_trace(
        df_ref_trace: pl.DataFrame,
        sv_len: int,
        min_len: int = DEFAULT_LG_TRACE_MERGE_LEN,
        min_prop: float = DEFAULT_LG_TRACE_MERGE_PROP,
) -> pl.DataFrame:
    """Merge reference trace intervals of the same type.

    The reference trace is a copy-number track: an interval is a run of reference bases covered by the same set of
    segments, and a new interval starts wherever that set changes, even if the copy number does not. For example, a
    tandem duplication inserted into one alignment record splits at the insertion site, where the left and right parts
    of the record meet, and is traced as "DUP:DUP". Adjacent intervals of the same type ("type" column, e.g. "DUP") are
    one feature and are merged. Types that cover more than one copy-number state ("HDUP" for five or more copies,
    "INVDUP" for one forward and one reverse copy or two reverse copies) are merged across those states.

    An interval between two neighbors of the same type is absorbed with them into one interval if it is shorter than
    `min_len` and no longer than `min_prop` of `sv_len`. These are breakpoint jitter where two segments meet, for
    example "DUP:NML[1]:DUP" when the two copies of a duplication stop one base short of each other. Shorter intervals
    are absorbed first, and an interval that becomes flanked by two neighbors of the same type after a merge is tested
    again. Intervals at the ends of the trace and intervals between neighbors of different types are kept at any
    length.

    :param df_ref_trace: Reference trace table sorted by reference position (see `REF_TRACE_SCHEMA`).
    :param sv_len: Variant length that `min_prop` is relative to.
    :param min_len: Absorb intervals shorter than this length.
    :param min_prop: Absorb intervals no longer than this proportion of `sv_len`.

    :returns: Reference trace table. A merged interval spans its parts, lists the segments of all of them
        (`seg_index`, sorted), and takes its type and copy counts ("depth", "fwd_count", "rev_count") from its longest
        part of the type it was merged as (the leftmost if tied). Unmerged intervals are unchanged.
    """
    max_absorb = min(min_len - 1, min_prop * sv_len)

    def row_len(row: dict) -> int:
        return row['end'] - row['pos']

    def merge(parts: list[dict]) -> dict:
        longest = max(
            (part for part in parts if part['type'] == parts[0]['type']),
            key=row_len,
        )

        return {
            **longest,
            'pos': parts[0]['pos'],
            'end': parts[-1]['end'],
            'seg_index': sorted({seg_index for part in parts for seg_index in part['seg_index']}),
        }

    # Merge runs of intervals of the same type
    row_list = [
        merge(run) if len(run) > 1 else run[0]
        for run in (
            list(run) for _, run in itertools.groupby(df_ref_trace.iter_rows(named=True), key=lambda row: row['type'])
        )
    ]

    # Absorb short intervals between neighbors of the same type, shortest first
    while True:
        absorb_list = [
            index for index in range(1, len(row_list) - 1)
            if (
                row_list[index - 1]['type'] == row_list[index + 1]['type']
                and row_len(row_list[index]) <= max_absorb
            )
        ]

        if not absorb_list:
            break

        index = min(absorb_list, key=lambda i: row_len(row_list[i]))
        row_list[index - 1:index + 2] = [merge(row_list[index - 1:index + 2])]

    if len(row_list) == df_ref_trace.height:
        return df_ref_trace

    return pl.DataFrame(row_list, schema=df_ref_trace.schema)


def trim_ref_trace(
        df_ref_trace: pl.DataFrame,
        sv_len: int,
        min_len: int = DEFAULT_LG_TRACE_TRIM_LEN,
        min_prop: float = DEFAULT_LG_TRACE_TRIM_PROP,
) -> pl.DataFrame:
    """Remove short intervals from the ends of a reference trace.

    Short intervals at the ends of the trace are breakpoint features where a segment meets an anchor, for example the
    17 deleted bases in "DEL[19,620]:INV[2,279]:DEL[17]", not part of the variant structure. Intervals before the first
    and after the last interval that is at least `min_len` or at least `min_prop` of `sv_len` long are removed. A trace
    of only short intervals, such as "DUP[2]" at an insertion site, becomes empty.

    :param df_ref_trace: Reference trace table sorted by reference position (see `REF_TRACE_SCHEMA`).
    :param sv_len: Variant length that `min_prop` is relative to.
    :param min_len: Keep intervals at least this long.
    :param min_prop: Keep intervals at least this proportion of `sv_len` long.

    :returns: Reference trace table without short intervals at its ends.
    """
    min_keep = min(min_len, min_prop * sv_len)

    keep_list = [
        index for index, length in enumerate((df_ref_trace['end'] - df_ref_trace['pos']).to_list())
        if length >= min_keep
    ]

    if not keep_list:
        return df_ref_trace.clear()

    return df_ref_trace.slice(keep_list[0], keep_list[-1] - keep_list[0] + 1)


def qry_trace_str(
        df_segment: pl.DataFrame,
        is_pass: Optional[bool] = None,
) -> str:
    """Get a string representing the query path through template switches, duplicated regions, and insertions.

    Query segments between the anchors are written in reference orientation (query order, or reverse query order if
    the anchors are reverse-complemented):

    * An aligned segment is a template switch to the segment followed by the reference bases it copies,
      "TS[n(strand)]:DUP[ref_len-qry_len(strand)]". The switch distance n is from the end of the previous aligned
      segment on the reference (the left anchor for the first) to the start of this segment, using reference start and
      end positions for either strand. A switch to another chromosome is "TSCHR[chrom:pos(strand)]".
    * Query bases between aligned segments are inserted sequence, "INS[len(.)]".

    The trace ends with the template switch to the right anchor.

    :param df_segment: Segment table.
    :param is_pass: Variant passed filters. If True, aligned segments failing filters are not part of the variant
        structure (as in the reference trace): their query bases are written as inserted sequence, merged with adjacent
        inserted sequence. If False, the full structure is written, including aligned segments failing filters. If
        `None`, the variant is assumed to pass if both anchors pass filters.

    :returns: Query trace string.
    """
    if df_segment.height < 2 or not df_segment[0, 'is_anchor'] or not df_segment[-1, 'is_anchor']:
        raise ValueError('Invalid segment table: Table should begin and end with anchor segments')

    if is_pass is None:
        is_pass = df_segment.filter(pl.col('is_anchor')).select(pl.col('filter_pass').all()).item()

    if is_pass:
        df_segment = df_segment.with_columns(_is_structure().fill_null(False).alias('is_aligned'))

    df_segment = (
        df_segment
        .sort(['qry_id', 'qry_pos', 'qry_end'])
        .drop('strand', strict=False)
    )

    if df_segment.filter(pl.col('is_anchor')).select(pl.col('is_rev').all()).item():
        df_segment = (
            df_segment
            .with_columns(
                pl.col('qry_end').alias('qry_pos'),
                pl.col('qry_pos').alias('qry_end'),
                ~ pl.col('is_rev'),
            )
            .reverse()
        )

    df_segment = df_segment.with_columns(
        pl.col('is_rev').cast(pl.String).replace(
            ['true', 'false'],
            ['-', '+']
        )
        .fill_null('.')
        .alias('strand')
    )

    # Make structure table
    row = df_segment.row(0, named=True)
    last_chrom = row['chrom']
    last_end = row['end']

    struct_list = []
    ins_len = 0

    for row in df_segment[1:].iter_rows(named=True):
        if not row['is_aligned']:
            ins_len += row['len_qry']
            continue

        if ins_len > 0:
            struct_list.append(f'INS[{ins_len:,}(.)]')
            ins_len = 0

        if row['chrom'] != last_chrom:
            struct_list.append(f'TSCHR[{row["chrom"]}:{row["pos"]:,}({row["strand"]})]')
        else:
            struct_list.append(f'TS[{row["pos"] - last_end:,}({row["strand"]})]')

        if not row['is_anchor']:
            struct_list.append(f'DUP[{row["len_ref"]:,}-{row["len_qry"]:,}({row["strand"]})]')

        last_chrom = row['chrom']
        last_end = row['end']

    return ':'.join(struct_list)


def ref_trace_str(
        df_ref_trace: pl.DataFrame,
        with_len: bool = True,
):
    """Get reference structure string describing a complex SV from the reference perspective.

    :param df_ref_trace: Reference trace table.
    :param with_len: Whether to include the length of each segment in the structure string.

    :returns: A string describing the reference structure.
    """
    if with_len:
        fmt_expr = pl.format(
            '{}[{}]',
            pl.col('type'),
            (pl.col('end') - pl.col('pos')).map_elements(lambda x: f'{x:,}', return_dtype=pl.String)
        )
    else:
        fmt_expr = pl.col('type')

    return (
        df_ref_trace
        .select(fmt_expr.str.join(':'))
        .item()
    )
