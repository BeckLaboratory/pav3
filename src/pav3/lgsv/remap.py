"""Large variant calls from remapped intra-alignment insertions.

The inserted sequence of intra-alignment insertions is mapped to the reference
(:func:`pav3.align.remap.map_insertions`). An insertion with mapped copies is called again by the large variant caller
over a :class:`pav3.lgsv.interval.RemapInsInterval`: the
alignment record the insertion was called on, split at the insertion site, anchors both sides, and the mapped records
are the segments between the anchors. Deletions adjacent to the insertion on the same record (INS/DEL pairs) are the
reference gap between the anchors.

**Which insertions.** Only mapped records without filters are segments (records below the minimum MAPQ are not used,
as for unaligned query sequence between alignment records). An insertion is called if it has such a record and:

* it is not a tandem duplication (:mod:`pav3.call.td`), and
* it has an adjacent deletion (INS/DEL pair), or it has a copy that is not local. A local copy is on the insertion's
  reference sequence within max(insertion length, `local_min`) of the site: inserted sequence copying a nearby unit of
  a tandem repeat, not a dispersed duplication.

A tandem duplication with an adjacent deletion is not called: the tandem duplication test accepts only a deletion
within its tolerance (a TD with a few reference bases deleted at the breakpoint), and a rotated copy split into two
pieces at the site would otherwise be called a complex variant. Insertions whose adjacent deletion is also adjacent to
another insertion are not called (the deleted bases would be in two calls).

Insertions that are part of a large variant call are not called again: insertions on a record that is an aligned
segment of a large variant call (its variants are INNER variants of the call) and insertions inside the reference
region of a large variant call (DISCORD), given as `inter_variants`.

The call is used only if the mapped copies cover at least `min_aligned_prop` of the inserted bases (parameter
"lg_cpx_min_aligned_prop"). An insertion with a small piece matching another locus is mostly unexplained sequence, and
calling it a complex variant or a duplication of that piece is often wrong: transposable element insertions have pieces
matching other copies of the element, many with a high MAPQ.

The insertion (and deletion) must be in the query-trimmed and query-reference-trimmed versions of its record.
Insertions trimmed from a record are redundant calls on another record, which is called instead.

**Results** (:const:`REMAP_ACTION_SCHEMA`, one row per insertion called, and one per deletion replaced):

* "REPLACE": the call is a complex variant or an inversion. It replaces the insertion and its adjacent deletions
  (dropped from the intra-alignment calls at integration) and is written with the large variant calls.
* "DUP": the call is an insertion or a deletion (the same calls as the intra-alignment variants). The insertion keeps
  its call and gets the mapped copies that are not local as duplicated regions ("dup"; dispersed, "is_tandem" False).
  Copies overlapping the deleted bases of an INS/DEL pair are not duplications and are left out.
* "NONE": no variant call over the interval, mapped copies covering too little of the insertion, or no duplicated
  region; the intra-alignment calls are unchanged.
"""

__all__ = [
    'REMAP_ACTION_REPLACE',
    'REMAP_ACTION_DUP',
    'REMAP_ACTION_NONE',
    'REMAP_ACTION_SCHEMA',
    'RemapInsCall',
    'call_remapped_ins',
    'remap_action_table',
    'apply_remap_action',
]

import collections
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any, Optional

import polars as pl

from .. import const, schema
from ..align.remap import INS_LINK_KEY, ins_link_key_exprs

from .call import call_interval
from .interval import RemapInsInterval
from .resources import CallerResources
from .variant import Variant

REMAP_ACTION_REPLACE = 'REPLACE'
"""The large variant call replaces the intra-alignment insertion and its adjacent deletions."""

REMAP_ACTION_DUP = 'DUP'
"""The insertion keeps its call and gets the mapped copies as duplicated regions."""

REMAP_ACTION_NONE = 'NONE'
"""No change to the intra-alignment calls."""

_KEY = list(INS_LINK_KEY)

REMAP_ACTION_SCHEMA: dict[str, pl.DataType] = {
    'var_align_index': schema.ALIGN['align_index'],
    'var_qry_pos': schema.VARIANT['qry_pos'],
    'var_qry_end': schema.VARIANT['qry_end'],
    'vartype': schema.VARIANT['vartype'],
    'action': pl.String,
    'lg_vartype': pl.String,
    'var_index': schema.VARIANT['var_index'],
    'dup': schema.VARIANT['dup'],
}
"""Results of large variant calls on remapped insertions (:func:`remap_action_table`).

* var_align_index, var_qry_pos, var_qry_end, vartype: Intra-alignment variant (the alignment record it was called on,
  its query coordinates, and "INS" or "DEL"). Deletions are listed only when replaced.
* action: :const:`REMAP_ACTION_REPLACE`, :const:`REMAP_ACTION_DUP`, or :const:`REMAP_ACTION_NONE`.
* lg_vartype: Type of the large variant call over the interval ("INS", "DEL", "INV", "CPX", "PATCH" if no variant
  was found or the region matches the reference, or "NULL" if the anchors cannot support the variant).
* var_index: The replacing large variant call ("var_index" in the large variant tables), null unless replaced.
* dup: Duplicated regions for the insertion (action "DUP"), null otherwise.
"""


@dataclass
class RemapInsCall:
    """A large variant call over a remapped insertion.

    :ivar ins_key: Insertion (values of :const:`pav3.align.remap.INS_LINK_KEY`).
    :ivar del_keys: Adjacent deletions (the same key).
    :ivar variant: Large variant call over the interval.
    :ivar action: One of the `REMAP_ACTION_*` constants.
    :ivar dup: Duplicated regions (action "DUP").
    """

    ins_key: tuple[int, int, int]
    del_keys: list[tuple[int, int, int]]
    variant: Variant
    action: str
    dup: Optional[list[dict[str, Any]]] = field(default=None)


def call_remapped_ins(
        caller_resources: CallerResources,
        df_insdel: pl.DataFrame | pl.LazyFrame,
        df_remap: pl.DataFrame | pl.LazyFrame,
        df_td: pl.DataFrame | pl.LazyFrame,
        local_min: int = const.DEFAULT_LG_REMAP_LOCAL_MIN,
        min_aligned_prop: float = const.DEFAULT_LG_CPX_MIN_ALIGNED_PROP,
        inter_variants: Optional[Iterable[Variant]] = None,
) -> list[RemapInsCall]:
    """Call large variants over remapped insertions.

    See the module documentation for which insertions are called and what the results mean.

    :param caller_resources: Caller resources.
    :param df_insdel: Intra-alignment INS/DEL calls (columns "vartype", "chrom", "pos", "end", "varlen", "qry_pos",
        "qry_end", and "align_source").
    :param df_remap: Remapped insertion records (:func:`pav3.align.remap.map_insertions`).
    :param df_td: Tandem duplication tests of the remapped insertions (:const:`pav3.call.td.TD_SCHEMA`).
    :param local_min: Copies within max(insertion length, this distance) of the insertion site are local.
    :param min_aligned_prop: Minimum proportion of inserted bases covered by mapped copies for the call to be used.
    :param inter_variants: Large variant calls between alignment records. Insertions on their aligned segments or
        inside their reference regions are not called.

    :returns: One call per insertion called, in insertion order.
    """
    df_insdel = df_insdel.lazy().with_columns(ins_link_key_exprs())

    # Passing mapped records
    df_seg_all = (
        df_remap.lazy()
        .filter(pl.col('filter').list.len() == 0)
        .collect()
    )

    if df_seg_all.height == 0:
        return []

    # Insertions with passing records and their adjacent deletions
    df_del = (
        df_insdel
        .filter(pl.col('vartype') == 'DEL')
        .select(*_KEY, 'chrom', 'pos', 'end')
    )

    df_ins = (
        df_insdel
        .filter(pl.col('vartype') == 'INS')
        .select(*_KEY, 'chrom', 'pos', 'varlen')
        .join(df_seg_all.lazy().select(_KEY).unique(), on=_KEY, how='semi')
        .join(
            df_td.lazy().select(*_KEY, 'td_status'),
            on=_KEY, how='left'
        )
        .collect()
    )

    del_dict: dict[tuple[int, str, int], list[dict[str, Any]]] = {}

    for row in df_del.join(
            df_ins.lazy().select(pl.col('var_align_index'), 'chrom').unique(),
            on=['var_align_index', 'chrom'], how='semi'
    ).collect().iter_rows(named=True):
        for site in (row['pos'], row['end']):
            del_dict.setdefault((row['var_align_index'], row['chrom'], site), []).append(row)

    seg_dict = df_seg_all.sort(_KEY + ['qry_pos']).partition_by(_KEY, as_dict=True, maintain_order=True)

    # Deletions adjacent to more than one insertion
    del_count = collections.Counter(
        tuple(row[col] for col in _KEY)
        for ins in df_ins.iter_rows(named=True)
        for row in del_dict.get((ins['var_align_index'], ins['chrom'], ins['pos']), [])
    )

    # Large variant calls: aligned segments and reference regions
    inter_index, inter_region = _inter_exclusions(inter_variants)

    # Select insertions
    call_list = []

    for ins in df_ins.iter_rows(named=True):
        ins_key = tuple(ins[col] for col in _KEY)
        del_list = del_dict.get((ins['var_align_index'], ins['chrom'], ins['pos']), [])
        df_seg = seg_dict[ins_key]

        if ins['td_status'] == 'TD':
            continue

        if any(del_count[tuple(row[col] for col in _KEY)] > 1 for row in del_list):
            continue

        if ins['var_align_index'] in inter_index or any(
                pos <= ins['pos'] < end for pos, end in inter_region.get(ins['chrom'], [])
        ):
            continue

        is_local = _is_local(df_seg, ins, local_min)

        if not del_list and is_local.all():
            continue

        call_list.append((ins, ins_key, del_list, df_seg.filter(~is_local)))

    if not call_list:
        return []

    # Anchoring records
    anchor_index = {ins['var_align_index'] for ins, _, _, _ in call_list}

    anchor_dict = {
        name: {
            row['align_index']: row for row in (
                df.filter(pl.col('align_index').is_in(anchor_index))
                .drop('align_ops', strict=False)
                .collect()
                .iter_rows(named=True)
            )
        } for name, df in (
            ('qry', caller_resources.df_align_qry),
            ('qryref', caller_resources.df_align_qryref),
            ('none', caller_resources.df_align_none),
        )
    }

    # Call
    remap_call_list = []

    for ins, ins_key, del_list, df_seg_distal in call_list:
        df_seg = seg_dict[ins_key]
        ref_pos = min([ins['pos']] + [row['pos'] for row in del_list])
        ref_end = max([ins['pos']] + [row['end'] for row in del_list])

        anchors = [anchor_dict[name].get(ins['var_align_index']) for name in ('qry', 'qryref', 'none')]

        if any(
                anchor is None or not (
                    anchor['pos'] < ref_pos and ref_end < anchor['end']
                    and anchor['qry_pos'] < ins['var_qry_pos'] and ins['var_qry_end'] < anchor['qry_end']
                )
                for anchor in anchors
        ):
            # Trimmed from its record (or at the end of it)
            continue

        interval = RemapInsInterval(
            ref_pos=ref_pos,
            ref_end=ref_end,
            qry_pos=ins['var_qry_pos'],
            qry_end=ins['var_qry_end'],
            anchor_qry=anchors[0],
            anchor_qryref=anchors[1],
            anchor_none=anchors[2],
            df_seg=df_seg,
            caller_resources=caller_resources,
        )

        variant = call_interval(interval, caller_resources)

        del_keys = [tuple(row[col] for col in _KEY) for row in del_list]

        if interval.qry_aligned_prop < min_aligned_prop:
            remap_call_list.append(RemapInsCall(ins_key, del_keys, variant, REMAP_ACTION_NONE))
            continue

        if variant.is_variant and not variant.is_patch and variant.vartype in {'CPX', 'INV'}:
            remap_call_list.append(RemapInsCall(ins_key, del_keys, variant, REMAP_ACTION_REPLACE))
            continue

        dup = None

        if variant.is_variant and not variant.is_patch and variant.vartype in {'INS', 'DEL'}:
            dup = [
                region for region in _segment_dup(df_seg_distal, interval.is_rev)
                if not (region['chrom'] == interval.chrom and region['pos'] < ref_end and region['end'] > ref_pos)
            ]

        remap_call_list.append(RemapInsCall(
            ins_key, del_keys, variant, REMAP_ACTION_DUP if dup else REMAP_ACTION_NONE, dup if dup else None
        ))

    return remap_call_list


def remap_action_table(
        remap_call_list: list[RemapInsCall],
) -> pl.DataFrame:
    """Get a table of large variant call results on remapped insertions.

    Variants replacing intra-alignment calls must have "var_index" set (the index in the large variant tables).

    :param remap_call_list: Large variant calls (:func:`call_remapped_ins`).

    :returns: A table of results (:const:`REMAP_ACTION_SCHEMA`).
    """
    rows = []

    for remap_call in remap_call_list:
        variant = remap_call.variant

        if variant.is_patch:
            lg_vartype = 'PATCH'
        elif variant.is_null:
            lg_vartype = 'NULL'
        else:
            lg_vartype = variant.vartype

        is_replace = remap_call.action == REMAP_ACTION_REPLACE

        if is_replace and variant.var_index is None:
            raise ValueError(f'Variant replacing a remapped insertion has no "var_index": {variant}')

        for key, vartype in [(remap_call.ins_key, 'INS')] + [(key, 'DEL') for key in remap_call.del_keys]:
            if vartype == 'DEL' and not is_replace:
                continue

            rows.append({
                **dict(zip(_KEY, key)),
                'vartype': vartype,
                'action': remap_call.action,
                'lg_vartype': lg_vartype,
                'var_index': variant.var_index if is_replace else None,
                'dup': remap_call.dup if vartype == 'INS' else None,
            })

    return pl.DataFrame(rows, schema=REMAP_ACTION_SCHEMA)


def _segment_dup(df_seg: pl.DataFrame, is_rev: bool) -> list[dict[str, Any]]:
    """Get duplicated regions of mapped records (dispersed duplications).

    :param df_seg: Mapped records.
    :param is_rev: Orientation of the anchoring record.

    :returns: A list of "dup" regions ("is_rev" True for records inverted relative to the anchoring record).
    """
    return [
        {**row, 'is_tandem': False}
        for row in (
            df_seg
            .select('chrom', 'pos', 'end', (pl.col('is_rev') ^ is_rev).alias('is_rev'))
            .sort('chrom', 'pos', 'end')
            .iter_rows(named=True)
        )
    ]


def _is_local(df_seg: pl.DataFrame, ins: dict[str, Any], local_min: int) -> pl.Series:
    """Get a mask of local mapped records (see the module documentation).

    :param df_seg: Mapped records.
    :param ins: Insertion ("chrom", "pos", and "varlen").
    :param local_min: Minimum local distance.

    :returns: True for records on the insertion's reference sequence within max(insertion length, `local_min`) of the
        site.
    """
    local_dist = max(ins['varlen'], local_min)

    return (
        (df_seg['chrom'] == ins['chrom'])
        & (
            (df_seg['pos'] - ins['pos']).clip(lower_bound=0) + (ins['pos'] - df_seg['end']).clip(lower_bound=0)
            <= local_dist
        )
    )


def _inter_exclusions(
        inter_variants: Optional[Iterable[Variant]],
) -> tuple[set[int], dict[str, list[tuple[int, int]]]]:
    """Get the aligned segments and reference regions of large variant calls.

    :param inter_variants: Large variant calls (patch and null variants are ignored).

    :returns: A tuple of a set of alignment indexes of aligned segments (not anchors), and a dict of reference regions
        (pos, end) by chromosome for variants spanning more than one reference base.
    """
    inter_index = set()
    inter_region = collections.defaultdict(list)

    for variant in (inter_variants if inter_variants is not None else []):
        if variant.is_null or variant.is_patch:
            continue

        inter_index |= set(
            variant.df_segment
            .filter(pl.col('is_aligned'), ~pl.col('is_anchor'))
            ['align_index'].drop_nulls().to_list()
        )

        if variant.end > variant.pos + 1:
            inter_region[variant.chrom].append((variant.pos, variant.end))

    return inter_index, dict(inter_region)


def apply_remap_action(
        df: pl.LazyFrame,
        df_action: pl.DataFrame | pl.LazyFrame,
) -> pl.LazyFrame:
    """Apply large variant calls over remapped insertions to intra-alignment INS/DEL calls.

    Insertions and deletions replaced by a large variant call (action "REPLACE") are dropped. Insertions with action
    "DUP" get the duplicated regions unless they already have regions (a tandem duplication,
    :func:`pav3.call.td.apply_td`). The subtype is not set here (:func:`pav3.call.integrate.set_ins_dup_subtype`).

    :param df: Intra-alignment INS/DEL calls.
    :param df_action: Results of large variant calls over remapped insertions (:const:`REMAP_ACTION_SCHEMA`).

    :returns: `df` without the replaced calls and with "dup" ("dup" is added as a null column if missing).
    """
    col_list = df.collect_schema().names()

    if 'dup' not in col_list:
        df = df.with_columns(pl.lit(None).cast(schema.VARIANT['dup']).alias('dup'))
        col_list.append('dup')

    df_action = df_action.lazy()

    return (
        df
        .with_columns(ins_link_key_exprs())
        .join(
            df_action.filter(pl.col('action') == REMAP_ACTION_REPLACE).select(*_KEY, 'vartype'),
            on=_KEY + ['vartype'], how='anti', maintain_order='left',
        )
        .join(
            df_action.filter(pl.col('action') == REMAP_ACTION_DUP).select(
                *_KEY, 'vartype', pl.col('dup').alias('_remap_dup')
            ),
            on=_KEY + ['vartype'], how='left', maintain_order='left',
        )
        .with_columns(
            pl.when(pl.col('dup').list.len().fill_null(0) > 0)
            .then(pl.col('dup'))
            .otherwise(pl.coalesce('_remap_dup', 'dup'))
            .alias('dup')
        )
        .select(col_list)
    )
