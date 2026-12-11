"""Tandem duplication (TD) annotation of remapped insertions.

The inserted sequence of intra-alignment insertions is mapped back to the reference in query orientation
(:func:`pav3.align.remap.map_insertions`). An insertion whose sequence maps next to its own insertion site is a tandem
duplication of the mapped reference region. The insertion stays the variant call: it gets subtype "DUP:TANDEM"
("DUP:TANDEM:INV" if inverted) and the duplicated region in its "dup" column, and
:func:`pav3.call.integrate.add_ins_derived` emits the duplication as a derived variant with the same subtype. The
insertion is not moved to an end of the duplicated region.

Coordinates below are reference coordinates. The insertion site P is the insertion's reference position (inserted
bases are between reference bases P - 1 and P). The tolerance is min(`site_prop` x insertion length, `site_max`).
"Anchor orientation" is the orientation of the alignment record the insertion was called on (the anchoring record):
the order of the inserted bases on the reference strand, which reverses query order when the record is
reverse-complemented.

**One fragment.** The inserted sequence maps in one record next to the site (its distance to P is at most the
tolerance) or containing it with an end within `site_max` of P. The duplicated region is the record's reference
interval.

A record containing P with both ends farther than `site_max` is not one tandem copy in unique sequence: inserting
R1 R2 between R1 and R2 gives R1 R1 R2 R2, two adjacent copies. In a tandem repeat array it is: the copy starting or
ending at P is as good, but minimap2 often reports only one of the overlapping copies, so remapping cannot prefer it
(:func:`pav3.align.remap.map_seqs`). With the reference (`ref_fa_filename`), the inserted sequence (in the copy's
orientation) is aligned end to end to the record's reference interval and to the two reference windows of the same
length ending and starting at P (abutting copies). If an abutting copy scores at least as well as the record's interval
less one gap of `max_gap_len` (the gap limit), the insertion is a TD of that abutting copy (the higher scoring one, the
window starting at P if tied). Otherwise, or without the reference, it fails the site test.

**Two fragments.** A rotated copy, where the insertion breakpoint falls inside the duplicated region, maps in two
pieces that meet at the insertion site (Audano et al., Genome Research, doi:10.1101/gr.278203.123). The sample has two
copies of reference region R; the insertion is the end of one copy followed by the start of the other, so its first
piece (A, in anchor orientation) maps to the end of R, right of P, and its second piece (B) maps to the start of R,
left of P. The test requires:

* both fragments in the same orientation;
* B then A on the reference (B starts and ends before A);
* the junction (between B's end and A's start, which may overlap) within the tolerance of P.

The duplicated region spans both fragments (B's start to A's end).

**Inverted TD.** A fragment is inverted when its orientation differs from the anchoring record's. Inverted fragments
follow the same rules, and the TD is inverted ("is_rev" in "dup", subtype "DUP:TANDEM:INV"). For two inverted
fragments, B then A with the site between them is the inverted copy of a region crossing the site, split into two
records.

**Duplicated region length.** The duplicated region must match the inserted bases aligned to it: its length minus
the aligned query bases (net deletions inside the copy, and the reference gap between two fragments) must be within the
tolerance. A copy with a large deletion relative to the reference would otherwise report a duplication much longer than
the inserted sequence. Unaligned inserted bases at the ends are scored by the flank check instead.

**Gap checks.** Gap scores come from the alignment score model (negative, with gap(0) = 0).

* Flanks: x and y are the unaligned inserted bases before the first fragment and after the last one, and d is the
  length of a deletion adjacent to the insertion (called on the same alignment record and touching the site). The TD
  fails if gap(x) + gap(y) + gap(d) < gap(`max_gap_len`).
* Between two fragments: zq is the query gap between the fragments, and zr is the reference distance between B's end
  and A's start (gap or overlap). The TD fails if gap(zq) + gap(zr) < gap(`max_gap_len`).

**Adjacent deletion.** An insertion with an adjacent deletion is a TD only if the deletion is small relative to the
insertion (a TD with a few reference bases deleted at the breakpoint): d must be within the tolerance, the same
min(`site_prop` x insertion length, `site_max`) used for the distance to the site. The deletion also counts against
the flank gap check. The large variant caller (lgsv) will take INS/DEL pairs before the TD test when it handles
remapped insertions, and the TD test will then see only pairs lgsv did not change.

All records of an insertion are used, including records with filters (e.g. "MAPQ"): placing a copy at the insertion
site is local evidence for the duplication even when the copy is not unique. Among equally scoring alignments of the
inserted sequence, remapping keeps the one in the same orientation nearest the insertion site
(:func:`pav3.align.remap.map_seqs`).

**Stray records.** A short piece of a split TD may have no equally scoring copy near the site and land anywhere with a
low MAPQ, which would fail the test (CHROM, N_FRAG, ORDER, or SITE) although the rest of the insertion is a TD. If the
test fails, it is run again without filtered records that are on another reference sequence or farther from the site
than the tolerance. Their inserted bases are then unaligned and count against the flank (or fragment) gap check. The
retry result is used if it is a TD ("n_drop" is the number of records left out); otherwise the first result is
reported.
"""

__all__ = [
    'TD_STATUS_TD',
    'TD_STATUS_CHROM',
    'TD_STATUS_N_FRAG',
    'TD_STATUS_ORIENT',
    'TD_STATUS_ORDER',
    'TD_STATUS_SITE',
    'TD_STATUS_DEL',
    'TD_STATUS_FLANK_GAP',
    'TD_STATUS_FRAG_GAP',
    'TD_STATUS_DUP_LEN',
    'TD_SCHEMA',
    'annotate_td',
    'apply_td',
]

from contextlib import nullcontext
from pathlib import Path
from typing import Any, Optional

from agglovar.align.score import ScoreModel
import polars as pl
import pysam

from .. import const, schema
from ..align.remap import INS_LINK_SCHEMA, ins_link_exprs
from ..aligner import AlignMode, PAVAligner
from ..params import get_score_model
from ..seq import rev_compl
from .expr import ins_dup_subtype_expr

TD_STATUS_TD = 'TD'
"""Tandem duplication."""

TD_STATUS_CHROM = 'CHROM'
"""A fragment is on a different chromosome from the insertion."""

TD_STATUS_N_FRAG = 'N_FRAG'
"""More than two fragments."""

TD_STATUS_ORIENT = 'ORIENT'
"""Two fragments in different orientations."""

TD_STATUS_ORDER = 'ORDER'
"""Two fragments not in the expected order on the reference (B then A)."""

TD_STATUS_SITE = 'SITE'
"""The fragment (one fragment; nearest end if it contains the site) or the junction between fragments (two fragments)
is too far from the site."""

TD_STATUS_DEL = 'DEL'
"""Deletions adjacent to the insertion are longer than the tolerance (not small relative to the insertion)."""

TD_STATUS_FLANK_GAP = 'FLANK_GAP'
"""Unaligned inserted bases at the ends and an adjacent deletion score below the gap limit."""

TD_STATUS_FRAG_GAP = 'FRAG_GAP'
"""The query and reference gaps between two fragments score below the gap limit."""

TD_STATUS_DUP_LEN = 'DUP_LEN'
"""The duplicated region length differs from the aligned inserted bases by more than the tolerance."""

TD_SCHEMA: dict[str, pl.DataType] = {
    **INS_LINK_SCHEMA,
    'td_status': pl.String,
    'n_frag': pl.Int32,
    'n_drop': pl.Int32,
    'is_inv': pl.Boolean,
    'site_dist': pl.Int64,
    'gap_x': pl.Int64,
    'gap_y': pl.Int64,
    'gap_d': pl.Int64,
    'gap_zq': pl.Int64,
    'gap_zr': pl.Int64,
    'flank_score': pl.Float32,
    'frag_score': pl.Float32,
    'dup_diff': pl.Int64,
    'copy_score': pl.Float32,
    'abut_score': pl.Float32,
    'dup': schema.VARIANT['dup'],
}
"""Tandem duplication test of remapped insertions (:func:`annotate_td`), one row per insertion with records.

* var_index, var_id, var_align_index, var_qry_pos, var_qry_end: The insertion
  (:const:`pav3.align.remap.INS_LINK_SCHEMA`).
* td_status: "TD" or the first test that failed (`TD_STATUS_*` constants).
* n_frag: Number of remapped records.
* n_drop: Filtered records left out of the test because they are on another reference sequence or far from the site
  (0 if all records were used; see "Stray records" in the module documentation).
* is_inv: Fragments are inverted relative to the anchoring record (null if fragments differ in orientation).
* site_dist: Distance from the insertion site to the nearest end of the fragment (one fragment) or to the junction
  (two fragments). Null if not tested.
* gap_x, gap_y: Unaligned inserted bases before the first and after the last fragment (query order).
* gap_d: Total length of deletions adjacent to the insertion.
* gap_zq, gap_zr: Query and reference gap between two fragments (null for one fragment).
* flank_score: gap(x) + gap(y) + gap(d).
* frag_score: gap(zq) + gap(zr) (null for one fragment).
* dup_diff: Duplicated region length minus the aligned inserted bases (null if not tested).
* copy_score, abut_score: Scores of the inserted sequence aligned end to end to the record's reference interval and
  to the best abutting copy (one fragment containing the site, tested with the reference; null otherwise).
* dup: The duplicated reference region for tandem duplications ("is_rev" is "is_inv", "is_tandem" is True), null
  otherwise.
"""


def annotate_td(
        df_insdel: pl.DataFrame | pl.LazyFrame,
        df_remap: pl.DataFrame | pl.LazyFrame,
        score_model: Optional[ScoreModel | str] = None,
        site_prop: float = const.DEFAULT_TD_SITE_PROP,
        site_max: int = const.DEFAULT_TD_SITE_MAX,
        max_gap_len: int = const.DEFAULT_TD_MAX_GAP_LEN,
        ref_fa_filename: Optional[str | Path] = None,
        abut_band: int = const.DEFAULT_TD_ABUT_BAND,
) -> pl.DataFrame:
    """Test remapped insertions for tandem duplication signatures.

    See the module documentation for the rules.

    :param df_insdel: Intra-alignment INS/DEL table the insertions were remapped from (columns "vartype", "chrom",
        "pos", "end", "varlen", "qry_pos", "qry_end", "qry_rev", "align_source", and "seq" if `ref_fa_filename` is
        set). Deletions are used to find deletions adjacent to insertions.
    :param df_remap: Remapped insertion records (:func:`pav3.align.remap.map_insertions`).
    :param score_model: Alignment score model for gap scores.
    :param site_prop: Tolerance as a proportion of the insertion length. Limits the distance to the site and the
        length of adjacent deletions.
    :param site_max: Maximum tolerance (bp), and the maximum distance from the site to the nearest end of one fragment
        containing the site.
    :param max_gap_len: Gap scores summing below the score of one gap of this length fail the gap checks.
    :param ref_fa_filename: Reference FASTA (indexed) for testing copies next to the site when one fragment contains
        it (see the module documentation). If None, such fragments fail the site test.
    :param abut_band: Band width of the alignments testing copies next to the site.

    :returns: One row per insertion with remapped records (:const:`TD_SCHEMA`), ordered by "var_index".
    """
    score_model = get_score_model(score_model)
    gap_limit = score_model.gap(max_gap_len)

    df_insdel = df_insdel.lazy()

    df_rec = (
        df_remap.lazy()
        .select(
            *[pl.col(col).cast(dtype) for col, dtype in INS_LINK_SCHEMA.items()],
            'chrom', 'pos', 'end', 'is_rev', 'qry_pos', 'qry_end',
            (pl.col('filter').list.len() > 0).alias('is_filtered'),
        )
        .collect()
    )

    if df_rec.height == 0:
        return pl.DataFrame([], schema=TD_SCHEMA)

    # Insertions with records
    df_ins = (
        df_insdel
        .filter(pl.col('vartype') == 'INS')
        .select(
            *ins_link_exprs(),
            'chrom', 'pos', 'varlen', 'qry_rev',
            pl.col('seq') if ref_fa_filename is not None else pl.lit(None, dtype=pl.String).alias('seq'),
        )
        .join(df_rec.lazy().select('var_index').unique(), on='var_index', how='semi')
    )

    # Deletions called on the same record that start or end at the insertion site
    df_del = (
        df_insdel
        .filter(pl.col('vartype') == 'DEL')
        .with_columns(ins_link_exprs())
        .select(
            'var_align_index',  # Alignment record the deletion was called on
            'chrom',
            pl.col('pos').alias('_del_pos'),
            pl.col('end').alias('_del_end'),
            pl.col('varlen').alias('_del_len'),
        )
    )

    df_del_adj = (
        pl.concat([
            df_ins.join(df_del, left_on=['var_align_index', 'chrom', 'pos'],
                        right_on=['var_align_index', 'chrom', '_del_pos']),
            df_ins.join(df_del, left_on=['var_align_index', 'chrom', 'pos'],
                        right_on=['var_align_index', 'chrom', '_del_end']),
        ], how='diagonal')
        .group_by('var_index')
        .agg(pl.col('_del_len'))
    )

    df_ins = (
        df_ins
        .join(df_del_adj, on='var_index', how='left')
        .with_columns(pl.col('_del_len').fill_null([]))
        .collect()
    )

    ins_dict = {row['var_index']: row for row in df_ins.iter_rows(named=True)}

    # Test each insertion
    rows = []

    with (
        pysam.FastaFile(str(ref_fa_filename)) if ref_fa_filename is not None else nullcontext()
    ) as ref_fa:
        abut = _AbutTest(ref_fa, score_model, abut_band, gap_limit) if ref_fa is not None else None

        df_rec = df_rec.sort('var_index', 'qry_pos', 'qry_end')

        for var_index, frag_list in df_rec.rows_by_key('var_index', named=True, include_key=True).items():
            ins = ins_dict.get(var_index)

            if ins is None:
                raise ValueError(f'Remapped records do not match an insertion: var_index={var_index}')

            rows.append({
                **{col: frag_list[0][col] for col in INS_LINK_SCHEMA.keys()},
                **_test_td_retry(ins, frag_list, score_model, gap_limit, site_prop, site_max, abut),
            })

    return pl.DataFrame(rows, schema=TD_SCHEMA)


def _test_td_retry(
        ins: dict[str, Any],
        frag_list: list[dict[str, Any]],
        score_model: ScoreModel,
        gap_limit: float,
        site_prop: float,
        site_max: int,
        abut: Optional['_AbutTest'] = None,
) -> dict[str, Any]:
    """Test one insertion, and test it again without stray filtered records if it fails.

    Stray records are filtered records ("is_filtered") on another reference sequence or farther from the site than the
    tolerance (distance to the record's reference interval, 0 if it contains the site).

    :param ins: Insertion (see :func:`_test_td`).
    :param frag_list: Remapped records of the insertion in query order (see :func:`_test_td`, and "is_filtered").
    :param score_model: Score model.
    :param gap_limit: Minimum gap score sum.
    :param site_prop: Tolerance as a proportion of the insertion length.
    :param site_max: Maximum tolerance.
    :param abut: Abutting copy test, or None to skip it.

    :returns: :const:`TD_SCHEMA` columns except the insertion key.
    """
    result = _test_td(ins, frag_list, score_model, gap_limit, site_prop, site_max, abut)

    if result['td_status'] == TD_STATUS_TD:
        return result

    site = ins['pos']
    tol = min(site_prop * ins['varlen'], site_max)

    keep_list = [
        frag for frag in frag_list
        if not (
            frag['is_filtered'] and (
                frag['chrom'] != ins['chrom'] or max(frag['pos'] - site, site - frag['end'], 0) > tol
            )
        )
    ]

    if 0 < len(keep_list) < len(frag_list):
        result_keep = _test_td(ins, keep_list, score_model, gap_limit, site_prop, site_max, abut)

        if result_keep['td_status'] == TD_STATUS_TD:
            result_keep['n_frag'] = len(frag_list)
            result_keep['n_drop'] = len(frag_list) - len(keep_list)
            return result_keep

    return result


def _test_td(
        ins: dict[str, Any],
        frag_list: list[dict[str, Any]],
        score_model: ScoreModel,
        gap_limit: float,
        site_prop: float,
        site_max: int,
        abut: Optional['_AbutTest'] = None,
) -> dict[str, Any]:
    """Test one insertion.

    :param ins: Insertion ("chrom", "pos", "varlen", "qry_rev", "var_qry_pos", "var_qry_end", "seq" (reference
        orientation, may be null), and "_del_len", a list of adjacent deletion lengths).
    :param frag_list: Remapped records of the insertion in query order ("chrom", "pos", "end", "is_rev", "qry_pos",
        "qry_end").
    :param score_model: Score model.
    :param gap_limit: Minimum gap score sum.
    :param site_prop: Tolerance as a proportion of the insertion length.
    :param site_max: Maximum tolerance.
    :param abut: Abutting copy test for one fragment containing the site, or None to skip it.

    :returns: :const:`TD_SCHEMA` columns except the insertion key.
    """
    site = ins['pos']
    tol = min(site_prop * ins['varlen'], site_max)

    gap_x = max(frag_list[0]['qry_pos'] - ins['var_qry_pos'], 0)
    gap_y = max(ins['var_qry_end'] - frag_list[-1]['qry_end'], 0)
    gap_d = sum(ins['_del_len'])

    flank_score = (
        score_model.gap(gap_x) + score_model.gap(gap_y) + sum(score_model.gap(d) for d in ins['_del_len'])
    )

    is_rev_set = {frag['is_rev'] for frag in frag_list}

    result = {
        'td_status': None,
        'n_frag': len(frag_list),
        'n_drop': 0,
        'is_inv': (is_rev_set.pop() != ins['qry_rev']) if len(is_rev_set) == 1 else None,
        'site_dist': None,
        'gap_x': gap_x,
        'gap_y': gap_y,
        'gap_d': gap_d,
        'gap_zq': None,
        'gap_zr': None,
        'flank_score': flank_score,
        'frag_score': None,
        'dup_diff': None,
        'copy_score': None,
        'abut_score': None,
        'dup': None,
    }

    def fail(status: str) -> dict[str, Any]:
        result['td_status'] = status
        return result

    if any(frag['chrom'] != ins['chrom'] for frag in frag_list):
        return fail(TD_STATUS_CHROM)

    if len(frag_list) > 2:
        return fail(TD_STATUS_N_FRAG)

    if len(frag_list) == 1:
        frag = frag_list[0]

        # Distance to the nearest end. A copy containing the site must have an end within site_max of it.
        is_contained = frag['pos'] < site < frag['end']
        result['site_dist'] = min(abs(frag['pos'] - site), abs(frag['end'] - site))

        if result['site_dist'] <= (site_max if is_contained else tol):
            dup_pos, dup_end = frag['pos'], frag['end']

        elif is_contained and abut is not None and ins['seq'] is not None:
            # A tandem repeat copy: a copy starting or ending at the site matches as well
            abut_region, result['copy_score'], result['abut_score'] = abut(ins, frag, result['is_inv'])

            if abut_region is None:
                return fail(TD_STATUS_SITE)

            dup_pos, dup_end = abut_region

        else:
            return fail(TD_STATUS_SITE)

    else:
        if result['is_inv'] is None:
            return fail(TD_STATUS_ORIENT)

        # A is first and B second in anchor orientation (query order is reversed on a reverse-complemented record)
        frag_a, frag_b = frag_list[::-1] if ins['qry_rev'] else frag_list

        if not (frag_b['pos'] < frag_a['pos'] and frag_b['end'] < frag_a['end']):
            return fail(TD_STATUS_ORDER)

        junction_pos, junction_end = sorted((frag_b['end'], frag_a['pos']))

        result['site_dist'] = max(junction_pos - site, site - junction_end, 0)
        result['gap_zq'] = max(frag_list[1]['qry_pos'] - frag_list[0]['qry_end'], 0)
        result['gap_zr'] = abs(frag_a['pos'] - frag_b['end'])
        result['frag_score'] = score_model.gap(result['gap_zq']) + score_model.gap(result['gap_zr'])

        if result['site_dist'] > tol:
            return fail(TD_STATUS_SITE)

        dup_pos, dup_end = frag_b['pos'], frag_a['end']

    if gap_d > tol:
        return fail(TD_STATUS_DEL)

    if flank_score < gap_limit:
        return fail(TD_STATUS_FLANK_GAP)

    if result['frag_score'] is not None and result['frag_score'] < gap_limit:
        return fail(TD_STATUS_FRAG_GAP)

    result['dup_diff'] = (dup_end - dup_pos) - sum(frag['qry_end'] - frag['qry_pos'] for frag in frag_list)

    if abs(result['dup_diff']) > tol:
        return fail(TD_STATUS_DUP_LEN)

    result['td_status'] = TD_STATUS_TD
    result['dup'] = [{
        'chrom': ins['chrom'], 'pos': dup_pos, 'end': dup_end, 'is_rev': result['is_inv'], 'is_tandem': True,
    }]

    return result


class _AbutTest:
    """Test whether an inserted sequence matches a reference copy starting or ending at its insertion site.

    :param ref_fa: Reference FASTA.
    :param score_model: Alignment score model (affine).
    :param band: Alignment band width beyond the length difference of the sequences.
    :param gap_limit: An abutting copy may score lower than the remapped copy by at most this much (negative).
    """

    def __init__(self, ref_fa: pysam.FastaFile, score_model: ScoreModel, band: int, gap_limit: float) -> None:
        """Create a test."""
        self.ref_fa = ref_fa
        self.aligner = PAVAligner(score_model, mode=AlignMode.GLOBAL, band=band)
        self.gap_limit = gap_limit
        self.chrom_len = dict(zip(ref_fa.references, ref_fa.lengths))

    def __call__(
            self,
            ins: dict[str, Any],
            frag: dict[str, Any],
            is_inv: bool,
    ) -> tuple[Optional[tuple[int, int]], float, float]:
        """Test an insertion and its remapped copy containing the insertion site.

        :param ins: Insertion ("chrom", "pos", and "seq" in reference orientation).
        :param frag: Remapped record ("pos" and "end").
        :param is_inv: True if the copy is inverted relative to the insertion.

        :returns: A tuple of the abutting copy (pos, end), or None if no abutting copy matches as well, the score of the
            inserted sequence aligned to the record's interval, and the best abutting copy score.
        """
        chrom, site = ins['chrom'], ins['pos']
        seq = rev_compl(ins['seq']) if is_inv else ins['seq']
        copy_len = frag['end'] - frag['pos']

        copy_score = self.aligner.score(seq, self.ref_fa.fetch(chrom, frag['pos'], frag['end']))

        # Starting at the site first, so it is used if tied
        abut_list = [
            (self.aligner.score(seq, self.ref_fa.fetch(chrom, pos, end)), pos, end)
            for pos, end in (
                (site, min(site + copy_len, self.chrom_len[chrom])),
                (max(site - copy_len, 0), site),
            )
        ]

        abut_score, abut_pos, abut_end = max(abut_list, key=lambda abut: abut[0])

        if abut_score >= copy_score + self.gap_limit:
            return (abut_pos, abut_end), copy_score, abut_score

        return None, copy_score, abut_score


def apply_td(
        df: pl.LazyFrame,
        df_td: pl.DataFrame | pl.LazyFrame,
) -> pl.LazyFrame:
    """Annotate tandem duplications on intra-alignment insertions.

    Insertions with a TD in `df_td` get the duplicated region in "dup" and the subtype of the region
    (:func:`pav3.call.expr.ins_dup_subtype_expr`: "DUP:TANDEM", or "DUP:TANDEM:INV" if inverted). Other variants are
    unchanged ("varsubtype" and "dup" are added as null columns if missing).

    :param df: Intra-alignment INS/DEL table.
    :param df_td: Tandem duplication test results (:const:`TD_SCHEMA`).

    :returns: `df` with "varsubtype" and "dup".
    """
    col_list = df.collect_schema().names()

    for col in ('varsubtype', 'dup'):
        if col not in col_list:
            df = df.with_columns(pl.lit(None).cast(schema.VARIANT[col]).alias(col))
            col_list.append(col)

    df_td = (
        df_td.lazy()
        .filter(pl.col('td_status') == TD_STATUS_TD)
        .select(
            'var_index',
            pl.col('dup').list.first().struct.field('chrom').alias('chrom'),  # TD regions are on the insertion's chrom
            pl.col('dup'),
        )
        .select(
            'var_index',
            ins_dup_subtype_expr().alias('_td_varsubtype'),
            pl.col('dup').alias('_td_dup'),
        )
    )

    return (
        df
        .join(df_td, on='var_index', how='left', maintain_order='left')
        .with_columns(
            pl.coalesce('_td_varsubtype', 'varsubtype').alias('varsubtype'),
            pl.coalesce('_td_dup', 'dup').alias('dup'),
        )
        .select(col_list)
    )
