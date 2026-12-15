"""Alignment finishing: merge fragmented alignment records and extend records into unaligned sequence.

Aligners may break one alignment into several colinear records where the query diverges from the reference (e.g.
minimap2 with "-x asm5" drops out of an alignment at a cluster of mismatches or a moderately-sized indel), and they may
stop a record short of sequence that aligns next to it (e.g. a high-copy repeat at the edge of the record with no
unique seeds). Variants in the gaps between fragments are then missed by the intra-alignment callers and pushed to the
large variant caller (:mod:`pav3.lgsv`), which may call them as complex variants, and unaligned sequence at record
edges becomes part of the large variants.

Alignment finishing completes alignment records in two passes:

* First pass (:func:`merge_alignments`): Find chains of colinear records (adjacent on the query, same reference
  sequence and orientation, short gaps), fill the gap between each pair by aligning the query and reference sequence
  between them, and replace the chain with one merged record.
* Second pass: Map unaligned query sequence to the reference (:func:`pav3.align.remap.map_unaligned`), extend records
  into the unaligned sequence that remains (:func:`extend_alignments`), repeating both on sequence the extensions
  changed (:func:`map_and_extend`), and merge mapped and extended records into colinear neighboring records
  (:func:`merge_remapped`).

For each junction between two records:

#. Using the query-trimmed records (no query bases in more than one record) to locate the junction, each record is cut
   back by a flank (``flank`` bases on the reference and query) to a point inside a match ("=") operation.
#. The query and reference between the two cut points are aligned end to end (:class:`pav3.aligner.PAVAligner` in
   global mode) with the PAV alignment score model, so the fill starts and ends exactly at the cut points.
#. If the fill does not start and end with a match, the flank is doubled and the fill is retried (up to
   ``flank_retry`` times). This keeps variants near the original record ends away from the cut points so they are
   placed by the aligner with full context.
#. The fill is rejected if the alignment score drops along the fill by more than ``zdrop`` beyond what a gap
   explains (the minimap2 Z-drop test, see :func:`zdrop_score`), if it contains an adjacent insertion and deletion
   both at least ``cpx_len`` bases, or if it is too large to align. Rejected gaps contain sequence that does not align
   colinearly (e.g. a deletion with an unrelated or inverted insertion) and are left to the large variant caller.
#. Accepted fills are spliced between the two cut records (``left[:cut] + fill + right[cut:]``).

With more than one thread, fills are aligned in parallel before merging, each between the two source records of its
junction. Merging then runs in query order and reuses them. A fill is aligned again only if its cut points moved because
the record before it in the chain was already merged (a cut reaching back into the previous fill), so the result is the
same for any number of threads.

In the second pass, unaligned query sequence between records is mapped to the whole reference first, so sequence with
a confident placement is placed there instead of being aligned to a paralog next to a neighboring record. Records,
including mapped records, are then extended into the unaligned sequence that remains (:func:`extend_alignments`): each
record is cut back from the unaligned sequence by a flank, and the query from the cut is aligned to the reference next
to the record by an extension alignment that ends where it scores best and is truncated where the Z-drop test fails.
This aligns sequence that does not map, such as a repeat at the edge of a record. Sequence an extension leaves
unaligned is mapped again (the rest of a segment that was not mapped because of the repeat), and records mapped from it
are extended, until no unaligned sequence changes (:func:`map_and_extend`). Records from mapping and extension that are
colinear with a neighboring record are merged into it the same way as in the first pass (:func:`merge_remapped`). A
junction rejected in the first pass (e.g. by the Z-drop test over a long, divergent gap) whose sequence maps back
between its two records is then filled by two shorter fills on either side of the mapped record instead of leaving the
mapped record as a segment between them.

Merged and extended records are built from the untrimmed records (trim-none), so trimming is re-run on the finished
table to produce consistent trimmed tables. Merged and extended records are re-scored and get new alignment indexes
numbered after the highest index in the input table, so an alignment index identifies one record across the input
(pre-merge) and finished tables. A merge table describes each candidate junction and record extension
(:const:`MERGE_TABLE_SCHEMA`), and a filled-loci table (:func:`get_filled_loci`) gives the reference and query
coordinates of each merged or extended record that were aligned by finishing instead of the original records.
"""

__all__ = [
    'DEFAULT_FLANK_RETRY',
    'DEFAULT_BAND',
    'DEFAULT_CPX_LEN',
    'DEFAULT_EXTEND_BAND',
    'DEFAULT_EXTEND_XDROP',
    'MERGE_TABLE_SCHEMA',
    'FILLED_LOCI_SCHEMA',
    'find_merge_pairs',
    'merge_alignments',
    'extend_alignments',
    'map_and_extend',
    'merge_remapped',
    'get_filled_loci',
    'is_extension_expr',
    'zdrop_score',
]

import itertools
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from collections.abc import Callable, Collection
from typing import Any, Optional

from agglovar.align import op
from agglovar.align.score import ScoreModel
import numpy as np
import polars as pl
import pysam

from .. import const, schema
from ..seq import rev_compl
from ..aligner import AlignMode, AlignResult, AlignSizeError, PAVAligner
from ..aligner.seed import AlignSeed
from ..params import get_score_model
from .lcmodel import LCAlignModel
from .remap import UNALIGNED_SEGMENT_SCHEMA, UNALIGNED_STATUS_SCHEMA, get_unaligned_segments, map_unaligned
from .tables import add_records, finalize_records, next_align_index
from .trim import trim_alignments_qry

DEFAULT_FLANK_RETRY: int = 2
"""Number of times the flank is doubled when the fill does not start and end with a match."""

DEFAULT_BAND: int = 200
"""Fill alignment band width beyond the difference in reference and query fill lengths."""

DEFAULT_CPX_LEN: int = 50
"""Reject a fill with an adjacent insertion and deletion both at least this long."""

DEFAULT_EXTEND_BAND: int = 100
"""Extension alignment band width (diagonals on either side of the diagonal through the cut point)."""

DEFAULT_EXTEND_XDROP: float = 400.0
"""Stop filling an extension alignment after a query base where every alignment scores this much below the best score
so far (PAV score model). This limits the work done past the end of an extension; extensions end where the Z-drop test
stops them (:func:`extend_alignments`)."""

_RECORD_STATUS: tuple[str, ...] = ('MERGED', 'EXTENDED')
"""Merge table statuses of records that produced an alignment record (merged junctions and extensions)."""

MERGE_TABLE_SCHEMA: dict[str, pl.DataType] = {
    'qry_id': schema.ALIGN['qry_id'],
    'index_l': schema.ALIGN['align_index'],
    'index_r': schema.ALIGN['align_index'],
    'chrom': schema.ALIGN['chrom'],
    'is_rev': pl.Boolean,
    'gap_ref': pl.Int64,
    'gap_qry': pl.Int64,
    'status': pl.String,
    'align_index': schema.ALIGN['align_index'],
    'fill_pos': pl.Int64,
    'fill_end': pl.Int64,
    'fill_qry_pos': pl.Int64,
    'fill_qry_end': pl.Int64,
    'flank': pl.Int32,
    'seam_match': pl.Boolean,
    'fill_score': pl.Float32,
    'fill_eq': pl.Int64,
    'fill_x': pl.Int64,
    'fill_ins': pl.Int64,
    'fill_del': pl.Int64,
    'fill_zdrop': pl.Float32,
    'seam_shift': pl.Int64,
    'flank_up': schema.ALIGN['align_index'],
    'merge_pass': pl.Int8,
}
"""Merge table schema. One record per candidate junction between two query-trimmed records and one record per record
end extended into unaligned query sequence (extension records, :func:`extend_alignments`).

Extension records have one record: "index_l" if the record is left of the unaligned sequence on the query (the
extension adds query bases after the record), or "index_r" if it is right of it, and the other is null (see
:func:`is_extension_expr`). The "fill" fields describe the extension alignment.

Fields:

* qry_id: Query sequence.
* index_l, index_r: Alignment indexes of the pre-merge records on the left and right of the junction (query order).
* chrom: Reference sequence.
* is_rev: Orientation of both records.
* gap_ref, gap_qry: Reference and query gaps between the query-trimmed records (negative reference gap is an overlap).
  For extension records, the reference gap is null, and the query gap is the length of the unaligned sequence.
* status: "MERGED" if the gap was filled, otherwise the reason it was not ("ZDROP", "CPX", "SIZE", "NO_CUT"). For
  extension records, "EXTENDED" if the record was extended, otherwise "SHORT" (the extension adds fewer query bases
  than the minimum), "LCALIGN" (the low-confidence alignment model flags the extended record, so it is not extended),
  or "NO_CUT".
* align_index: Alignment index of the merged record both records of the junction are part of (null if they are not
  in one record), or of the extended record. Set for a junction the first pass did not merge (status is not "MERGED")
  if the second pass joined its records through a mapped record (:func:`merge_remapped`).
* fill_pos, fill_end: Reference coordinates of the fill alignment (null if no fill was attempted). For extension
  records, the extension alignment, which starts at the cut point in the record.
* fill_qry_pos, fill_qry_end: Query coordinates of the fill alignment (original query orientation).
* flank: Flank size of the final fill attempt.
* seam_match: True if the fill starts and ends with a match. For extension records, true if the extension alignment
  starts with a match at the cut point.
* fill_score: Score of the fill alignment.
* fill_eq, fill_x, fill_ins, fill_del: Matched, mismatched, inserted, and deleted bases in the fill alignment.
* fill_zdrop: Z-drop score of the fill alignment (:func:`zdrop_score`). For extension records, the Z-drop score of the
  extension alignment scanned from the cut point outward, which is the score used to truncate it.
* seam_shift: Number of bases a gap at the start of the fill was shifted left across the seam (left-alignment).
* flank_up: Alignment index of the pre-merge record upstream of the fill on the query (null if no fill was
  attempted). This is "index_l" unless a flank retry cut back past "index_l" into the fill of the previous junction of
  the chain, then it is the record before that fill. For extension records, "index_l".
* merge_pass: Alignment finishing pass: 1 for junctions between aligner records, 2 for record extensions
  (:func:`extend_alignments`) and junctions with a record mapped from unaligned query sequence
  (:func:`merge_remapped`). Indexes in a second-pass row ("index_l", "index_r", "flank_up") are records of the table
  after the first pass (merged records) and, for junctions with mapped records, after extension and mapping (extended
  or mapped records), which may not be in the pre-merge table.
"""

FILLED_LOCI_SCHEMA: dict[str, pl.DataType] = {
    'chrom': schema.ALIGN['chrom'],
    'pos': schema.ALIGN['pos'],
    'end': schema.ALIGN['end'],
    'qry_id': schema.ALIGN['qry_id'],
    'qry_pos': schema.ALIGN['qry_pos'],
    'qry_end': schema.ALIGN['qry_end'],
    'align_index': schema.ALIGN['align_index'],
    'flank_align_index': pl.Struct({'up': schema.ALIGN['align_index'], 'dn': schema.ALIGN['align_index']}),
    'merge_pass': pl.Int8,
}
"""Filled-loci table schema. One record per filled junction in a merged alignment record and per extension of an
extended alignment record (alignment finishing).

Each record is a region of a merged or extended alignment record whose alignment operations came from the fill or
extension alignment instead of the original (pre-merge) records. Variants called from operations outside filled loci
are the same variants called from the original records.

A variant called from a merged or extended record ("align_index" in the variant's "align_source") is in a filled locus
if its query interval overlaps the locus query interval (``qry_pos < locus.qry_end and qry_end > locus.qry_pos``).
Deletions have a 1 bp query interval anchored on the query base after the deletion, so use the deletion breakpoint
instead (``locus.qry_pos <= qry_pos <= locus.qry_end``). Filled loci always end next to a matched base of the original
records (except the outer end of an extension, which is past the original record), so a variant called from the
original records never touches a locus boundary.

Fields:

* chrom, pos, end: Reference region aligned by the fill.
* qry_id, qry_pos, qry_end: Query region aligned by the fill (original query orientation).
* align_index: Alignment index of the merged or extended record containing the filled locus.
* flank_align_index: Alignment indexes of the pre-merge records flanking the filled locus, upstream ("up", lower
  query coordinates) and downstream ("dn", higher query coordinates). For a locus filled in the second pass, these are
  records of the table after the first pass and mapping (see "merge_pass" in :const:`MERGE_TABLE_SCHEMA`). An
  extension has one flanking record, the record it extends, and the other is null.
* merge_pass: Alignment finishing pass that filled the locus (1 or 2).

The region includes the flanks each original record was cut back by and any shift of a gap left across the seam with
the upstream record on the reference (see "seam_shift" in :const:`MERGE_TABLE_SCHEMA`).
"""


@dataclass
class _WorkRecord:
    """An alignment record in alignment orientation (reference order) for merging.

    Query coordinates ("qa") are in the orientation of the alignment: the original query coordinates for forward
    alignments and ``qry_len - pos`` for reverse alignments, so both reference and query coordinates increase along the
    alignment operations.
    """

    chrom: str
    qry_id: str
    is_rev: bool
    qry_len: int
    pos: int
    end: int
    qa_pos: int
    qa_end: int
    op_arr: np.ndarray  # No clipping
    lim_lo: tuple[int, int]  # (ref, qa) start of the query-trimmed lowest record
    lim_hi: tuple[int, int]  # (ref, qa) end of the query-trimmed highest record
    src_rows: list[dict[str, Any]] = field(default_factory=list)

    @property
    def is_merged(self) -> bool:
        """True if this record was merged from more than one source record."""
        return len(self.src_rows) > 1

    def orient(self, pos: int, end: int) -> tuple[int, int]:
        """Convert query coordinates between forward and alignment orientation (the conversion is its own inverse).

        :param pos: Start.
        :param end: End.

        :returns: A tuple of the start and end in the other orientation.
        """
        if self.is_rev:
            return self.qry_len - end, self.qry_len - pos

        return pos, end

    def fetch_qry(self, qry_fa: pysam.FastaFile, qa_pos: int, qa_end: int) -> str:
        """Get query sequence in alignment orientation.

        :param qry_fa: Query FASTA.
        :param qa_pos: Start (alignment orientation).
        :param qa_end: End (alignment orientation).

        :returns: Query sequence, reverse complemented for a reverse alignment.
        """
        seq = qry_fa.fetch(self.qry_id, *self.orient(qa_pos, qa_end))

        return rev_compl(seq) if self.is_rev else seq


def find_merge_pairs(
        df_qry: pl.DataFrame,
        max_gap: int = const.DEFAULT_ALIGN_MERGE_MAX_GAP,
) -> pl.DataFrame:
    """Find adjacent query-trimmed records that are candidates for merging.

    Candidates are records adjacent on the query (no query-trimmed record between them) that are both unfiltered,
    aligned to the same reference sequence in the same orientation, colinear (reference order agrees with query order
    and orientation), and separated by gaps of at most ``max_gap`` on the query and reference (reference overlaps of
    up to ``max_gap`` are allowed).

    :param df_qry: Query-trimmed alignment table.
    :param max_gap: Maximum gap.

    :returns: A table of candidate pairs with columns "qry_id", "index_l", "index_r" (alignment indexes in query
        order), "chrom", "is_rev", "gap_ref", and "gap_qry".
    """
    next_cols = ['chrom', 'pos', 'end', 'qry_pos', 'is_rev', 'align_index', 'filter']

    return (
        df_qry
        .lazy()
        .select('qry_id', 'qry_pos', 'qry_end', *[col for col in next_cols if col != 'qry_pos'])
        .sort('qry_id', 'qry_pos', 'qry_end')
        .with_columns(
            pl.col(col).shift(-1).over('qry_id').alias(f'{col}_n') for col in next_cols
        )
        .filter(pl.col('align_index_n').is_not_null())
        .with_columns(
            gap_qry=pl.col('qry_pos_n') - pl.col('qry_end'),
            gap_ref=(
                pl.when(pl.col('is_rev'))
                .then(pl.col('pos') - pl.col('end_n'))
                .otherwise(pl.col('pos_n') - pl.col('end'))
            ),
            colinear=(
                pl.when(pl.col('is_rev'))
                .then(pl.col('pos_n') < pl.col('pos'))
                .otherwise(pl.col('pos_n') > pl.col('pos'))
            ),
        )
        .filter(
            (pl.col('chrom') == pl.col('chrom_n'))
            & (pl.col('is_rev') == pl.col('is_rev_n'))
            & pl.col('colinear')
            & (pl.col('filter').list.len() == 0)
            & (pl.col('filter_n').list.len() == 0)
            & pl.col('gap_qry').is_between(0, max_gap)
            & pl.col('gap_ref').is_between(-max_gap, max_gap)
        )
        .select(
            'qry_id',
            pl.col('align_index').alias('index_l'),
            pl.col('align_index_n').alias('index_r'),
            'chrom', 'is_rev', 'gap_ref', 'gap_qry',
        )
        .collect()
    )


def merge_alignments(
        df_none: pl.DataFrame,
        df_qry: pl.DataFrame,
        ref_fa_filename: str,
        qry_fa_filename: str,
        df_qry_fai: pl.DataFrame,
        score_model: Optional[ScoreModel | str] = None,
        lc_model: Optional[LCAlignModel] = None,
        max_gap: int = const.DEFAULT_ALIGN_MERGE_MAX_GAP,
        flank: int = const.DEFAULT_ALIGN_MERGE_FLANK,
        flank_retry: int = DEFAULT_FLANK_RETRY,
        band: Optional[int] = DEFAULT_BAND,
        cpx_len: int = DEFAULT_CPX_LEN,
        zdrop: Optional[float] = const.DEFAULT_ALIGN_MERGE_ZDROP,
        zdrop_score_model: Optional[ScoreModel | str] = const.DEFAULT_ALIGN_MERGE_ZDROP_MODEL,
        n_threads: int = 1,
        pair_index: Optional[Collection[int]] = None,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Merge chains of fragmented colinear alignment records.

    :param df_none: Untrimmed alignment table.
    :param df_qry: Query-trimmed alignment table built from ``df_none``. Used to locate junctions between records.
    :param ref_fa_filename: Reference FASTA filename.
    :param qry_fa_filename: Query FASTA filename.
    :param df_qry_fai: Query FAI table ("qry_id" and "len" columns).
    :param score_model: Alignment score model for fills and features.
    :param lc_model: Low-confidence alignment model applied to merged records. If None, merged records are not
        tested.
    :param max_gap: Maximum gap between records to merge.
    :param flank: Initial number of bases each record is cut back from a junction.
    :param flank_retry: Number of times to double the flank if a fill does not start and end with a match.
    :param band: Fill alignment band width beyond the length difference of the fill sequences, or None for no band.
    :param cpx_len: Reject fills with an adjacent insertion and deletion both at least this long.
    :param zdrop: Reject fills with a Z-drop score greater than this value (:func:`zdrop_score`). If None or 0, the
        Z-drop test is not applied.
    :param zdrop_score_model: Score model for the Z-drop test.
    :param n_threads: Threads for aligning fills.
    :param pair_index: If not None, only junctions with at least one record in this collection of alignment indexes
        are merged.

    :returns: A tuple of the untrimmed alignment table with merged records replacing their source records and the
        merge table (:const:`MERGE_TABLE_SCHEMA`). Merged records are re-scored, and their alignment indexes are
        numbered from one more than the highest alignment index in ``df_none``.
    """
    score_model = get_score_model(score_model)

    aligner = PAVAligner(score_model, mode=AlignMode.GLOBAL, band=band)

    if flank < 1:
        raise ValueError(f'Flank must be positive: {flank}')

    if flank_retry < 0:
        raise ValueError(f'Flank retry must not be negative: {flank_retry}')

    zdrop_score_model = get_score_model(zdrop_score_model)

    if not zdrop:
        zdrop = None

    df_pair = find_merge_pairs(df_qry, max_gap=max_gap)

    if pair_index is not None:
        pair_index = list(pair_index)

        df_pair = df_pair.filter(pl.col('index_l').is_in(pair_index) | pl.col('index_r').is_in(pair_index))

    if df_pair.height == 0:
        return df_none, pl.DataFrame([], schema=MERGE_TABLE_SCHEMA)

    qry_len = dict(df_qry_fai.select('qry_id', 'len').rows())

    pair_indexes = set(df_pair['index_l']) | set(df_pair['index_r'])

    qry_rows = {
        row['align_index']: row
        for row in (
            df_qry
            .filter(pl.col('align_index').is_in(list(pair_indexes)))
            .select('align_index', 'pos', 'end', 'qry_pos', 'qry_end')
            .iter_rows(named=True)
        )
    }

    # Source records (not modified by merging)
    src_recs = {
        row['align_index']: _work_record(row, qry_rows[row['align_index']], qry_len[row['qry_id']])
        for row in df_none.filter(pl.col('align_index').is_in(list(pair_indexes))).iter_rows(named=True)
    }

    del qry_rows

    pair_list = list(df_pair.iter_rows(named=True))

    # Align fills in parallel, largest gaps first
    if n_threads > 1:
        fills = _prefill(
            [
                (src_recs[pair['index_r']], src_recs[pair['index_l']]) if pair['is_rev']
                else (src_recs[pair['index_l']], src_recs[pair['index_r']])
                for pair in sorted(pair_list, key=lambda pair: -(pair['gap_qry'] + max(pair['gap_ref'], 0)))
            ],
            ref_fa_filename, qry_fa_filename, aligner, flank, flank_retry, zdrop_score_model, n_threads,
        )
    else:
        fills = None

    merge_records: list[dict[str, Any]] = []
    merged_list: list[_WorkRecord] = []

    with pysam.FastaFile(ref_fa_filename) as ref_fa, pysam.FastaFile(qry_fa_filename) as qry_fa:

        # Process chains: consecutive pairs sharing records, in query order
        cur: Optional[_WorkRecord] = None
        cur_index = None

        for pair in pair_list:
            if cur is None or cur_index != pair['index_l']:
                if cur is not None and cur.is_merged:
                    merged_list.append(cur)

                cur = src_recs[pair['index_l']]

            nxt = src_recs[pair['index_r']]

            rec_a, rec_b = (nxt, cur) if pair['is_rev'] else (cur, nxt)

            merged, merge_rec = _merge_pair(
                rec_a, rec_b, ref_fa, qry_fa, aligner, flank, flank_retry, cpx_len, zdrop, zdrop_score_model, fills
            )

            if merge_rec.get('fill_qry_pos') is not None:
                # Upstream end of the fill on the query (a seam shift moves it upstream on forward records)
                fill_up_pos = merge_rec['fill_qry_pos'] - (
                    0 if pair['is_rev'] else (merge_rec.get('seam_shift') or 0)
                )

                merge_rec['flank_up'] = _flank_up(cur, fill_up_pos, pair['index_l'])

            merge_records.append({**pair, **merge_rec, 'merge_pass': 1})

            if merged is not None:
                cur = merged
            else:
                if cur.is_merged:
                    merged_list.append(cur)

                cur = nxt

            cur_index = pair['index_r']

        if cur is not None and cur.is_merged:
            merged_list.append(cur)

    df_merged, src_to_merged = _replace_records(
        df_none, merged_list, df_qry_fai, score_model, lc_model, const.ALIGNMENT_SOURCE_MERGE
    )

    df_merge = pl.DataFrame(merge_records, schema=MERGE_TABLE_SCHEMA)

    if src_to_merged:
        df_merge = df_merge.with_columns(
            pl.when(pl.col('status') == 'MERGED')
            .then(
                pl.col('index_r').replace_strict(
                    src_to_merged, default=None, return_dtype=schema.ALIGN['align_index']
                )
            )
            .otherwise(None)
            .alias('align_index')
        )

    return df_merged, df_merge


def extend_alignments(
        df_none: pl.DataFrame,
        df_merge: pl.DataFrame,
        ref_fa_filename: str,
        qry_fa_filename: str,
        df_qry_fai: pl.DataFrame,
        score_model: Optional[ScoreModel | str] = None,
        lc_model: Optional[LCAlignModel] = None,
        min_len: int = const.DEFAULT_REMAP_MIN_LEN,
        flank: int = const.DEFAULT_ALIGN_MERGE_FLANK,
        zdrop: Optional[float] = const.DEFAULT_ALIGN_MERGE_ZDROP,
        zdrop_score_model: Optional[ScoreModel | str] = const.DEFAULT_ALIGN_MERGE_ZDROP_MODEL,
        band: int = DEFAULT_EXTEND_BAND,
        xdrop: Optional[float] = DEFAULT_EXTEND_XDROP,
        cpx_len: int = DEFAULT_CPX_LEN,
        extend_index: Optional[Collection[int]] = None,
        n_threads: int = 1,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Extend alignment records into adjacent unaligned query sequence (second finishing pass).

    Aligners may stop an alignment record short of sequence that aligns next to it, for example a high-copy repeat (e.g.
    a mobile element) at the edge of the record that has no unique seeds. These bases are left unaligned between
    records, and mapping them elsewhere (:func:`pav3.align.remap.map_unaligned`) skips repeats or places them
    arbitrarily. In the second pass, records are extended after mapping (:func:`map_and_extend`), so they extend into
    sequence that did not map.

    Unaligned segments are query bases outside every record of the untrimmed table, between two records adjacent on the
    query, and at least ``min_len`` bases (:func:`pav3.align.remap.get_unaligned_segments`). Each unfiltered record
    bordering a segment is extended into it:

    #. The record is cut back by ``flank`` aligned bases from the segment to a point inside a match operation, as for
       merging.
    #. The query from the cut through the segment is aligned to the reference from the cut away from the record (the
       query length plus the band) by an extension alignment (:class:`pav3.aligner.PAVAligner` in extension mode,
       banded by ``band`` diagonals), which starts at the cut and ends where it scores best. The query and reference
       end before their first unknown base ("N") from the cut, so extensions do not align an assembly gap to a
       reference gap. Extensions at the low reference end of a record are aligned on the reversed sequences, then
       aligned again in the original orientation so gaps are placed leftmost (kept if it passes the tests below).
    #. The extension is truncated at its highest score before the first point where its Z-drop score
       (:func:`zdrop_score`) exceeds ``zdrop``, so it does not continue through sequence that does not align. It is
       also truncated before an adjacent insertion and deletion both at least ``cpx_len`` bases, which a fill would
       reject as complex (status "CPX" in :func:`merge_alignments`), ending at the last match before them.
    #. The extension is spliced to the record if it adds at least ``min_len`` query bases to it.

    Both records bordering a segment are extended independently and may align the same query bases. Query trimming
    resolves these redundancies like any others. A record bordering segments at both ends is extended at both ends.

    Extended records are re-scored, tested by the low-confidence alignment model, and get "alignment_source"
    :const:`pav3.const.ALIGNMENT_SOURCE_EXTEND` and new alignment indexes numbered after the highest index in
    ``df_none``. They keep the MAPQ, flags, and filters of the record they extend. If the low-confidence alignment
    model flags an extended record, the extensions are not applied (status "LCALIGN") and the record is kept as it was,
    so extending never filters a record.

    Each attempted extension is added to the merge table with ``merge_pass`` 2 (see :const:`MERGE_TABLE_SCHEMA`), and
    merge table records of merged records that were extended point to the extended record ("align_index").

    :param df_none: Untrimmed alignment table.
    :param df_merge: Merge table (:const:`MERGE_TABLE_SCHEMA`).
    :param ref_fa_filename: Reference FASTA filename.
    :param qry_fa_filename: Query FASTA filename.
    :param df_qry_fai: Query FAI table ("qry_id" and "len" columns).
    :param score_model: Alignment score model for extensions and features.
    :param lc_model: Low-confidence alignment model applied to extended records. If None, extended records are not
        tested.
    :param min_len: Minimum length of unaligned segments and of extensions (query bases added to a record).
    :param flank: Number of aligned bases each record is cut back from the segment.
    :param zdrop: Truncate extensions where the Z-drop score exceeds this value. If None or 0, extensions are not
        truncated.
    :param zdrop_score_model: Score model for the Z-drop test.
    :param band: Extension alignment band width.
    :param xdrop: Extension alignment X-drop (see :const:`DEFAULT_EXTEND_XDROP`), or None to align the full segment.
    :param cpx_len: Stop extensions before an adjacent insertion and deletion both at least this long.
    :param extend_index: Alignment indexes of the records to extend, or None for all records.
    :param n_threads: Threads for extending records.

    :returns: A tuple of the untrimmed alignment table with extended records replacing the records they extend and the
        merge table with extension records added.
    """
    score_model = get_score_model(score_model)
    zdrop_score_model = get_score_model(zdrop_score_model)

    if flank < 1:
        raise ValueError(f'Flank must be positive: {flank}')

    if min_len < 1:
        raise ValueError(f'Minimum length must be positive: {min_len}')

    if not zdrop:
        zdrop = None

    aligner = PAVAligner(score_model, mode=AlignMode.EXTEND, band=band)

    df_end = _extension_ends(df_none, min_len)

    if extend_index is not None:
        df_end = df_end.filter(pl.col('align_index').is_in(list(extend_index)))

    if df_end.height == 0:
        return df_none, df_merge

    qry_len = dict(df_qry_fai.select('qry_id', 'len').rows())

    ends: dict[int, list[dict[str, Any]]] = {}

    for end in df_end.iter_rows(named=True):
        ends.setdefault(end['align_index'], []).append(end)

    def extend(row: dict[str, Any], ref_fa: pysam.FastaFile, qry_fa: pysam.FastaFile) -> tuple:
        return _extend_record(
            row, ends[row['align_index']], qry_len[row['qry_id']], ref_fa, qry_fa, aligner, min_len, flank, zdrop,
            zdrop_score_model, xdrop, cpx_len,
        )

    results = _map_fasta_threads(
        extend,
        df_none.filter(pl.col('align_index').is_in(list(ends.keys()))).rows(named=True),
        ref_fa_filename, qry_fa_filename, n_threads,
    )

    df_none, src_to_ext = _replace_records(
        df_none, [rec for rec, _ in results if rec is not None], df_qry_fai, score_model, lc_model,
        const.ALIGNMENT_SOURCE_EXTEND, drop_lc=True,
    )

    # Extension rows point from their source record to the extended record. Extensions of records the low-confidence
    # alignment model flags after extending are not applied (no extended record).
    ext_index = pl.col('align_index').replace_strict(
        src_to_ext, default=None, return_dtype=MERGE_TABLE_SCHEMA['align_index']
    )

    df_ext_merge = pl.DataFrame(
        [merge_rec for _, merge_recs in results for merge_rec in merge_recs], schema=MERGE_TABLE_SCHEMA
    ).with_columns(
        status=pl.when(pl.col('status') == 'EXTENDED', ext_index.is_null()).then(pl.lit('LCALIGN')).otherwise('status'),
        align_index=ext_index,
    )

    # Merged rows point to the merged record, which may have been extended
    return df_none, pl.concat([df_merge.with_columns(_follow_index(src_to_ext)), df_ext_merge], how='vertical')


def map_and_extend(
        df_none: pl.DataFrame,
        df_merge: pl.DataFrame,
        ref_fa_filename: str,
        qry_fa_filename: str,
        df_qry_fai: pl.DataFrame,
        align_seed: Optional[AlignSeed],
        extend: bool = True,
        score_model: Optional[ScoreModel | str] = None,
        lc_model: Optional[LCAlignModel] = None,
        min_len: int = const.DEFAULT_REMAP_MIN_LEN,
        min_mapq: int = const.DEFAULT_MIN_MAPQ,
        max_len: int = const.DEFAULT_REMAP_MAX_LEN,
        max_rep_prop: float = const.DEFAULT_REMAP_MAX_REP_PROP,
        **kwargs: Any,
) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    """Map unaligned query sequence and extend records into the unaligned sequence that remains (second finishing pass).

    Mapping and extension alternate in rounds until no unaligned sequence changes:

    #. Map unaligned segments (:func:`pav3.align.remap.map_unaligned`). The first round maps all segments, and later
       rounds map segments the extensions of the previous round changed (e.g. the rest of a segment that was not mapped
       because a repeat at its edge made it repetitive).
    #. Extend records into the unaligned segments that remain (:func:`extend_alignments`). The first round extends all
       records, including mapped records, and later rounds extend records mapped in that round. Other records were
       already extended into a segment at least as long, and an extension into a shorter segment does not reach
       further.

    Mapping first places sequence with a confident placement elsewhere in the reference before an extension can align
    it to a paralog next to a neighboring record. Segments a mapping leaves unaligned (sequence the aligner did not
    align or aligned below the minimum MAPQ) are mapped again only if an extension changes them. Rounds end when a
    round maps no records. A segment is mapped again only after an extension changed it, and each extension aligns at
    least ``min_len`` unaligned query bases, so the rounds end.

    :param df_none: Untrimmed alignment table after the first pass.
    :param df_merge: Merge table (:const:`MERGE_TABLE_SCHEMA`).
    :param ref_fa_filename: Reference FASTA filename.
    :param qry_fa_filename: Query FASTA filename.
    :param df_qry_fai: Query FAI table ("qry_id" and "len" columns).
    :param align_seed: Seed object for mapping (:func:`pav3.align.remap.get_remap_seed`), or None to extend records
        without mapping.
    :param extend: Extend records. If False, unaligned sequence is mapped once.
    :param score_model: Alignment score model.
    :param lc_model: Low-confidence alignment model, or None to skip it.
    :param min_len: Minimum length of unaligned segments (mapping and extension) and of extensions.
    :param min_mapq: Mapped alignments below this MAPQ are not added.
    :param max_len: Do not map segments longer than this.
    :param max_rep_prop: Do not map segments if this proportion of minimizers or more is repetitive.
    :param kwargs: Additional parameters for :func:`extend_alignments` (e.g. "flank", "zdrop", "n_threads").

    :returns: A tuple of the untrimmed alignment table with mapped and extended records, the merge table with extension
        records added, and a table of mapped segments (:const:`pav3.align.remap.UNALIGNED_STATUS_SCHEMA`) with the round
        each was mapped in ("round", first round is 1).
    """
    score_model = get_score_model(score_model)

    seg_list = [pl.DataFrame([], schema=UNALIGNED_STATUS_SCHEMA | {'round': pl.Int32})]
    df_seen = pl.DataFrame([], schema=UNALIGNED_SEGMENT_SCHEMA)  # Segments after the last mapping
    extend_index = None  # Records to extend (None for all records)

    for round_n in itertools.count(1):
        index_pre = set(df_none['align_index'])

        # Map segments not seen after the last mapping
        if align_seed is not None:
            df_seg = get_unaligned_segments(df_none, min_len=min_len).join(
                df_seen, on=list(UNALIGNED_SEGMENT_SCHEMA), how='anti', maintain_order='left'
            )

            if df_seg.height > 0:
                df_none, df_seg = map_unaligned(
                    df_none=df_none,
                    qry_fa_filename=qry_fa_filename,
                    df_qry_fai=df_qry_fai,
                    align_seed=align_seed,
                    score_model=score_model,
                    lc_model=lc_model,
                    min_mapq=min_mapq,
                    min_len=min_len,
                    max_len=max_len,
                    max_rep_prop=max_rep_prop,
                    segments=df_seg,
                )

                seg_list.append(df_seg.with_columns(pl.lit(round_n, pl.Int32).alias('round')))
                df_seen = get_unaligned_segments(df_none, min_len=min_len)

        # Extend all records in the first round, then records mapped in this round
        if round_n > 1:
            extend_index = set(df_none['align_index']) - index_pre

        if not extend or (extend_index is not None and not extend_index):
            break

        df_none, df_merge = extend_alignments(
            df_none=df_none,
            df_merge=df_merge,
            ref_fa_filename=ref_fa_filename,
            qry_fa_filename=qry_fa_filename,
            df_qry_fai=df_qry_fai,
            score_model=score_model,
            lc_model=lc_model,
            min_len=min_len,
            extend_index=extend_index,
            **kwargs,
        )

    return df_none, df_merge, pl.concat(seg_list, how='vertical')


def merge_remapped(
        df_none: pl.DataFrame,
        df_merge: pl.DataFrame,
        df_qry_fai: pl.DataFrame,
        score_model: Optional[ScoreModel | str] = None,
        **kwargs: Any,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Merge extended and mapped records into colinear neighboring records (second merge pass).

    After the first pass, unaligned query sequence is mapped to the reference, and records are extended into the
    unaligned sequence that remains (:func:`map_and_extend`). Where a gap the first pass could not fill maps back
    between its two records (same reference sequence and orientation, colinear), the mapped record splits the gap into
    two shorter junctions that are filled and merged here like any other junction. Extensions shorten gaps the same
    way, and two records extended through the same unaligned sequence leave no gap between them. Only junctions with
    at least one extended or mapped record are tried, junctions between other records were tried in the first pass.

    :param df_none: Untrimmed alignment table after the first pass, including the extended and mapped records
        ("alignment_source" is :const:`pav3.const.ALIGNMENT_SOURCE_EXTEND` or
        :const:`pav3.const.ALIGNMENT_SOURCE_UNALIGNED`).
    :param df_merge: Merge table of the first pass and extensions. Alignment indexes ("align_index") are updated to the
        record both records of a junction are part of after this pass: merged and extended records merged again, and
        junctions the first pass did not merge whose records this pass joined (keeping their first-pass status).
    :param df_qry_fai: Query FAI table ("qry_id" and "len" columns).
    :param score_model: Alignment score model.
    :param kwargs: Additional parameters for :func:`merge_alignments` (except "df_qry" and "pair_index").

    :returns: A tuple of the untrimmed alignment table after the second pass and the merge table of both passes.
    """
    score_model = get_score_model(score_model)

    pair_index = df_none.filter(
        pl.col('alignment_source').is_in([const.ALIGNMENT_SOURCE_UNALIGNED, const.ALIGNMENT_SOURCE_EXTEND])
    )['align_index']

    if pair_index.len() == 0:
        return df_none, df_merge

    df_none, df_merge_2 = merge_alignments(
        df_none=df_none,
        df_qry=trim_alignments_qry(df_none, df_qry_fai, score_model=score_model),
        df_qry_fai=df_qry_fai,
        score_model=score_model,
        pair_index=pair_index,
        **kwargs,
    )

    df_merge_2 = df_merge_2.with_columns(merge_pass=pl.lit(2, MERGE_TABLE_SCHEMA['merge_pass']))

    # First-pass rows point to the record both of their records are now part of: merged records merged again, and
    # junctions the first pass did not merge whose records this pass joined through a mapped record (the row keeps its
    # first-pass status)
    merged_1 = _merged_records(df_merge)
    merged_2 = _merged_records(df_merge_2)

    to_final = {
        index: merged_2[merged_1.get(index, index)]
        for index in set(df_merge['index_l']) | set(df_merge['index_r'])
        if merged_1.get(index, index) in merged_2
    }

    if to_final:
        dtype = MERGE_TABLE_SCHEMA['align_index']

        final_l, final_r = (
            pl.col(col).replace_strict(to_final, default=None, return_dtype=dtype) for col in ('index_l', 'index_r')
        )

        # Rows with a record (merged or extended) follow it into the record it was merged into. Rows without one get the
        # record both of their records are now part of (extension rows have one record, so they never do).
        df_merge = df_merge.with_columns(
            align_index=pl.when(pl.col('align_index').is_not_null())
            .then(_follow_index(merged_2))
            .when(final_l == final_r).then(final_l)
        )

    return df_none, pl.concat([df_merge, df_merge_2.cast(MERGE_TABLE_SCHEMA)], how='vertical')


def _follow_index(new_index: dict[int, int]) -> pl.Expr:
    """Get a merge table "align_index" expression pointing records that were replaced to the records replacing them.

    :param new_index: Alignment indexes of new records keyed by the alignment indexes of the records they replaced.

    :returns: An "align_index" expression.
    """
    return pl.col('align_index').replace_strict(
        new_index, default=pl.col('align_index'), return_dtype=MERGE_TABLE_SCHEMA['align_index']
    )


def _merged_records(df_merge: pl.DataFrame) -> dict[int, int]:
    """Get the record each record of a merged junction or extension is part of.

    :param df_merge: Merge table.

    :returns: A dict of alignment indexes of merged and extended records ("align_index" of "MERGED" and "EXTENDED"
        rows) keyed by the alignment indexes of their records ("index_l" and "index_r").
    """
    df_merged = df_merge.filter(pl.col('status').is_in(_RECORD_STATUS))

    return {
        index: align_index
        for col in ('index_l', 'index_r')
        for index, align_index in zip(df_merged[col], df_merged['align_index'])
        if index is not None
    }


def get_filled_loci(df_merge: pl.DataFrame) -> pl.DataFrame:
    """Get the loci of merged and extended alignment records aligned by alignment finishing.

    :param df_merge: Merge table (:const:`MERGE_TABLE_SCHEMA`).

    :returns: A table of filled loci (:const:`FILLED_LOCI_SCHEMA`), one record per merged junction or extension.
    """
    shift = pl.col('seam_shift')

    return (
        df_merge
        .lazy()
        .filter(pl.col('status').is_in(_RECORD_STATUS))
        .select(
            'chrom',
            (pl.col('fill_pos') - shift).alias('pos'),
            pl.col('fill_end').alias('end'),
            'qry_id',
            (
                pl.when(pl.col('is_rev'))
                .then(pl.col('fill_qry_pos'))
                .otherwise(pl.col('fill_qry_pos') - shift)
                .alias('qry_pos')
            ),
            (
                pl.when(pl.col('is_rev'))
                .then(pl.col('fill_qry_end') + shift)
                .otherwise(pl.col('fill_qry_end'))
                .alias('qry_end')
            ),
            'align_index',
            pl.struct(
                pl.col('flank_up').alias('up'),
                pl.col('index_r').alias('dn'),
            ).alias('flank_align_index'),
            'merge_pass',
        )
        .cast(FILLED_LOCI_SCHEMA)
        .sort('chrom', 'pos', 'end', 'qry_id', 'qry_pos')
        .collect()
    )


def is_extension_expr() -> pl.Expr:
    """Get an expression that is True for extension records of a merge table (:func:`extend_alignments`).

    :returns: True for merge table records with one record ("index_l" or "index_r" is null).
    """
    return pl.col('index_l').is_null() | pl.col('index_r').is_null()


def _replace_records(
        df_none: pl.DataFrame,
        recs: list[_WorkRecord],
        df_qry_fai: pl.DataFrame,
        score_model: ScoreModel,
        lc_model: Optional[LCAlignModel],
        alignment_source: int,
        drop_lc: bool = False,
) -> tuple[pl.DataFrame, dict[int, int]]:
    """Replace the source records of merged or extended records in an alignment table.

    New records are re-scored, tested by the low-confidence alignment model, and get new alignment indexes numbered
    after the highest index in ``df_none``.

    :param df_none: Untrimmed alignment table.
    :param recs: Merged or extended records.
    :param df_qry_fai: Query FAI table ("qry_id" and "len" columns).
    :param score_model: Alignment score model.
    :param lc_model: Low-confidence alignment model, or None to skip the test.
    :param alignment_source: Value of the "alignment_source" column of new records.
    :param drop_lc: Keep the source records of new records the low-confidence alignment model flags instead of
        replacing them.

    :returns: A tuple of the alignment table with new records replacing their source records and a dict of new
        alignment indexes keyed by source alignment indexes (only records that replaced their source records).
    """
    next_index = next_align_index(df_none)
    rows = []
    src_to_new: dict[int, int] = {}

    for rec in recs:
        rows.append(_to_row(rec, next_index, alignment_source))
        src_to_new.update({src_row['align_index']: next_index for src_row in rec.src_rows})
        next_index += 1

    if not rows:
        return df_none, src_to_new

    df_new = finalize_records(
        pl.DataFrame(rows, schema=schema.ALIGN, orient='row'),
        df_qry_fai=df_qry_fai,
        score_model=score_model,
        lc_model=lc_model,
        df_table=df_none,
    )

    if drop_lc:
        df_new = df_new.filter(~pl.col('filter').list.contains('LCALIGN'))
        new_index = set(df_new['align_index'])
        src_to_new = {src: new for src, new in src_to_new.items() if new in new_index}

        if not src_to_new:
            return df_none, src_to_new

    return add_records(df_none.filter(~pl.col('align_index').is_in(list(src_to_new.keys()))), df_new), src_to_new


def _flank_up(rec: _WorkRecord, qry_pos: int, default: int) -> int:
    """Get the pre-merge record upstream of a fill on the query.

    :param rec: Query-upstream record of the junction (may be merged from several records).
    :param qry_pos: Upstream end of the fill on the query (original query coordinates).
    :param default: Alignment index returned if no source record starts upstream of the fill.

    :returns: Alignment index of the source record of `rec` with the highest query start upstream of `qry_pos`.
    """
    rows = [row for row in rec.src_rows if row['qry_pos'] < qry_pos]

    return max(rows, key=lambda row: row['qry_pos'])['align_index'] if rows else default


def _work_record(row: dict[str, Any], row_qry: dict[str, Any], qry_len: int) -> _WorkRecord:
    """Create a working record from an untrimmed record and its query-trimmed coordinates.

    :param row: Untrimmed alignment record.
    :param row_qry: Query-trimmed record coordinates ("pos", "end", "qry_pos", "qry_end").
    :param qry_len: Query sequence length.

    :returns: Working record.
    """
    op_arr = op.row_to_arr(row)

    # Strip clipping at the ends
    while op_arr.shape[0] > 0 and op_arr[0, 0] in op.CLIP_SET:
        op_arr = op_arr[1:]

    while op_arr.shape[0] > 0 and op_arr[-1, 0] in op.CLIP_SET:
        op_arr = op_arr[:-1]

    if row['is_rev']:
        qa_pos, qa_end = qry_len - row['qry_end'], qry_len - row['qry_pos']
        lim_lo = (row_qry['pos'], qry_len - row_qry['qry_end'])
        lim_hi = (row_qry['end'], qry_len - row_qry['qry_pos'])
    else:
        qa_pos, qa_end = row['qry_pos'], row['qry_end']
        lim_lo = (row_qry['pos'], row_qry['qry_pos'])
        lim_hi = (row_qry['end'], row_qry['qry_end'])

    return _WorkRecord(
        chrom=row['chrom'],
        qry_id=row['qry_id'],
        is_rev=row['is_rev'],
        qry_len=qry_len,
        pos=row['pos'],
        end=row['end'],
        qa_pos=qa_pos,
        qa_end=qa_end,
        op_arr=op_arr,
        lim_lo=lim_lo,
        lim_hi=lim_hi,
        src_rows=[row],
    )


def _cut_hi(rec: _WorkRecord, lim_ref: int, lim_qa: int) -> Optional[tuple[int, int, int, int]]:
    """Find the highest cut point at or below the limits inside a match operation, keeping at least one match.

    :param rec: Record.
    :param lim_ref: Maximum reference position of the cut.
    :param lim_qa: Maximum query position (alignment orientation) of the cut.

    :returns: A tuple of (operation index, bases kept in the operation, reference position, query position), or None
        if no cut point is found.
    """
    ref_pos = rec.end
    qa_pos = rec.qa_end

    for index in range(rec.op_arr.shape[0] - 1, -1, -1):
        op_code, op_len = rec.op_arr[index]

        ref_start = ref_pos - (op_len if op_code in (op.EQ, op.X, op.D) else 0)
        qa_start = qa_pos - (op_len if op_code in (op.EQ, op.X, op.I) else 0)

        if op_code == op.EQ:
            keep = min(int(op_len), lim_ref - ref_start, lim_qa - qa_start)

            if keep >= 1:
                return index, keep, ref_start + keep, qa_start + keep

        elif op_code not in (op.X, op.I, op.D):
            return None  # Unsupported operation (e.g. "M"), do not cut through it

        ref_pos, qa_pos = ref_start, qa_start

    return None


def _cut_lo(rec: _WorkRecord, lim_ref: int, lim_qa: int) -> Optional[tuple[int, int, int, int]]:
    """Find the lowest cut point at or above the limits inside a match operation, keeping at least one match.

    :param rec: Record.
    :param lim_ref: Minimum reference position of the cut.
    :param lim_qa: Minimum query position (alignment orientation) of the cut.

    :returns: A tuple of (operation index, bases removed from the operation, reference position, query position), or
        None if no cut point is found.
    """
    ref_pos = rec.pos
    qa_pos = rec.qa_pos

    for index in range(rec.op_arr.shape[0]):
        op_code, op_len = rec.op_arr[index]

        if op_code == op.EQ:
            skip = max(0, lim_ref - ref_pos, lim_qa - qa_pos)

            if skip <= op_len - 1:
                return index, skip, ref_pos + skip, qa_pos + skip

        elif op_code not in (op.X, op.I, op.D):
            return None

        ref_pos += op_len if op_code in (op.EQ, op.X, op.D) else 0
        qa_pos += op_len if op_code in (op.EQ, op.X, op.I) else 0

    return None


def _prefill(
        jobs: list[tuple[_WorkRecord, _WorkRecord]],
        ref_fa_filename: str,
        qry_fa_filename: str,
        aligner: PAVAligner,
        flank: int,
        flank_retry: int,
        zdrop_score_model: ScoreModel,
        n_threads: int,
) -> dict[tuple, AlignResult | AlignSizeError]:
    """Align fills for junctions in parallel.

    Each junction is filled between its two source records with the same cuts and retries as :func:`_merge_pair`.
    Each thread reads sequence with its own FASTA handles (pysam handles are not thread-safe), and the fill alignment
    kernels release the Python global interpreter lock.

    :param jobs: Record pairs (lower and higher reference coordinates) for each junction.
    :param ref_fa_filename: Reference FASTA filename.
    :param qry_fa_filename: Query FASTA filename.
    :param aligner: Aligner (global mode).
    :param flank: Initial flank.
    :param flank_retry: Number of flank doublings.
    :param zdrop_score_model: Score model for the Z-drop test.
    :param n_threads: Number of threads.

    :returns: Fill alignments by fill coordinates (see :func:`_fill_junction`).
    """
    fills: dict[tuple, AlignResult | AlignSizeError] = {}

    def fill(job: tuple[_WorkRecord, _WorkRecord], ref_fa: pysam.FastaFile, qry_fa: pysam.FastaFile) -> None:
        _fill_junction(*job, ref_fa, qry_fa, aligner, flank, flank_retry, zdrop_score_model, fills)

    _map_fasta_threads(fill, jobs, ref_fa_filename, qry_fa_filename, n_threads)

    return fills


def _map_fasta_threads(
        func: Callable[[Any, pysam.FastaFile, pysam.FastaFile], Any],
        jobs: list[Any],
        ref_fa_filename: str,
        qry_fa_filename: str,
        n_threads: int,
) -> list[Any]:
    """Call a function for each job in threads, each thread with its own reference and query FASTA handles.

    pysam handles are not thread-safe, and the alignment kernels release the Python global interpreter lock.

    :param func: Function called with a job and the reference and query FASTA handles.
    :param jobs: Jobs.
    :param ref_fa_filename: Reference FASTA filename.
    :param qry_fa_filename: Query FASTA filename.
    :param n_threads: Number of threads. If 1 or less, jobs run in the calling thread.

    :returns: Results of ``func`` in job order.
    """
    results: list[Any] = [None] * len(jobs)
    job_iter = iter(enumerate(jobs))
    lock = threading.Lock()

    def worker() -> None:
        with pysam.FastaFile(ref_fa_filename) as ref_fa, pysam.FastaFile(qry_fa_filename) as qry_fa:
            while True:
                with lock:
                    item = next(job_iter, None)

                if item is None:
                    return

                results[item[0]] = func(item[1], ref_fa, qry_fa)

    if n_threads <= 1:
        worker()
    else:
        with ThreadPoolExecutor(n_threads) as executor:
            for future in [executor.submit(worker) for _ in range(n_threads)]:
                future.result()

    return results


def _fill_junction(
        rec_a: _WorkRecord,
        rec_b: _WorkRecord,
        ref_fa: pysam.FastaFile,
        qry_fa: pysam.FastaFile,
        aligner: PAVAligner,
        flank: int,
        flank_retry: int,
        zdrop_score_model: ScoreModel,
        fills: Optional[dict[tuple, AlignResult | AlignSizeError]] = None,
) -> tuple[Optional[tuple], dict[str, Any]]:
    """Cut two records back from their junction and align the sequence between the cuts (fill).

    If the fill does not start and end with a match, the flank is doubled and the fill is aligned again (up to
    ``flank_retry`` times). The last fill is used if none starts and ends with a match.

    :param rec_a: Record with the lower reference coordinates.
    :param rec_b: Record with the higher reference coordinates.
    :param ref_fa: Reference FASTA.
    :param qry_fa: Query FASTA.
    :param aligner: Aligner (global mode).
    :param flank: Initial flank.
    :param flank_retry: Number of flank doublings.
    :param zdrop_score_model: Score model for the Z-drop test.
    :param fills: Fill alignments (or alignment size errors) keyed by fill coordinates (chrom, reference start and end,
        qry_id, is_rev, query start and end in alignment orientation). Fills found here are not aligned again, and new
        fills are added. If None, fills are always aligned.

    :returns: A tuple of the fill to use (cut A, cut B, fill operations, and fields for the merge table; None if no
        fill was aligned) and fields for the merge table (status "NO_CUT" or "SIZE" if no fill was aligned, otherwise
        no status).
    """
    merge_rec: dict[str, Any] = {'status': None}

    chosen = None  # (cut_a, cut_b, fill, fields) of the attempt to use

    for attempt in range(flank_retry + 1):
        cur_flank = flank * (2 ** attempt)

        # Cut B first, then A no higher than B's cut
        cut_b = _cut_lo(rec_b, rec_b.lim_lo[0] + cur_flank, rec_b.lim_lo[1] + cur_flank)

        cut_a = None if cut_b is None else _cut_hi(
            rec_a,
            min(rec_a.lim_hi[0] - cur_flank, cut_b[2]),
            min(rec_a.lim_hi[1] - cur_flank, cut_b[3]),
        )

        if cut_a is None:
            if chosen is None:
                merge_rec['status'] = 'NO_CUT'
            break  # Use the previous attempt if there was one

        ref_pos, ref_end = cut_a[2], cut_b[2]
        qa_pos, qa_end = cut_a[3], cut_b[3]

        fill_qry_pos, fill_qry_end = rec_a.orient(qa_pos, qa_end)

        fields = {
            'fill_pos': ref_pos,
            'fill_end': ref_end,
            'fill_qry_pos': fill_qry_pos,
            'fill_qry_end': fill_qry_end,
            'flank': cur_flank,
        }

        fill_key = (rec_a.chrom, ref_pos, ref_end, rec_a.qry_id, rec_a.is_rev, qa_pos, qa_end)
        fill = fills.get(fill_key) if fills is not None else None

        if fill is None:
            ref_seq = ref_fa.fetch(rec_a.chrom, ref_pos, ref_end)
            qry_seq = rec_a.fetch_qry(qry_fa, qa_pos, qa_end)

            if len(ref_seq) != ref_end - ref_pos or len(qry_seq) != qa_end - qa_pos:
                raise ValueError(
                    f'Sequence length mismatch fetching fill sequences: ref={rec_a.chrom}:{ref_pos}-{ref_end}, '
                    f'qry={rec_a.qry_id} (alignment orientation {qa_pos}-{qa_end})'
                )

            try:
                fill = aligner(qry_seq, ref_seq)
            except AlignSizeError as e:
                fill = e

            if fills is not None:
                fills[fill_key] = fill

        if isinstance(fill, AlignSizeError):
            if chosen is None:
                merge_rec.update(fields)
                merge_rec['status'] = 'SIZE'
            break

        fill_ops = fill.op_arr

        fields.update({
            'seam_match': bool(
                fill_ops.shape[0] > 0 and fill_ops[0, 0] == op.EQ and fill_ops[-1, 0] == op.EQ
            ),
            **_fill_fields(fill_ops, fill.score, zdrop_score(fill_ops, zdrop_score_model)),
        })

        chosen = (cut_a, cut_b, fill_ops, fields)

        if fields['seam_match']:
            break

    return chosen, merge_rec


def _merge_pair(
        rec_a: _WorkRecord,
        rec_b: _WorkRecord,
        ref_fa: pysam.FastaFile,
        qry_fa: pysam.FastaFile,
        aligner: PAVAligner,
        flank: int,
        flank_retry: int,
        cpx_len: int,
        zdrop: Optional[float],
        zdrop_score_model: ScoreModel,
        fills: Optional[dict[tuple, AlignResult | AlignSizeError]] = None,
) -> tuple[Optional[_WorkRecord], dict[str, Any]]:
    """Fill the gap between two records and merge them.

    :param rec_a: Record with the lower reference coordinates.
    :param rec_b: Record with the higher reference coordinates.
    :param ref_fa: Reference FASTA.
    :param qry_fa: Query FASTA.
    :param aligner: Aligner (global mode).
    :param flank: Initial flank.
    :param flank_retry: Number of flank doublings.
    :param cpx_len: Minimum insertion and deletion length of an adjacent pair to reject the fill.
    :param zdrop: Maximum Z-drop score, or None to skip the Z-drop test.
    :param zdrop_score_model: Score model for the Z-drop test.
    :param fills: Fill alignments aligned before merging (:func:`_prefill`), or None.

    :returns: A tuple of the merged record (None if not merged) and fields for the merge table.
    """
    chosen, merge_rec = _fill_junction(
        rec_a, rec_b, ref_fa, qry_fa, aligner, flank, flank_retry, zdrop_score_model, fills
    )

    if chosen is None:
        return None, merge_rec

    cut_a, cut_b, fill_ops, fields = chosen
    merge_rec.update(fields)

    if zdrop is not None and merge_rec['fill_zdrop'] > zdrop:
        merge_rec['status'] = 'ZDROP'
        return None, merge_rec

    if _has_cpx_gap(fill_ops, cpx_len):
        merge_rec['status'] = 'CPX'
        return None, merge_rec

    head, merge_rec['seam_shift'] = _splice_hi(rec_a, cut_a, fill_ops, ref_fa, qry_fa)
    op_arr = _merge_adjacent(np.concatenate([head, _splice_lo(rec_b, cut_b)]).astype(np.int64))

    merged = _WorkRecord(
        chrom=rec_a.chrom,
        qry_id=rec_a.qry_id,
        is_rev=rec_a.is_rev,
        qry_len=rec_a.qry_len,
        pos=rec_a.pos,
        end=rec_b.end,
        qa_pos=rec_a.qa_pos,
        qa_end=rec_b.qa_end,
        op_arr=op_arr,
        lim_lo=rec_a.lim_lo,
        lim_hi=rec_b.lim_hi,
        src_rows=rec_a.src_rows + rec_b.src_rows,
    )

    _check_work_record(merged)

    merge_rec['status'] = 'MERGED'

    return merged, merge_rec


def _extension_ends(df_none: pl.DataFrame, min_len: int) -> pl.DataFrame:
    """Get the unfiltered record ends bordering unaligned segments.

    :param df_none: Untrimmed alignment table.
    :param min_len: Minimum segment length.

    :returns: A table with one row per record end: "align_index", "seg_pos" and "seg_end" (segment query coordinates,
        forward orientation), and "is_left" (True if the record is left of the segment on the query).
    """
    df_seg = get_unaligned_segments(df_none, min_len=min_len).select(
        'qry_id', pl.col('qry_pos').alias('seg_pos'), pl.col('qry_end').alias('seg_end')
    )

    df_rec = df_none.filter(pl.col('filter').list.len() == 0).select('qry_id', 'qry_pos', 'qry_end', 'align_index')

    return (
        pl.concat([
            df_rec.join(df_seg, left_on=['qry_id', 'qry_end'], right_on=['qry_id', 'seg_pos'])
            .select('align_index', pl.col('qry_end').alias('seg_pos'), 'seg_end', pl.lit(True).alias('is_left')),
            df_rec.join(df_seg, left_on=['qry_id', 'qry_pos'], right_on=['qry_id', 'seg_end'])
            .select('align_index', 'seg_pos', pl.col('qry_pos').alias('seg_end'), pl.lit(False).alias('is_left')),
        ])
    )


def _extend_record(
        row: dict[str, Any],
        ends: list[dict[str, Any]],
        qry_len: int,
        ref_fa: pysam.FastaFile,
        qry_fa: pysam.FastaFile,
        aligner: PAVAligner,
        min_len: int,
        flank: int,
        zdrop: Optional[float],
        zdrop_score_model: ScoreModel,
        xdrop: Optional[float],
        cpx_len: int,
) -> tuple[Optional[_WorkRecord], list[dict[str, Any]]]:
    """Extend a record into the unaligned segments at its ends, the high reference end first.

    :param row: Alignment record.
    :param ends: Record ends to extend (:func:`_extension_ends`).
    :param qry_len: Query sequence length.
    :param ref_fa: Reference FASTA.
    :param qry_fa: Query FASTA.
    :param aligner: Aligner (extension mode).
    :param min_len: Minimum number of query bases an extension adds to the record.
    :param flank: Number of aligned bases the record is cut back.
    :param zdrop: Z-drop threshold for truncating extensions, or None.
    :param zdrop_score_model: Score model for the Z-drop test.
    :param xdrop: X-drop or None.
    :param cpx_len: Stop extensions before an adjacent insertion and deletion both at least this long.

    :returns: A tuple of the extended record (None if no end was extended) and a merge table record for each end.
    """
    rec = _work_record(row, row, qry_len)
    rec_ext = rec
    merge_records = []

    for end in sorted(ends, key=lambda end: end['is_left'] == rec.is_rev):
        ext, merge_rec = _extend_end(
            rec_ext, rec.orient(end['seg_pos'], end['seg_end']), end['is_left'] != rec.is_rev, ref_fa, qry_fa, aligner,
            min_len, flank, zdrop, zdrop_score_model, xdrop, cpx_len,
        )

        merge_records.append({
            'qry_id': rec.qry_id,
            'index_l': row['align_index'] if end['is_left'] else None,
            'index_r': None if end['is_left'] else row['align_index'],
            'chrom': rec.chrom,
            'is_rev': rec.is_rev,
            'gap_ref': None,
            'gap_qry': end['seg_end'] - end['seg_pos'],
            **merge_rec,
            'align_index': None if ext is None else row['align_index'],
            'flank_up': row['align_index'] if end['is_left'] and 'fill_pos' in merge_rec else None,
            'merge_pass': 2,
        })

        if ext is not None:
            rec_ext = ext

    return (None if rec_ext is rec else rec_ext), merge_records


def _extend_end(
        rec: _WorkRecord,
        seg_qa: tuple[int, int],
        is_high: bool,
        ref_fa: pysam.FastaFile,
        qry_fa: pysam.FastaFile,
        aligner: PAVAligner,
        min_len: int,
        flank: int,
        zdrop: Optional[float],
        zdrop_score_model: ScoreModel,
        xdrop: Optional[float],
        cpx_len: int,
) -> tuple[Optional[_WorkRecord], dict[str, Any]]:
    """Extend one end of a record into an adjacent unaligned segment.

    :param rec: Record.
    :param seg_qa: Segment query coordinates (alignment orientation), adjacent to the end of the record extended.
    :param is_high: Extend the high end of the record (reference and alignment-orientation query end) if True, otherwise
        the low end.
    :param ref_fa: Reference FASTA.
    :param qry_fa: Query FASTA.
    :param aligner: Aligner (extension mode with a band).
    :param min_len: Minimum number of query bases an extension adds to the record.
    :param flank: Number of aligned bases the record is cut back.
    :param zdrop: Z-drop threshold for truncating the extension, or None.
    :param zdrop_score_model: Score model for the Z-drop test.
    :param xdrop: X-drop or None.
    :param cpx_len: Stop the extension before an adjacent insertion and deletion both at least this long.

    :returns: A tuple of the extended record (None if not extended) and fields for the merge table ("status" is
        "EXTENDED", "SHORT" (extension shorter than `min_len`), or "NO_CUT" (no cut point in the record)).
    """
    if is_high:
        cut = _cut_hi(rec, rec.end - flank, rec.qa_end - flank)
    else:
        cut = _cut_lo(rec, rec.pos + flank, rec.qa_pos + flank)

    if cut is None:
        return None, {'status': 'NO_CUT'}

    cut_ref, cut_qa = cut[2], cut[3]
    max_qry = aligner.max_extend_len()
    chrom_len = ref_fa.get_reference_length(rec.chrom)

    # Extensions stop at unknown bases (the aligner matches an N run in the query, e.g. an assembly gap, to one in the
    # reference)
    if is_high:
        qry_seq = _known_prefix(rec.fetch_qry(qry_fa, cut_qa, min(seg_qa[1], cut_qa + max_qry)))
        ref_seq = _known_prefix(
            ref_fa.fetch(rec.chrom, cut_ref, min(chrom_len, cut_ref + len(qry_seq) + aligner.band))
        )
        ext_ops = aligner(qry_seq, ref_seq, xdrop=xdrop).op_arr
    else:
        # Extend on the reversed sequences (anchored at the cut)
        qry_seq = _known_prefix(rec.fetch_qry(qry_fa, max(seg_qa[0], cut_qa - max_qry), cut_qa)[::-1])[::-1]
        ref_seq = _known_prefix(
            ref_fa.fetch(rec.chrom, max(0, cut_ref - len(qry_seq) - aligner.band), cut_ref)[::-1]
        )[::-1]
        ext_ops = aligner(qry_seq[::-1], ref_seq[::-1], xdrop=xdrop).op_arr

    # Truncate where the Z-drop test stops the extension (scanned from the record outward), then before an adjacent
    # insertion and deletion (complex, rejected in fills), ending with a match
    ext_zdrop, n_keep = _zdrop_scan(ext_ops, zdrop_score_model, zdrop)
    ext_ops = ext_ops[:n_keep]

    cpx_index = _cpx_gap_index(ext_ops, cpx_len)

    if cpx_index is not None:
        eq_index = np.flatnonzero(ext_ops[:cpx_index, 0] == op.EQ)
        ext_ops = ext_ops[:(eq_index[-1] + 1 if eq_index.shape[0] > 0 else 0)]
        ext_zdrop = zdrop_score(ext_ops, zdrop_score_model)

    ext_ref, ext_qa = _op_bp(ext_ops)

    if is_high:
        fill_pos, fill_end, fill_qa_pos, fill_qa_end = cut_ref, cut_ref + ext_ref, cut_qa, cut_qa + ext_qa
        added = fill_qa_end - rec.qa_end
    else:
        fill_pos, fill_end, fill_qa_pos, fill_qa_end = cut_ref - ext_ref, cut_ref, cut_qa - ext_qa, cut_qa
        added = rec.qa_pos - fill_qa_pos
        ext_ops = ext_ops[::-1]

        # Align the extension again in the original orientation to place gaps leftmost. The global band includes
        # diagonals the extension could not reach, so the alignment must also pass the extension's Z-drop and complex
        # gap tests (scanned from the cut outward).
        if added >= min_len and np.isin(ext_ops[:, 0], (op.I, op.D)).any():
            try:
                fwd = aligner(
                    qry_seq[len(qry_seq) - ext_qa:], ref_seq[len(ref_seq) - ext_ref:], mode=AlignMode.GLOBAL
                )
            except AlignSizeError:
                pass
            else:
                fwd_ops = fwd.op_arr

                if (
                        fwd_ops.shape[0] > 0 and fwd_ops[0, 0] == op.EQ
                        and fwd.score >= aligner.score_model.score_op_arr(ext_ops)
                        and _cpx_gap_index(fwd_ops, cpx_len) is None
                ):
                    fwd_zdrop, fwd_keep = _zdrop_scan(fwd_ops[::-1], zdrop_score_model, zdrop)

                    if fwd_keep == fwd_ops.shape[0]:
                        ext_ops, ext_zdrop = fwd_ops, fwd_zdrop

    fill_qry_pos, fill_qry_end = rec.orient(fill_qa_pos, fill_qa_end)

    merge_rec: dict[str, Any] = {
        'status': 'SHORT',
        'fill_pos': fill_pos,
        'fill_end': fill_end,
        'fill_qry_pos': fill_qry_pos,
        'fill_qry_end': fill_qry_end,
        'flank': flank,
        'seam_match': bool(ext_ops.shape[0] > 0 and ext_ops[0 if is_high else -1, 0] == op.EQ),
        **_fill_fields(ext_ops, aligner.score_model.score_op_arr(ext_ops), ext_zdrop),
        'seam_shift': 0,
    }

    if added < min_len:
        return None, merge_rec

    if is_high:
        op_arr, merge_rec['seam_shift'] = _splice_hi(rec, cut, ext_ops, ref_fa, qry_fa)
        pos, end, qa_pos, qa_end = rec.pos, fill_end, rec.qa_pos, fill_qa_end
    else:
        op_arr = np.concatenate([ext_ops, _splice_lo(rec, cut)])
        pos, end, qa_pos, qa_end = fill_pos, rec.end, fill_qa_pos, rec.qa_end

    ext = replace(
        rec, pos=pos, end=end, qa_pos=qa_pos, qa_end=qa_end, op_arr=_merge_adjacent(op_arr.astype(np.int64)),
        lim_lo=(pos, qa_pos), lim_hi=(end, qa_end),
    )

    _check_work_record(ext)

    merge_rec['status'] = 'EXTENDED'

    return ext, merge_rec


def _known_prefix(seq: str) -> str:
    """Get a sequence up to its first unknown base ("N" or "n").

    :param seq: Sequence.

    :returns: The sequence before the first unknown base, or the whole sequence if it has none.
    """
    index = seq.upper().find('N')

    return seq if index < 0 else seq[:index]


def _fill_fields(fill_ops: np.ndarray, fill_score: float, fill_zdrop: float) -> dict[str, Any]:
    """Get merge table fields describing a fill or extension alignment.

    :param fill_ops: Alignment operations.
    :param fill_score: Alignment score.
    :param fill_zdrop: Z-drop score.

    :returns: Merge table fields "fill_score", "fill_eq", "fill_x", "fill_ins", "fill_del", and "fill_zdrop".
    """
    return {
        'fill_score': fill_score,
        'fill_eq': int(fill_ops[fill_ops[:, 0] == op.EQ, 1].sum()),
        'fill_x': int(fill_ops[fill_ops[:, 0] == op.X, 1].sum()),
        'fill_ins': int(fill_ops[fill_ops[:, 0] == op.I, 1].sum()),
        'fill_del': int(fill_ops[fill_ops[:, 0] == op.D, 1].sum()),
        'fill_zdrop': fill_zdrop,
    }


def _splice_hi(
        rec: _WorkRecord,
        cut: tuple[int, int, int, int],
        ops: np.ndarray,
        ref_fa: pysam.FastaFile,
        qry_fa: pysam.FastaFile,
) -> tuple[np.ndarray, int]:
    """Join alignment operations to a record at a cut near its high end.

    A gap at the start of ``ops`` is shifted left across the seam into the match operation of the record at the cut
    (:func:`_seam_shift`).

    :param rec: Record.
    :param cut: Cut (:func:`_cut_hi`).
    :param ops: Alignment operations starting at the cut.
    :param ref_fa: Reference FASTA.
    :param qry_fa: Query FASTA.

    :returns: A tuple of the operations of the record up to the cut followed by ``ops`` and the number of bases the gap
        was shifted.
    """
    index, keep, ref_pos, qa_pos = cut

    shift = _seam_shift(ops, keep, ref_pos, qa_pos, rec, ref_fa, qry_fa)

    if shift > 0:
        keep -= shift
        ops = np.concatenate([ops[:1], np.array([[op.EQ, shift]], dtype=np.int64), ops[1:]])

    return np.concatenate([rec.op_arr[:index], np.array([[op.EQ, keep]], dtype=np.int64), ops]), shift


def _splice_lo(rec: _WorkRecord, cut: tuple[int, int, int, int]) -> np.ndarray:
    """Get the alignment operations of a record from a cut near its low end.

    :param rec: Record.
    :param cut: Cut (:func:`_cut_lo`).

    :returns: Alignment operations from the cut.
    """
    index, skip = cut[0], cut[1]

    return np.concatenate([
        np.array([[op.EQ, rec.op_arr[index, 1] - skip]], dtype=np.int64),
        rec.op_arr[index + 1:],
    ])


def _op_bp(op_arr: np.ndarray) -> tuple[int, int]:
    """Get the reference and query bases of alignment operations (match, mismatch, insertion, and deletion only).

    :param op_arr: Alignment operations.

    :returns: A tuple of reference and query bases.
    """
    return (
        int(op_arr[np.isin(op_arr[:, 0], op.CONSUMES_REF_ARR), 1].sum()),
        int(op_arr[np.isin(op_arr[:, 0], op.CONSUMES_QRY_ARR), 1].sum()),
    )


def _seam_shift(
        fill_ops: np.ndarray,
        keep_a: int,
        ref_pos: int,
        qa_pos: int,
        rec: _WorkRecord,
        ref_fa: pysam.FastaFile,
        qry_fa: pysam.FastaFile,
        chunk: int = 1000,
) -> int:
    """Get the number of bases to shift a gap at the start of a fill left across the seam.

    The fill alignment places gaps at their leftmost position within the fill, but a gap at the start of the fill may
    continue to shift left through the match operation ending the left record (e.g. an insertion in a tandem repeat
    extending past the fill). Shifting stops at the first base that does not match the last base of the gap or when
    one base of the match operation is left.

    :param fill_ops: Fill alignment operations.
    :param keep_a: Bases kept in the match operation ending the left record.
    :param ref_pos: Reference position of the seam.
    :param qa_pos: Query position of the seam (alignment orientation).
    :param rec: Left record.
    :param ref_fa: Reference FASTA.
    :param qry_fa: Query FASTA.
    :param chunk: Number of bases to read at a time.

    :returns: Number of bases to shift the gap left.
    """
    if fill_ops.shape[0] == 0 or fill_ops[0, 0] not in (op.I, op.D):
        return 0

    if fill_ops.shape[0] > 1 and fill_ops[1, 0] in (op.I, op.D):
        return 0  # Adjacent gaps, do not shift

    gap_code, gap_len = int(fill_ops[0, 0]), int(fill_ops[0, 1])
    max_shift = keep_a - 1

    if gap_code == op.D:
        def fetch(start: int, end: int) -> str:
            return ref_fa.fetch(rec.chrom, start, end).upper()

        seam = ref_pos
    else:
        def fetch(start: int, end: int) -> str:
            return rec.fetch_qry(qry_fa, start, end).upper()

        seam = qa_pos

    # Compare the base before the gap (seam - 1 - shift) with the last base of the gap (seam + gap_len - 1 - shift)
    shift = 0

    while shift < max_shift:
        n = min(chunk, max_shift - shift)
        seq = fetch(seam - shift - n, seam + gap_len - shift)  # seq[i] is position seam - shift - n + i

        for i in range(n - 1, -1, -1):
            if seq[i] != seq[i + gap_len]:
                return shift

            shift += 1

    return shift


def zdrop_score(op_arr: np.ndarray, score_model: ScoreModel) -> float:
    """Get the largest drop in alignment score along an alignment not explained by gap length (Z-drop score).

    Following the minimap2 Z-drop test, the score is accumulated along the alignment, and at each operation, the drop
    from the highest score seen so far is reduced by the extend penalty of the longest gap piece times the difference
    in diagonals between the two points (``|(ref_i - qry_i) - (ref_max - qry_max)|``). A long gap alone does not
    produce a large Z-drop score, but sequence that does not align (many mismatches or gaps that cancel) does.

    :param op_arr: Alignment operations (match, mismatch, insertion, and deletion only).
    :param score_model: Score model. Must be an affine score model.

    :returns: Z-drop score (0.0 if the score never drops).
    """
    return _zdrop_scan(op_arr, score_model)[0]


def _zdrop_scan(
        op_arr: np.ndarray,
        score_model: ScoreModel,
        zdrop: Optional[float] = None,
) -> tuple[float, int]:
    """Scan an alignment for its Z-drop score (see :func:`zdrop_score`), stopping where it exceeds a threshold.

    :param op_arr: Alignment operations (match, mismatch, insertion, and deletion only).
    :param score_model: Score model. Must be an affine score model.
    :param zdrop: Stop at the first operation where the Z-drop score exceeds this value, or None to scan the whole
        alignment.

    :returns: A tuple of the Z-drop score of the operations kept and the number of operations to keep: all operations if
        the scan did not stop, otherwise the operations up to the highest score before the stop (the alignment truncated
        where the Z-drop test stops it).
    """
    gap_extend = min(abs(gap_ext) for _, gap_ext in score_model.score_affine_gap)

    score = 0.0
    diag = 0
    score_max = 0.0
    diag_max = 0
    drop_max = 0.0
    n_max = 0  # Operations up to the highest score
    drop_n_max = 0.0  # Z-drop score of the operations up to the highest score

    for index, (op_code, op_len) in enumerate(op_arr):
        score += score_model.score_op(int(op_code), int(op_len))

        if op_code == op.D:
            diag += op_len
        elif op_code == op.I:
            diag -= op_len

        drop = score_max - score - gap_extend * abs(diag - diag_max)

        if zdrop is not None and drop > zdrop:
            return float(drop_n_max), n_max

        drop_max = max(drop_max, drop)

        if score > score_max:
            score_max = score
            diag_max = diag
            n_max = index + 1
            drop_n_max = drop_max

    return float(drop_max), int(op_arr.shape[0])


def _has_cpx_gap(op_arr: np.ndarray, cpx_len: int) -> bool:
    """Determine if an alignment has an adjacent insertion and deletion both at least ``cpx_len`` bases.

    Adjacent means no match or mismatch operations between them.

    :param op_arr: Alignment operations.
    :param cpx_len: Minimum length.

    :returns: True if such a pair of gaps is found.
    """
    return _cpx_gap_index(op_arr, cpx_len) is not None


def _cpx_gap_index(op_arr: np.ndarray, cpx_len: int) -> Optional[int]:
    """Find the first adjacent insertion and deletion both at least ``cpx_len`` bases (see :func:`_has_cpx_gap`).

    :param op_arr: Alignment operations.
    :param cpx_len: Minimum length.

    :returns: Index of the first operation of the gaps (after the last match or mismatch before them), or None if
        there are none.
    """
    ins_bp = 0
    del_bp = 0
    gap_index = 0

    for index, (op_code, op_len) in enumerate(op_arr):
        if op_code == op.I:
            ins_bp += op_len
        elif op_code == op.D:
            del_bp += op_len
        else:
            ins_bp = 0
            del_bp = 0
            gap_index = index + 1

        if ins_bp >= cpx_len and del_bp >= cpx_len:
            return gap_index

    return None


def _merge_adjacent(op_arr: np.ndarray) -> np.ndarray:
    """Merge adjacent operations of the same type and remove zero-length operations.

    :param op_arr: Alignment operations.

    :returns: Alignment operations.
    """
    op_arr = op_arr[op_arr[:, 1] > 0]

    if op_arr.shape[0] < 2:
        return op_arr

    is_new = np.concatenate([[True], op_arr[1:, 0] != op_arr[:-1, 0]])
    group = np.cumsum(is_new) - 1

    return np.column_stack([
        op_arr[is_new, 0],
        np.bincount(group, weights=op_arr[:, 1]).astype(op_arr.dtype),
    ])


def _check_work_record(rec: _WorkRecord) -> None:
    """Check that a working record's operations agree with its coordinates.

    :param rec: Record.

    :raises ValueError: If the operations do not agree with the coordinates.
    """
    ref_bp, qry_bp = _op_bp(rec.op_arr)

    if rec.pos + ref_bp != rec.end or rec.qa_pos + qry_bp != rec.qa_end:
        raise ValueError(
            f'Merged record operations do not agree with coordinates: ref={rec.chrom}:{rec.pos}-{rec.end} '
            f'(ops {ref_bp}), qry={rec.qry_id}:{rec.qa_pos}-{rec.qa_end} (alignment orientation, ops {qry_bp})'
        )


def _to_row(
        rec: _WorkRecord,
        align_index: int,
        alignment_source: int = const.ALIGNMENT_SOURCE_MERGE,
) -> dict[str, Any]:
    """Get an alignment record for a merged or extended working record.

    MAPQ is the maximum of the source records. Flags and read group are taken from the highest-scoring source record.

    :param rec: Merged or extended record.
    :param align_index: Alignment index for the record.
    :param alignment_source: Value of the "alignment_source" column.

    :returns: Alignment record (:const:`pav3.schema.ALIGN` fields).
    """
    top_row = max(rec.src_rows, key=lambda row: row.get('score', 0.0) or 0.0)

    qry_pos, qry_end = rec.orient(rec.qa_pos, rec.qa_end)

    return {
        'chrom': rec.chrom,
        'pos': rec.pos,
        'end': rec.end,
        'align_index': align_index,
        'filter': sorted({val for row in rec.src_rows for val in (row['filter'] or [])}),
        'qry_id': rec.qry_id,
        'qry_pos': qry_pos,
        'qry_end': qry_end,
        'qry_order': None,
        'rg': top_row.get('rg'),
        'mapq': max(row['mapq'] for row in rec.src_rows),
        'is_rev': rec.is_rev,
        'flags': top_row.get('flags'),
        'align_ops': op.arr_to_row(op.add_hard_clip(rec.op_arr, qry_pos, qry_end, rec.qry_len, rec.is_rev)),
        'alignment_source': alignment_source,
    }
