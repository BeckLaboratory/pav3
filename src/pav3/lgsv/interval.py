"""Variant anchor intervals.

An anchored interval spans between two anchors and covers segmentns of aligned and unaligned segments.
"""

__all__ = [
    'AnchoredInterval',
    'RemapInsInterval',
    'anchor_contains',
    'get_segment_table',
    'ref_gap_match_prop',
    'gap_sum_score',
    'unaligned_switch_sum_score',
]

from typing import Any, Optional

from agglovar.align import op
from agglovar.align.score import ScoreModel
import Bio.Seq
import polars as pl

from .. import const, schema

from ..align.features import FeatureGenerator
from ..aligner import AlignSizeError
from ..region import Region

from .resources import CallerResources

SEGMENT_TABLE_SCHEMA = {
    'chrom': schema.ALIGN['chrom'],
    'pos': schema.ALIGN['pos'],
    'end': schema.ALIGN['end'],
    'filter': schema.ALIGN['filter'],
    'filter_pass': pl.Boolean,
    'is_anchor': pl.Boolean,
    'is_aligned': pl.Boolean,
    'qry_id': schema.ALIGN['qry_id'],
    'qry_pos': schema.ALIGN['qry_pos'],
    'qry_end': schema.ALIGN['qry_end'],
    'is_rev': schema.ALIGN['is_rev'],
    'len_ref': schema.ALIGN['pos'],
    'len_qry': schema.ALIGN['qry_pos'],
    'gap_ref': schema.ALIGN['pos'],
    'align_index': schema.ALIGN['align_index'],
    'qry_order': schema.ALIGN['qry_order'],
    'seg_index': pl.UInt32,
    'score': FeatureGenerator.all_feature_schema()['score'],
}
"""
Schema for segment tables.

The segment tables traces part of a query sequence through alignments. Segments are bounded by anchors, two confidently-
aligned segments anchoring a potential variant between them. Anchors are not part of a variant call, but they are
included in the segment table as the first and last segments.

All positions are 0-based, half-open intervals (BED-like coordinates).

Columns:
    * chrom: Reference chromosome (null for unaligned segments).
    * pos: Reference start position (null for unaligned segments).
    * end: Reference end position (null for unaligned segments).
    * filter: Alignment filters (null for unaligned segments).
    * filter_pass: True if the alignment passes all filters (if filter is empty, False for unaligned segments).
    * is_anchor: True if the alignment is an anchor.
    * is_aligned: True if the alignment is aligned.
    * qry_id: Assembly sequence ID.
    * qry_pos: Query start position.
    * qry_end: Query end position.
    * is_rev: True if the sequence was reverse-complemented during alignment.
    * anchor_gap: Length of the reference
    * len_ref: Length of the segment on the reference. Negative if anchors overlap (tandem duplication), positive
        if there is a gap between anchors (deletion), and 0 if anchors meet (insertion).
    * len_qry: Length of the segment on the query.
    * gap_ref: Gap length on the reference. Distance between the end of the last aligned segment and this segment. May
        be negative if the alignment went backwards. If the chromosome name of the last aligned segment is different,
        this value is null (undefined). Always 0 for unaligned segments.
    * align_index: Alignment index from the alignment table.
    * qry_order: Query order from the alignment table.
    * seg_index: Segment index. Starts at 0, increments for each segment including unaligned segments.
    * score: Alignment score from the alignment table.
"""


class AnchoredInterval:
    """Interval spanning from one anchoring alignment to another.

    Represents one interval of alignments spanning from one anchor to another. This object is fed into call methods.

    :ivar start_index: Interval start index
    :ivar end_index: Interval end index
    :ivar is_rev: True If both anchors are reverse-complemented and False if both are not (error if they don't match).
    :ivar df_segment: Table describing aligned and unaligned segments between two aligned anchors.
    :ivar region_ref: Reference region between the anchors.
    :ivar region_qry: Query region between the anchors.
    :ivar region_qry_qryref: Query region between the anchors in query-reference-trimmed alignments. Unlike
        `region_qry`, this spans tandem-duplicated bases: reference trimming removes the reference overlap between
        the anchors, which takes the same bases off one anchor's query span and leaves them between the anchors.
    :ivar qryref_spans_outer_dup: True if `region_qry_qryref` spans the bases duplicated at the variant site.
        Reference trimming does not always resolve the overlap between the anchors, and a variant taking its
        query region from the query-reference-trimmed alignments must add the duplicated bases separately when
        this is False.
    :ivar len_ref: Distance between the anchors on the reference. May be a negative number (i.e. Tandem Duplications).
    :ivar len_ref_qryref: Distance between the anchors on the reference in query-reference-trimmed alignments. May be
        negative if reference trimming did not resolve the overlap between the anchors.
    :ivar len_qry: Distance between the anchors on the query.
    :ivar ref_match_prop: Identity of the unaligned query sequence between the anchors realigned to the reference gap
        between them (see :func:`ref_gap_match_prop`), or None if the interval was not tested.
    :ivar qry_matches_ref_gap: True if `ref_match_prop` is at least the "lg_ref_match_prop" parameter. The aligner split
        one contiguous alignment into two records over sequence matching the reference, and the interval describes no
        change.
    :ivar score_gap_sum_aligned: Gap sum score for aligned segments.
    :ivar score_gap_sum_unaligned: Gap sum score for unaligned segments.
    :ivar score_gap_sum: Gap sum score for all segments.
    :ivar score_unaligned_switch_sum: Unaligned switch sum score.
    """

    start_index: int
    end_index: int
    is_rev: bool
    df_segment: pl.DataFrame
    region_ref: Region
    region_qry: Region
    region_qry_qryref: Region
    qryref_spans_outer_dup: bool
    len_ref: int
    len_ref_qryref: int
    len_qry: int
    ref_match_prop: Optional[float]
    qry_matches_ref_gap: bool

    allow_kde_inv: bool = True
    """Inversions may be called from k-mer density (query coordinates are lifted to the reference)."""

    call_source: str = const.CALL_SOURCE_INTER
    """Call source of variants called on the interval ("call_source" column): inter-alignment, between records."""

    def __init__(
            self,
            start_index: int,
            end_index: int,
            df_align: pl.DataFrame,
            df_align_qryref: pl.DataFrame,
            caller_resources: CallerResources
    ) -> None:
        """Initialize interval.

        :parm start_index: Interval start index.
        :parm end_index: Interval end index.
        :parm df_align: DataFrame of alignment records with the 'SCORE' column added.
        :parm caller_resources: Caller resources.
        """
        if end_index <= start_index:
            raise ValueError(f'End index {end_index} must be greater than the start index {start_index}')

        self.start_index = start_index
        self.end_index = end_index

        head_row = df_align.row(start_index, named=True)
        tail_row = df_align.row(end_index, named=True)

        if (
                head_row['is_rev'] != tail_row['is_rev'] or
                head_row['qry_id'] != tail_row['qry_id'] or
                head_row['chrom'] != tail_row['chrom']
        ):
            raise ValueError(
                f'Anchors {start_index} (align_index={head_row["align_index"]}) and '
                f'{end_index} (align_index={tail_row["align_index"]}): '
                f'Non-matching is_rev, qry_id, or chrom'
            )

        # Get segment table
        df_segment = get_segment_table(start_index, end_index, df_align, caller_resources)

        # Get segment table between the anchors in the query-reference-trimmed alignments
        qry_ref_index_list = (
            df_align_qryref
            .with_row_index('_index')
            .filter(
                pl.col('align_index').is_in(
                    df_segment
                    .filter('is_anchor')
                    .select('align_index')
                    .to_series()
                    .to_list()
                )
            )
            .select('_index')
            .to_series()
            .sort()
            .to_list()
        )

        assert len(qry_ref_index_list) == 2, f'Expected 2 elements in qry_ref_index_list: n={qry_ref_index_list}'

        df_segment_qryref = get_segment_table(
            qry_ref_index_list[0], qry_ref_index_list[1], df_align_qryref, caller_resources
        )

        self._init_segments(df_segment, df_segment_qryref, caller_resources)

    def _init_segments(
            self,
            df_segment: pl.DataFrame,
            df_segment_qryref: pl.DataFrame,
            caller_resources: CallerResources,
    ) -> None:
        """Set the interval's regions, lengths, and segment summaries from its segment tables.

        :param df_segment: Segment table between the anchors (query-trimmed alignments), see `get_segment_table`.
        :param df_segment_qryref: Segment table between the same anchors in query-reference-trimmed alignments.
        :param caller_resources: Caller resources.
        """
        self.caller_resources = caller_resources
        self.df_segment = df_segment
        self.df_segment_qryref = df_segment_qryref

        chrom = self.df_segment[0, 'chrom']
        qry_id = self.df_segment[0, 'qry_id']

        self.is_rev = self.df_segment[0, 'is_rev']

        # Get reference region (qry trimmed)
        qry_pos = self.df_segment[0, 'qry_end']
        qry_end = self.df_segment[-1, 'qry_pos']

        if self.is_rev:
            ref_pos = self.df_segment[-1, 'end']
            pos_align_index = self.df_segment[-1, 'align_index']
            ref_end = self.df_segment[0, 'pos']
            end_align_index = self.df_segment[0, 'align_index']
        else:
            ref_pos = self.df_segment[0, 'end']
            pos_align_index = self.df_segment[0, 'align_index']
            ref_end = self.df_segment[-1, 'pos']
            end_align_index = self.df_segment[-1, 'align_index']

        self.len_ref = ref_end - ref_pos

        if ref_pos > ref_end:
            ref_pos, ref_end = ref_end, ref_pos
            pos_align_index, end_align_index = end_align_index, pos_align_index

        if ref_end == ref_pos:  # If Insertion site (ref_end == ref_pos)
            ref_end += 1

        # Get query region
        self.region_ref = Region(
            chrom=chrom,
            pos=ref_pos,
            end=ref_end,
            is_rev=self.is_rev,
            pos_align_index=pos_align_index,
            end_align_index=end_align_index,
        )

        self.region_qry = Region(qry_id, qry_pos, qry_end, self.is_rev)

        self.len_qry = len(self.region_qry)

        # Get query region (ref trimmed)
        if self.is_rev:
            ref_pos_qryref = self.df_segment_qryref[-1, 'end']
            pos_align_index_qryref = self.df_segment_qryref[-1, 'align_index']
            ref_end_qryref = self.df_segment_qryref[0, 'pos']
            end_align_index_qryref = self.df_segment_qryref[0, 'align_index']
        else:
            ref_pos_qryref = self.df_segment_qryref[0, 'end']
            pos_align_index_qryref = self.df_segment_qryref[0, 'align_index']
            ref_end_qryref = self.df_segment_qryref[-1, 'pos']
            end_align_index_qryref = self.df_segment_qryref[-1, 'align_index']

        self.len_ref_qryref = ref_end_qryref - ref_pos_qryref

        if ref_pos_qryref > ref_end_qryref:
            ref_pos_qryref, ref_end_qryref = ref_end_qryref, ref_pos_qryref
            pos_align_index_qryref, end_align_index_qryref = end_align_index_qryref, pos_align_index_qryref

        if ref_end_qryref == ref_pos_qryref:  # If Insertion site (ref_end == ref_pos)
            ref_end_qryref += 1

        self.region_ref_qryref = Region(
            chrom=chrom,
            pos=ref_pos_qryref,
            end=ref_end_qryref,
            is_rev=self.is_rev,
            pos_align_index=pos_align_index_qryref,
            end_align_index=end_align_index_qryref,
        )

        # The alignment indexes are compared as a set. "pos" and "end" are swapped when the anchors overlap on the
        # reference (tandem duplication), and reference trimming removes that overlap, so the two regions may take
        # them in either order while anchoring on the same two alignment records.
        assert (
            self.region_ref_qryref.chrom == self.region_ref.chrom
            and self.region_ref_qryref.is_rev == self.region_ref.is_rev
            and (
                {self.region_ref_qryref.pos_align_index, self.region_ref_qryref.end_align_index}
                == {self.region_ref.pos_align_index, self.region_ref.end_align_index}
            )
        ), (
            f'Interval(start={self.start_index}, end={self.end_index}: '
            f'Chrom, index, or orientation mismatch between reference regions: '
            f'qry-trimmed={self.region_ref}, qry-ref-trimmed={self.region_ref_qryref}'
        )

        self.region_qry_qryref = Region(
            qry_id,
            self.df_segment_qryref[0, 'qry_end'],
            self.df_segment_qryref[-1, 'qry_pos'],
            self.is_rev,
        )

        # Outer DEL/DUP
        self.len_outer_del = max(self.len_ref, 0)
        self.len_outer_dup = max(-self.len_ref, 0)

        # Reference trimming removes the reference overlap between the anchors, which exposes the bases duplicated at
        # the variant site in the query region between them. It does not always resolve the overlap, in which case the
        # query-reference-trimmed region is no wider than the query-trimmed one and the duplicated bases appear in no
        # query region at all.
        self.qryref_spans_outer_dup = (
            len(self.region_qry_qryref) == self.len_qry + self.len_outer_dup
        )

        # Split alignment over sequence matching the reference
        min_match_prop = caller_resources.pav_params.lg_ref_match_prop

        self.ref_match_prop = ref_gap_match_prop(
            region_ref=self.region_ref,
            region_qry=self.region_qry,
            len_ref=self.len_ref,
            len_qry=self.len_qry,
            seg_n_aligned=self.seg_n_aligned,
            min_prop=min_match_prop,
            caller_resources=caller_resources,
        )

        self.qry_matches_ref_gap = self.ref_match_prop is not None and self.ref_match_prop >= min_match_prop

        # Length of segments
        self.seg_len_aligned = sorted(
            self.df_segment
            .filter(
                ~ pl.col('is_anchor'),
                pl.col('is_aligned')
            )['len_qry']
            .to_list(),
            reverse=True
        )

        self.seg_len_unaligned = sorted(
            self.df_segment
            .filter(
                ~ pl.col('is_anchor'),
                ~ pl.col('is_aligned')
            )['len_qry']
            .to_list(),
            reverse=True
        )

        self.seg_len = sorted(self.seg_len_aligned + self.seg_len_unaligned, reverse=True)

        self.seg_len_or_dup = sorted(
            self.seg_len_aligned
            + ([self.len_outer_dup] if self.len_outer_dup > 0 else []),
            reverse=True
        )

        self.seg_len_unaligned_or_outer = sorted(
            self.seg_len_unaligned
            + ([abs(self.len_ref)] if abs(self.len_ref) > 0 else []),
            reverse=True
        )

        # Scores
        # self.score_gap_sum_aligned = gap_sum_score(
        #     df_segment=self.df_segment,
        #     score_model=self.caller_resources.score_model,
        #     mapped=True,
        # )
        #
        # self.score_gap_sum_unaligned = gap_sum_score(
        #     df_segment=self.df_segment,
        #     score_model=self.caller_resources.score_model,
        #     mapped=False,
        # )
        #
        # self.score_gap_sum = self.score_gap_sum_aligned + self.score_gap_sum_unaligned
        #
        # self.score_unaligned_switch_sum = unaligned_switch_sum_score(
        #     df_segment=self.df_segment,
        #     score_model=self.caller_resources.score_model,
        # )

        # Test invariants
        if self.len_qry < 0:
            raise ValueError(f'Qry region length is negative: {self.region_qry}')

        if self.seg_n != self.df_segment.shape[0] - 2:
            raise ValueError(
                f'Segment count mismatch: seg_n={self.seg_n} != segments - 2 ({self.df_segment.shape[0] - 2})'
            )

    @property
    def chrom(self) -> str:
        """Reference chromosome name."""
        return self.region_ref.chrom

    @property
    def qry_id(self) -> str:
        """Assembly sequenc ID."""
        return self.region_qry.chrom

    @property
    def qry_bp(self) -> int:
        """Number of query bases, aligned or unaligned, excluding anchors."""
        return (
            self.df_segment
            .filter(~ pl.col('is_anchor'))
            .select(pl.col('len_qry').sum())
            .item()
        )

    @property
    def qry_aligned_bp(self) -> int:
        """Number of aligned bases excluding anchors."""
        return (
            self.df_segment
            .filter(pl.col('is_aligned') & ~ pl.col('is_anchor'))
            .select(pl.col('len_qry').sum())
            .item()
        )

    @property
    def qry_aligned_bp_pass(self) -> int:
        """Number of aligned bases passing filters and excluding anchors."""
        return (
            self.df_segment
            .filter(pl.col('is_aligned') & ~ pl.col('is_anchor') & pl.col('filter_pass'))
            .select(pl.col('len_qry').sum())
            .item()
        )

    @property
    def qry_aligned_bp_fail(self) -> int:
        """Number of aligned bases failing filters and excluding anchors."""
        return (
            self.df_segment
            .filter(pl.col('is_aligned') & ~ pl.col('is_anchor') & ~ pl.col('filter_pass'))
            .select(pl.col('len_qry').sum())
            .item()
        )

    @property
    def qry_aligned_pass_prop(self):
        """Proportion of the aligned query bases in alignment records passing filters."""
        return (
            self.df_segment
            .filter(pl.col('is_aligned') & ~ pl.col('is_anchor'))
            .select(
                pl.when(pl.col('filter_pass')).then(pl.col('len_qry')).otherwise(0).sum() / pl.col('len_qry').sum()
            )
            .item()
        )

    @property
    def qry_aligned_prop(self) -> float:
        """Proportion of the query bases inside alignments (no anchors)."""
        return self.qry_aligned_bp / self.qry_bp if self.qry_bp > 0 else 0.0

    @property
    def qry_aligned_fail_prop(self) -> float:
        """Get the proportion of the aligned bases failing filters."""
        return self.qry_aligned_bp_fail / self.qry_aligned_bp if self.qry_aligned_bp > 0 else 0.0

    @property
    def seg_n(self) -> int:
        """Number of segments between the anchors."""
        return (
            self.df_segment
            .select((~ pl.col('is_anchor')).sum())
            .item()
        )

    @property
    def seg_n_aligned(self) -> int:
        """Number of segments between the anchors that are aligned."""
        return (
            self.df_segment
            .select((~ pl.col('is_anchor') & pl.col('is_aligned')).sum())
            .item()
        )

    @property
    def all_anchor_pass(self) -> bool:
        """True if all anchors pass filters."""
        return (
            self.df_segment
            .filter(pl.col('is_anchor'))
            .select(pl.col('filter_pass').all())
            .item()
        )

    @property
    def n_anchor(self) -> bool:
        """Number of anchors."""
        return (
            self.df_segment
            .select(pl.col('is_anchor').sum())
            .item()
        )

    @property
    def min_anchor_score(self) -> float:
        """Get the minimum score of both anchors."""
        return (
            self.df_segment
            .filter(pl.col('is_anchor'))
            .select(pl.col('score').min())
            .item()
        )

    def untrimmed_aligned(self) -> pl.DataFrame:
        """Get the untrimmed coordinates of the aligned segments, anchors included.

        :returns: A table with columns "align_index", "pos", "end", "qry_pos", and "qry_end" with one row per aligned
            segment in segment order (query order).
        """
        return (
            self.caller_resources.df_align_none
            .select(['align_index', 'pos', 'end', 'qry_pos', 'qry_end'])
            .join(
                self.df_segment.filter('is_aligned').lazy().select(['align_index']),
                on='align_index',
                how='inner',
                maintain_order='right'
            )
            .collect()
        )

    def __repr__(self) -> str:
        """Return a string representation of the object."""
        return (
            f'{type(self).__name__}('
            f'start_index={self.start_index}, '
            f'end_index={self.end_index}, '
            f'ref={self.region_ref}, query={self.region_qry}, '
            f'seg_n={self.seg_n}, is_rev={self.is_rev})'
        )


class RemapInsInterval(AnchoredInterval):
    """Interval over an intra-alignment insertion whose inserted sequence was mapped to the reference.

    One alignment record anchors both sides: it is split at the insertion site into a left and a right anchor, and the
    records mapped from the inserted sequence (:func:`pav3.align.remap.map_insertions`) are the segments between them.
    Inserted bases not covered by a mapped record are unaligned segments. Deletions adjacent to the insertion on the
    same record are the reference gap between the anchors (an INS/DEL pair), so the interval is the same as an interval
    between two alignment records broken over the insertion and deletion. Both anchors have the record's alignment
    score.

    The anchoring record must contain the inserted and deleted bases in its query-trimmed and query-reference-trimmed
    versions (an insertion trimmed from its record is called on another record).

    "start_index" and "end_index" are -1 (the interval is not part of a chain of alignment records).

    Inversions are called only from an inverted mapped record, not from k-mer density (the query bases of the
    insertion are in an insertion operation of the anchoring record and cannot be lifted to the reference).
    """

    allow_kde_inv = False

    call_source = const.CALL_SOURCE_INTRA
    """Variants called on the interval are intra-alignment variants: the insertion is in one alignment record."""

    def __init__(
            self,
            ref_pos: int,
            ref_end: int,
            qry_pos: int,
            qry_end: int,
            anchor_qry: dict[str, Any],
            anchor_qryref: dict[str, Any],
            anchor_none: dict[str, Any],
            df_seg: pl.DataFrame,
            caller_resources: CallerResources,
    ) -> None:
        """Initialize interval.

        :param ref_pos: Reference position of the left breakpoint (insertion site, or start of an adjacent deletion).
        :param ref_end: Reference position of the right breakpoint (insertion site, or end of an adjacent deletion).
        :param qry_pos: Query start of the inserted bases (forward query coordinates).
        :param qry_end: Query end of the inserted bases.
        :param anchor_qry: The anchoring record (query-trimmed alignment table row).
        :param anchor_qryref: The anchoring record (query-reference-trimmed alignment table row).
        :param anchor_none: The anchoring record (untrimmed alignment table row).
        :param df_seg: Records mapped from the inserted sequence, inside [`qry_pos`, `qry_end`) and not overlapping on
            the query (alignment table columns).

        :raises ValueError: If the breakpoints are not inside the anchoring record.
        """
        if ref_end < ref_pos or qry_end < qry_pos:
            raise ValueError(f'Breakpoints out of order: ref={ref_pos}-{ref_end}, qry={qry_pos}-{qry_end}')

        self.start_index = -1
        self.end_index = -1

        df_seg = df_seg.sort('qry_pos').select(_SEG_COLS)

        if df_seg.height > 0 and (df_seg['qry_pos'].min() < qry_pos or df_seg['qry_end'].max() > qry_end):
            raise ValueError(f'Mapped records are outside the inserted bases ({qry_pos}-{qry_end})')

        def aligned_rows(anchor: dict[str, Any]) -> pl.DataFrame:
            """Anchors split at the breakpoints and the mapped records between them, in query order."""
            head, tail = _split_anchor(anchor, ref_pos, ref_end, qry_pos, qry_end)

            return pl.concat([
                pl.DataFrame([head], schema=df_seg.schema),
                df_seg,
                pl.DataFrame([tail], schema=df_seg.schema),
            ])

        def seg_table(anchor: dict[str, Any]) -> pl.DataFrame:
            df = aligned_rows(anchor)
            return get_segment_table(0, df.height - 1, df, caller_resources)

        # Segment tables copy the coordinates of aligned rows
        self._untrimmed = aligned_rows(anchor_none).select('align_index', 'pos', 'end', 'qry_pos', 'qry_end')

        self._init_segments(seg_table(anchor_qry), seg_table(anchor_qryref), caller_resources)

    def untrimmed_aligned(self) -> pl.DataFrame:
        """Get the untrimmed coordinates of the aligned segments, anchors included.

        The anchors are the untrimmed anchoring record split at the breakpoints. Mapped records are trimmed only
        against each other.

        :returns: See :meth:`AnchoredInterval.untrimmed_aligned`.
        """
        return self._untrimmed


_SEG_COLS = [
    'chrom', 'pos', 'end', 'qry_id', 'qry_pos', 'qry_end', 'filter', 'is_rev', 'align_index', 'qry_order', 'score'
]
"""Alignment table columns of segment table rows."""


def anchor_contains(
        row: dict[str, Any],
        ref_pos: int,
        ref_end: int,
        qry_pos: int,
        qry_end: int,
) -> bool:
    """Determine if breakpoints are inside an alignment record with aligned bases on both sides.

    :param row: Alignment record.
    :param ref_pos: Reference position of the left breakpoint.
    :param ref_end: Reference position of the right breakpoint.
    :param qry_pos: Query start of the inserted bases.
    :param qry_end: Query end of the inserted bases.

    :returns: True if the record can be split at the breakpoints into two anchors (:func:`_split_anchor`).
    """
    return row['pos'] < ref_pos and ref_end < row['end'] and row['qry_pos'] < qry_pos and qry_end < row['qry_end']


def _split_anchor(
        row: dict[str, Any],
        ref_pos: int,
        ref_end: int,
        qry_pos: int,
        qry_end: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Split an alignment record at an insertion (and adjacent deletion) into the anchors on each side.

    :param row: Alignment record.
    :param ref_pos: Reference position of the left breakpoint.
    :param ref_end: Reference position of the right breakpoint.
    :param qry_pos: Query start of the inserted bases.
    :param qry_end: Query end of the inserted bases.

    :returns: The anchors in query order (head, tail), with the record's other columns (score included) unchanged.

    :raises ValueError: If a breakpoint is not inside the record.
    """
    if not anchor_contains(row, ref_pos, ref_end, qry_pos, qry_end):
        raise ValueError(
            f'Breakpoints (ref={ref_pos}-{ref_end}, qry={qry_pos}-{qry_end}) are not inside alignment record '
            f'{row["align_index"]} (ref={row["pos"]}-{row["end"]}, qry={row["qry_pos"]}-{row["qry_end"]})'
        )

    row = {col: row[col] for col in _SEG_COLS}

    if row['is_rev']:
        # Query order is reverse reference order: the query head aligns right of the breakpoints
        return (
            {**row, 'pos': ref_end, 'qry_end': qry_pos},
            {**row, 'end': ref_pos, 'qry_pos': qry_end},
        )

    return (
        {**row, 'end': ref_pos, 'qry_end': qry_pos},
        {**row, 'pos': ref_end, 'qry_pos': qry_end},
    )


def get_segment_table(
        start_index: int,
        end_index: int,
        df_align: pl.DataFrame,
        caller_resources: CallerResources
) -> pl.DataFrame:
    """Get a segment table from an interval.

    Generates a table of segments across between two alignment records, which may or may not be anchors for variant
    detection. In the case that the alignment records are not anchors, the table is not fully well-formed, but contains
    enough information to score a transition across alignment records.

    :param start_index: Index of the left-most aligned segment in query coordinate order.
    :param end_index: Index of the right-most aligned segment in query coordinate order.
    :param df_align: Table of trimmed alignments.
    :param caller_resources: Caller resources.

    :returns: A segment table with aligned and unaligned segments from `start_index` to `end_index` (inclusive).
    """
    score_model = caller_resources.score_model

    # Create templated and untemplated insertions for each aligned segment and transition.
    # Save row_l outside the loop, row_r may be transformed inside the loop and should be preserved for the next round
    # as row_r.
    index_l = start_index
    row_l = df_align.row(index_l, named=True)

    index_r = index_l + 1

    segment_list = []  # List of query segments broken by template switches and untemplated insertions

    head_row = df_align.row(start_index, named=True)
    tail_row = df_align.row(end_index, named=True)

    is_rev = head_row['is_rev']
    qry_id = head_row['qry_id']

    # Add head anchor
    segment_list.append(
        {
            col: head_row[col] for col in _SEG_COLS
        } | {
            'is_anchor': True,
            'is_aligned': True,
            'len_ref': head_row['end'] - head_row['pos'],
            'len_qry': head_row['qry_end'] - head_row['qry_pos'],
            'gap_ref': 0
        }
    )

    # Traverse alignment records setting segments
    while index_r <= end_index:

        # Get right row
        row_r = df_align.row(index_r, named=True)

        if row_r['qry_id'] != qry_id:
            raise ValueError(
                f'Query ID in alignment record {row_r["align_index"]} ("{row_r["qry_id"]}") '
                f'does not match the query ID for this interval "{qry_id}"'
            )

        # Get query and reference positions
        gap_qry_pos = row_l['qry_end']
        gap_qry_end = row_r['qry_pos']

        if is_rev:  # Get rows in reference order
            row_l_ref = row_r
            row_r_ref = row_l
        else:
            row_l_ref = row_l
            row_r_ref = row_r

        gap_ref_pos = row_l_ref['end']
        gap_ref_end = row_r_ref['pos']

        gap_len_qry = gap_qry_end - gap_qry_pos
        gap_len_ref = gap_ref_end - gap_ref_pos if (row_l_ref['chrom'] == row_r_ref['chrom']) else None

        if gap_len_qry < 0:
            raise ValueError(f'Negative query gap between alignment records {index_l} and {index_r}: {gap_len_qry}')

        if gap_len_qry > 0:
            # Add gap between template switches as an untemplated insertion
            segment_list.append(
                {
                    'chrom': None, 'pos': None, 'end': None,
                    'filter': None,
                    'is_anchor': False,
                    'is_aligned': False,
                    'qry_id': qry_id, 'qry_pos': gap_qry_pos, 'qry_end': gap_qry_end,
                    'is_rev': None,
                    'len_ref': 0,
                    'len_qry': gap_len_qry,
                    'gap_ref': 0,
                    'align_index': None,
                    'qry_order': None,
                    'score': score_model.gap(gap_len_qry),
                }
            )

        # Add templated segment
        if index_r != end_index:
            segment_list.append(
                {
                    col: row_r[col] for col in _SEG_COLS
                } | {
                    'is_anchor': False,
                    'is_aligned': True,
                    'len_ref': row_r['end'] - row_r['pos'],
                    'len_qry': row_r['qry_end'] - row_r['qry_pos'],
                    'gap_ref': gap_len_ref
                }
            )

        # Next aligned segment
        index_l = index_r
        index_r = index_l + 1

        row_l = row_r

    # Add tail anchor
    segment_list.append(
        {
            col: tail_row[col] for col in _SEG_COLS
        } | {
            'is_anchor': True,
            'is_aligned': True,
            'len_ref': tail_row['end'] - tail_row['pos'],
            'len_qry': tail_row['qry_end'] - tail_row['qry_pos'],
            'gap_ref': 0
        }
    )

    # Concat segments, order by query.
    # Set complex reference position start/end by the anchoring alignment records.
    return (
        pl.from_dicts(segment_list, schema_overrides=SEGMENT_TABLE_SCHEMA)
        .lazy()
        .with_row_index('seg_index')
        .with_columns(
            (pl.col('filter').list.len() == 0).alias('filter_pass').cast(SEGMENT_TABLE_SCHEMA['filter_pass']),
        )
        .cast(SEGMENT_TABLE_SCHEMA)
        .select(
            list(SEGMENT_TABLE_SCHEMA.keys())
        )
        .collect()
    )


def ref_gap_match_prop(
        region_ref: Region,
        region_qry: Region,
        len_ref: int,
        len_qry: int,
        seg_n_aligned: int,
        min_prop: float,
        caller_resources: CallerResources,
) -> Optional[float]:
    """Get the identity of the unaligned query sequence between two anchors realigned to the reference gap.

    Aligners sometimes split one contiguous alignment into two collinear records leaving a gap on the reference and the
    query with the same or nearly the same sequence in both. Calling a variant over the gap produces a false complex
    variant (DEL + unaligned query) that differs from the reference by a few bases or not at all.

    Only intervals with a gap on both the reference and the query, no aligned segments between the anchors (aligned
    segments carry structure a realignment of the gap does not see, such as an inverted or templated segment), and gap
    lengths within `min_prop` of each other (length of the shorter is at least `min_prop` times the longer) are tested.
    Gaps differing in length by more are a variant without further testing.

    The query sequence is aligned end to end to the reference gap (:class:`pav3.aligner.PAVAligner` in global mode,
    banded, with the caller resources' gap aligner), and the identity is the number of matched bases over the number of
    alignment columns (matched, mismatched, inserted, and deleted bases), case-insensitive. If the alignment is too
    large for the aligner, the interval is not tested. If `min_prop` is 1.0 or greater, sequences are compared for an
    exact match instead (case-insensitive), returning 1.0 for a match and 0.0 otherwise.

    :param region_ref: Reference region between the anchors.
    :param region_qry: Query region between the anchors (forward query coordinates, reverse-complemented to reference
        orientation if `region_qry.is_rev`).
    :param len_ref: Distance between the anchors on the reference.
    :param len_qry: Distance between the anchors on the query.
    :param seg_n_aligned: Number of aligned segments between the anchors.
    :param min_prop: Minimum length ratio and identity (parameter "lg_ref_match_prop"). If 0.0 or less, the check is
        disabled.
    :param caller_resources: Caller resources with reference and query sequence caches and the gap aligner.

    :returns: Identity, or None if the interval was not tested.
    """
    if min_prop <= 0.0 or len_ref <= 0 or len_qry <= 0 or seg_n_aligned > 0:
        return None

    if min(len_ref, len_qry) / max(len_ref, len_qry) < min_prop:
        return None

    seq_ref = caller_resources.cache_ref[region_ref.chrom][region_ref.pos:region_ref.pos + len_ref]
    seq_qry = caller_resources.cache_qry[region_qry.chrom][region_qry.pos:region_qry.end]

    if region_qry.is_rev:
        seq_qry = str(Bio.Seq.Seq(seq_qry).reverse_complement())

    if min_prop >= 1.0:
        return 1.0 if seq_ref.upper() == seq_qry.upper() else 0.0

    try:
        op_arr = caller_resources.gap_aligner(seq_qry, seq_ref).op_arr
    except AlignSizeError:
        return None

    return float(op_arr[op_arr[:, 0] == op.EQ, 1].sum() / op_arr[:, 1].sum())


def gap_sum_score(
        df_segment: pl.DataFrame,
        score_model: ScoreModel,
        mapped: Optional[bool] = None,
) -> float:
    """Sum gap scores across a segment table.

    :param df_segment: Segment table.
    :param score_model: Score model.
    :param mapped: Restrict to only aligned segments (True) or only unaligned segments (False). If
        None, include all segments.

    :returns: Sum of gap scores across a segment table.
    """
    df_segment = df_segment.filter(~ pl.col('is_anchor'))

    if mapped:
        df_segment = df_segment.filter(pl.col('is_aligned'))
    elif mapped is False:
        df_segment = df_segment.filter(~ pl.col('is_aligned'))

    return (
        df_segment
        .select(pl.col('len_qry').map_elements(score_model.gap, return_dtype=pl.Float64).sum())
        .item()
    )


def unaligned_switch_sum_score(
        df_segment: pl.DataFrame,
        score_model: ScoreModel,
) -> float:
    """Sum the minimum of gap or template switch scores across unaligned segments.

    :param df_segment: Segment table.
    :param score_model: Score model.

    :returns: Sum of the minimum of gap or template switch scores across unaligned segments.
    """
    return (
        df_segment
        .filter(
            ~ pl.col('is_anchor'),
            ~ pl.col('is_aligned'),
        )
        .select(
            pl.max_horizontal(
                pl.col('len_qry').map_elements(score_model.gap, return_dtype=pl.Float64),
                pl.lit(score_model.template_switch(1))
            ).sum()
        )
        .item()
    )
