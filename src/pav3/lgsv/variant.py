"""Variant classes."""

__all__ = [
    'REF_TRACE_COLUMNS',
    'Variant',
    'InsertionVariant',
    # 'TandemDuplicationVariant',
    'DeletionVariant',
    'InversionVariant',
    'ComplexVariant',
    'NullVariant',
    'seq_ref_region',
    'PatchVariant',
    'DevVariant'
]

from abc import ABC
import polars as pl
from typing import Any, Optional

import Bio.Seq

from .. import const
from ..anno import perfect_homology
from ..region import Region
from ..inv import get_inv_qry_regions

from .interval import AnchoredInterval
from .resources import CallerResources
from .region_kde import VarRegionKde
from .struct import get_ref_trace, qry_trace_str, ref_trace_str


_REF_TRACE_COLUMNS_PRE = ['#CHROM', 'POS', 'END', 'DEPTH', 'QRY_ID', 'INDEX']
"""Head reference trace columns."""

_REF_TRACE_COLUMNS_POST = ['FWD_COUNT', 'REV_COUNT', 'TYPE', 'LEN']
"""Tail reference trace columns."""

REF_TRACE_COLUMNS = _REF_TRACE_COLUMNS_PRE + _REF_TRACE_COLUMNS_POST
"""Reference trace columns."""


class Variant(ABC):
    """Base class for variant call objects.

    :ivar interval: Variant interval. Only Null in NullVariant.
    :ivar caller_resources: Caller resources. Only Null in NullVariant.
    :ivar var_region_kde: Variant region KDE. Only Null in NullVariant.
    :ivar region_ref: Reference region. Only Null in NullVariant. Initialized to interval.region_ref, may be altered by
        variant call.
    :ivar region_qry: Query region. Only Null in NullVariant. Initialized to interval.region_qry, may be altered by
        variant call.
    :ivar region_qry_seq: Query region the variant sequence and query homology are read from. If None, `region_qry`
        is used. Set by variant calls that report a query region other than the one their sequence occupies. Homology
        matches the variant sequence against the flanks of the region it was read from, so both use this region.
    :ivar region_ref_qrytrim: Reference region trimmed by query. Initially set to region_ref, but may be altered by
        the variant call. It is stored here to preserve the original reference region if it is changed.
    :ivar vartype: Variant type.
    :ivar varsubtype: Variant subtype. For complex variants, the reference trace. Not set for insertions: the subtype
        of an insertion with duplicated regions is set from its regions when calls are integrated
        (`pav3.call.integrate.set_ins_dup_subtype`).
    :ivar varlen: Variant length.
    :ivar filter_set: Set of filter strings initialized to alignment filters.
    :ivar call_source: Type of evidence supporting the variant call, from the interval
        (:attr:`AnchoredInterval.call_source`; "INTRA" for a remapped intra-alignment insertion).
    :ivar var_score: Variant score. Includes a penalty for an off-target variant of the opposite type, which keeps
        large substitutions resolving to complex variants when the optimal path through an alignment is chosen.
    :ivar var_score_primary: Variant score with the off-target penalty removed, or None where there is no
        off-target variant. Replaces "var_score" in emitted records without altering the score the caller used.
    :ivar var_score_cmp_csv: Added to "var_score" only when a complex variant (CSV) and a variant that is not complex
        are compared for one interval (:func:`pav3.lgsv.call.try_variant`). A complex variant pays a template switch
        for each aligned segment, but an insertion or deletion scores its inserted sequence as gaps, aligned or not.
        Insertions and deletions carry those template switches here, so whether inserted sequence aligns elsewhere
        does not change the choice between a complex variant and an insertion or deletion. Not part of "var_score"
        (anchor test, optimal path, emitted score). 0.0 for other variant types.
    :ivar off_target_del: Deletion at the site of an insertion, or None. Emitted as its own record.
    :ivar off_target_ins: Insertion at the site of a deletion, or None. Emitted as its own record.
    :ivar templ_res: Template resolution flag. Set to True if a variant is aligned across segments and False if variant
        segments are unaligned. Common in complex variants, smaller template switches are left unaligned.
    :ivar seq: Variant sequence.
    :ivar is_patch: Variant is a patch variant. It does not represent a variant call, but should be traversed during
        graph resolution.
    :ivar start_index: Start index of the variant in the alignment table.
    :ivar end_index: End index of the variant in the alignment table.
    :ivar df_ref_trace: Reference trace table set by complex variants (None if not complex).
    :ivar var_index: Set on variant objects to track order and give them a unique index. This is set externally, not by
        variant classes. The PAV variant caller assigns each complex variant a unique index linking it to a
        table of reference and segment traces. With this key, df_ref_trace and df_segment from each variant are
        concatenated into one trace table and one segment table for multiple variant calls, and this index is a
        unique key between the variant table and the concatenated tables.
    """

    interval: Optional[AnchoredInterval]
    caller_resources: Optional[CallerResources]
    var_region_kde: Optional[VarRegionKde]
    region_ref: Optional[Region]
    region_qry: Optional[Region]
    region_qry_seq: Optional[Region]
    region_ref_qrytrim: Optional[Region]
    vartype: str
    varsubtype: Optional[str]
    varlen: int
    filter_set: set[str]
    call_source: str
    var_score: float
    var_score_primary: Optional[float]
    var_score_cmp_csv: float
    off_target_del: Optional['Variant']
    off_target_ins: Optional['Variant']
    templ_res: bool
    seq: Optional[str]
    is_patch: bool
    start_index: int
    end_index: int
    df_ref_trace: Optional[pl.DataFrame]
    var_index: Optional[int]

    def __init__(
            self,
            interval: Optional[AnchoredInterval],
            caller_resources: Optional[CallerResources],
            var_region_kde: Optional[VarRegionKde],
            is_null: bool = False,
            is_patch: bool = False,
            start_index: Optional[int] = None,
            end_index: Optional[int] = None,
    ) -> None:
        """Initialize a variant object.

        If `is_null`, then `interval`, `caller_resources`, and `var_region_kde` must be None. If `is_patch`, then
        `interval` must not be None. If neither `is_null` nor `is_patch` is set, then `interval`, `caller_resources`,
        and `var_region_kde` must not be None.

        :param interval: Variant interval.
        :param caller_resources: Caller resources.
        :param var_region_kde: Variant region KDE.
        :param is_null: Set to True for null variants.
        :param is_patch: Set to True for patch variants.
        """
        if is_null or is_patch:
            assert all([interval is None, caller_resources is None, var_region_kde is None])
            assert all([start_index is not None, end_index is not None])

            self.start_index = start_index
            self.end_index = end_index

        else:
            assert all([interval is not None, caller_resources is not None, var_region_kde is not None])

            self.start_index = interval.start_index
            self.end_index = interval.end_index

        # Key structures
        self.interval = interval
        self.caller_resources = caller_resources
        self.var_region_kde = var_region_kde

        # Get ref-trimmed breakpoints
        # df_segment_ref = (
        #     caller_resources.df_align_qryref
        #     .filter(
        #         pl.col('index').is_in(
        #             interval.df_segment
        #             .filter('is_anchor')
        #             .select('index')
        #             .to_series()
        #         )
        #     )
        #     .collect()
        # )

        # Variant fields
        self.region_ref = interval.region_ref if interval is not None else None  # Fields: chrom, pos, end
        self.region_qry = interval.region_qry if interval is not None else None  # Fields: qry_id, qry_pos, qry_end
        self.region_ref_qrytrim = self.region_ref

        # Whether "region_qry" spans bases duplicated at the variant site. The query region between the anchors
        # excludes them, because both anchor alignments cover them, so a variant reading its sequence from that
        # region must add them separately. A variant taking "region_qry" from the query-reference-trimmed
        # alignments sets this, and its query region already covers them.
        self.qry_spans_outer_dup = False

        # Query region the variant sequence and query homology are read from. Variant calls that report a query
        # region other than the one their sequence occupies set this: a deletion reports a 1 bp query region at the
        # breakpoint (see DeletionVariant), and an insertion does the same when the duplicated bases it inserts
        # appear in no query region (see InsertionVariant). Falls back to "region_qry" when None.
        self.region_qry_seq = None

        self.vartype = 'NULL'
        self.varsubtype = None
        self.varlen = 0

        self.var_score_primary = None
        self.off_target_del = None
        self.off_target_ins = None

        # Penalty carried by "var_score" for an off-target variant, removed when one is emitted separately.
        self._off_target_penalty = 0.0

        # Set on a variant built as another variant's off-target. Such a variant never looks for its own.
        self._allow_off_target = False

        self.filter_set = set((
            interval.df_segment
            .filter(pl.col('is_anchor'))
            .select(pl.col('filter').explode().drop_nulls())
            .to_series().to_list()
        )) if interval is not None else set()

        self.call_source = interval.call_source if interval is not None else const.CALL_SOURCE_INTER

        self.var_score = float('-inf')
        self.var_score_cmp_csv = 0.0
        self.templ_res = False

        self.df_ref_trace = None
        self._seq = None  # Sequence cache

        self.var_index = None

        self._dup_list: list[dict[str, str | int]] = []

        # Non-variant fields
        self.is_patch = is_patch          # Set to True for patch variants

        # Private fields
        self._is_complete_anno = False  # Set to True after complete_anno() is called
        self._found_variant = False     # Null variant until set to True by the concrete variant class
        self._patch_start_index = None  # Set by patch variants to indicate the start index (no interval)
        self._patch_end_index = None    # Set by patch variants to indicate the end index (no interval)

    @property
    def chrom(self) -> str:
        """Reference chromosome."""
        if self.region_ref is None:
            raise ValueError('Property "chrom" is not set on a null variant')

        return self.region_ref.chrom

    @property
    def pos(self) -> int:
        """Reference start position."""
        if self.region_ref is None:
            raise ValueError('Property "pos" is not set on a null variant')

        return self.region_ref.pos

    @property
    def end(self) -> int:
        """Reference end position."""
        if self.region_ref is None:
            raise ValueError('Property "end" is not set on a null variant')

        return self.region_ref.end

    @property
    def chain_start_index(self) -> int:
        """Chain start index."""
        if self.interval is None:
            raise ValueError('Property "chain_start_index" is not set on a null variant')

        return self.interval.start_index

    @property
    def chain_end_index(self) -> int:
        """Chain end index."""
        if self.interval is None:
            raise ValueError('Property "chain_end_index" is not set on a null variant')

        return self.interval.end_index

    @property
    def seg_n(self) -> int:
        """Number of variant segments including anchors."""
        if self.interval is None:
            raise ValueError('Property "seg_n" is not set on a null variant')

        return self.interval.df_segment.height

    @property
    def df_segment(self) -> pl.DataFrame:
        """Table of segments including aligned and unaligned query segments."""
        if self.interval is None:
            raise ValueError('Property "df_segment" is not set on a null variant')

        return self.interval.df_segment

    @property
    def min_anchor_score(self) -> float:
        """Minimum score of both anchors."""
        return self.interval.min_anchor_score if self.interval is not None else float('-inf')

    @property
    def filter(self) -> list[str]:
        """Sorted list of filters."""
        return sorted(self.filter_set)

    @property
    def is_pass(self) -> bool:
        """Determine if there are no filters set for this variant."""
        return len(self.filter_set) == 0

    @property
    def qry_id(self) -> str:
        """Query sequence ID."""
        if self.region_qry is None:
            raise ValueError('Property "qry_id" cannot be accessed: Missing region_qry')

        return self.region_qry.chrom

    @property
    def qry_pos(self) -> int:
        """Query start position."""
        if self.region_qry is None:
            raise ValueError('Property "qry_pos" cannot be accessed: Missing region_qry')

        return self.region_qry.pos

    @property
    def qry_end(self) -> int:
        """Query end position."""
        if self.region_qry is None:
            raise ValueError('Property "qry_end" cannot be accessed: Missing region_qry')

        return self.region_qry.end

    @property
    def qry_rev(self) -> bool:
        """Query is in reverse orientation relative to the reference."""
        if self.interval is None:
            raise ValueError('Property "qry_rev" is not set on a null variant')

        return self.interval.is_rev

    @property
    def align_source(self) -> list[int]:
        """List of aligned segment indices."""
        if self.interval is None:
            raise ValueError('Property "align_source" is not set on a null variant')

        return (
            self.interval.df_segment
            .filter(pl.col('is_aligned'))
            .select(pl.col('align_index'))
        ).to_series().to_list()

    @property
    def dup(self) -> Optional[list[dict[str, str | int]]]:
        """Get a list of duplicated reference loci."""
        return list(self._dup_list) if self._dup_list is not None else None

    @property
    def seg(self) -> Optional[list[dict[str, str | int | bool]]]:
        """Get a list of templated reference loci."""
        if self.interval is None:
            return None

        return (
            self.interval.df_segment
            .filter(pl.col('is_aligned') & ~ pl.col('is_anchor'))
            .select(
                'chrom', 'pos', 'end',
                (pl.col('is_rev') ^ self.interval.is_rev).alias('is_rev'),
                'qry_id', 'qry_pos', 'qry_end'
            )
            .rows(named=True)
        )

    @property
    def variant_id(self) -> str:
        """Variant ID."""
        if self.is_null:
            return 'Null'

        return f'{self.chrom}-{self.vartype}-{self.pos}-{self.varlen}'

    @property
    def is_null(self) -> bool:
        """Determine if variant is a null call."""
        return (self.interval is None or not self._found_variant) and not self.is_patch

    @property
    def is_variant(self) -> bool:
        """Determine if a variant was found."""
        return self._found_variant

    @property
    def seq(self) -> str:
        """Variant sequence."""
        if self.is_null or self.is_patch:
            raise ValueError('Property "seq" is not set on a null or patch variant')

        if self._seq is None:

            if self.vartype == 'DEL':
                self._seq = self.caller_resources.cache_ref[
                    self.region_ref.chrom
                ][
                    self.region_ref.pos:self.region_ref.end
                ]

            else:
                region_qry = self.region_qry_seq if self.region_qry_seq is not None else self.region_qry

                self._seq = self.caller_resources.cache_qry[
                    region_qry.chrom
                ][
                    region_qry.pos:region_qry.end
                ]

                if self.qry_rev:
                    self._seq = str(Bio.Seq.Seq(self._seq).reverse_complement())

                # Tandem-duplicated bases are counted by "varlen" (see InsertionVariant and ComplexVariant), but
                # they fall inside both anchor alignments and so are absent from the query region between them.
                # Without them the sequence is short by the duplicated length, and for a duplication with no other
                # inserted bases it is empty, which yields a VCF record with REF equal to ALT.
                #
                # The duplicated bases are taken from the reference over the same region reported by INFO/DUP (see
                # "seg_aligned_to_dup"), so sequence divergence between the two copies is not represented here.
                if (
                        self.interval is not None
                        and self.interval.len_ref < 0
                        and not self.qry_spans_outer_dup
                ):
                    self._seq += self.caller_resources.cache_ref[
                        self.region_ref_qrytrim.chrom
                    ][
                        self.region_ref_qrytrim.pos:self.region_ref_qrytrim.end
                    ]

        return self._seq

    @property
    def hom_ref(self) -> dict[str, int]:
        """Reference homology."""
        hom = perfect_homology(
            seq_var=self.seq,
            seq_ref=self.caller_resources.cache_ref[self.region_ref.chrom],
            pos=self.region_ref.pos,
            end=self.region_ref.end,
            is_rev=False,
        )

        return {'up': hom[0], 'dn': hom[1]}

    @property
    def hom_qry(self) -> dict[str, int]:
        """Query homology."""
        region_qry = self.region_qry_seq if self.region_qry_seq is not None else self.region_qry

        hom = perfect_homology(
            seq_var=self.seq,
            seq_ref=self.caller_resources.cache_qry[region_qry.chrom],
            pos=region_qry.pos,
            end=region_qry.end,
            is_rev=self.qry_rev,
        )

        return {'up': hom[0], 'dn': hom[1]}

    def __repr__(self) -> str:
        """Get a string representation of a variant object."""
        state = 'NULL' if self.is_null else (
            'INCOMPLETE' if not self._found_variant else (
                'PATCH' if self.is_patch else 'FOUND'
            )
        )
        return (
            f'{type(self).__name__}('
            f'state={state} '
            f'vartype={self.vartype}, '
            f'ref={self.region_ref}, '
            f'qry={self.region_qry}, qry_rev={self.qry_rev if not (self.is_null or self.is_patch) else None}, '
            f'score={self.var_score}, filter=[{", ".join(self.filter)}])'
        )

    def complete_anno(self) -> None:
        """Complete annotations on this variant call setting all fields necessary to call row().

        Initial variant calls are not completed so they can be prioritized before spending the CPU cycles and IO time
        pulling sequences to complete annotations.
        """
        if self._is_complete_anno or self.is_null or self.is_patch:
            return

        # Variant type implementation
        self._complete_anno_variant()
        self._is_complete_anno = True

    @classmethod
    def row_set(
            cls,
            add_set: Optional[set[str]] = None
    ) -> set[str]:
        """Get a set of row names for this variant class.

        :param add_set: Optional set of additional row names to include.

        :returns: Set of row names for this variant class.
        """
        return (
            {
                'chrom', 'pos', 'end',
                'vartype', 'varlen', 'filter',
                'qry_id', 'qry_pos', 'qry_end', 'qry_rev',
                'call_source', 'var_score', 'align_source',
                'hom_ref', 'hom_qry', 'seq',
            } |
            cls._row_set() |
            (add_set if add_set is not None else set())
        )

    def _row(
            self,
            add_set: Optional[set[str]] = None
    ) -> dict[str, Any]:
        """Get a dict of values for this variant call alone, ignoring any off-target variant.

        :param add_set: Optional set of additional row names to include.

        :returns: Variant call record as a dict.
        """
        if self.is_null:
            raise ValueError(f'Cannot get row for null variant: {self}')

        row = {k: getattr(self, k) for k in self.row_set(add_set)}

        if self.var_score_primary is not None:
            row['var_score'] = self.var_score_primary

        return row

    def rows(
            self,
            add_set: Optional[set[str]] = None
    ) -> list[dict[str, Any]]:
        """Get a list of dicts representing variant call records (not including "id").

        Returns the variant call followed by its off-target variant, if one was found. An insertion over deleted
        reference bases and a deletion with inserted bases each describe two variants, and both are emitted.

        The order of records is undefined, the final table should be ordered by the variant schema. The "id" column
        should be set on the final table, it is not computed by the variant objects. "var_index" must be assigned
        per record by the caller, it is not unique across the records returned here.

        :param add_set: Optional set of additional row names to include.

        :returns: List of variant call records as dicts.
        """
        self.complete_anno()

        row_list = [self._row(add_set)]

        for off_target in (self.off_target_del, self.off_target_ins):
            if off_target is not None:
                off_target.complete_anno()
                row_list.append(off_target._row(add_set))

        return row_list

    def seg_aligned_to_dup(
            self,
            ref_overlap: bool = True,
    ) -> None:
        """Add aligned segments to duplicated loci.

        Overlapping anchors (the reference region at the variant site, `ref_overlap`) are tandem duplications
        ("is_tandem" True): the query has the region twice in a row. Aligned segments are dispersed duplications
        ("is_tandem" False), as for the duplications derived from complex variants
        (:func:`pav3.call.integrate.add_cpx_derived`). "is_rev" is True for segments aligned in the opposite
        orientation of the anchors (inverted copies) and False for the anchor overlap.

        :param ref_overlap: If True, add the reference region if there is a tandem duplication at the variant site.
        """
        dup_list = [
            {**row, 'is_tandem': False}
            for row in (
                self.interval.df_segment
                .filter(
                    pl.col('is_aligned'),
                    ~pl.col('is_anchor')
                )
                .select(
                    'chrom', 'pos', 'end',
                    (pl.col('is_rev') ^ self.qry_rev).alias('is_rev'),
                )
            ).iter_rows(named=True)
        ]

        if ref_overlap and self.interval.len_ref < 0:
            dup_list.append({**self.region_ref_qrytrim.as_dict(), 'is_rev': False, 'is_tandem': True})

        self._dup_list.extend(sorted(dup_list, key=lambda dup: (dup['chrom'], dup['pos'], dup['end'])))

    #
    # To be overridden
    #

    def _complete_anno_variant(self) -> None:  # noqa: B027
        """Complete annotations. To be implemented by the variant subclass."""
        pass

    @classmethod
    def _row_set(cls) -> set[str]:
        """Get a set of row names for this variant call."""
        return set()


class InsertionVariant(Variant):
    """Insertion variant call."""

    # Simple insertion (INS = unaligned or aligned to another site)
    # INS:                           -------------------
    #                                        ||
    # Qry: --->--------->---------->---------> --------->-------->--------->--------->-----
    # Ref: --------------------------------------------------------------------------------
    #
    # Tandem duplication
    # Qry: --->--------->---------->--------->--------->
    #    :                                    --------->-------->--------->--------->-----
    # Ref: --------------------------------------------------------------------------------

    def __init__(
            self,
            interval: AnchoredInterval,
            caller_resources: CallerResources,
            var_region_kde: VarRegionKde,
            allow_off_target: bool = False,
    ) -> None:
        """Create variant call.

        :param interval: Alignment interval.
        :param caller_resources: Caller resources.
        :param var_region_kde: Variant region KDE.
        :param allow_off_target: Build this call as another variant's off-target insertion. Accepts intervals
            where deleted reference bases outweigh the inserted bases, and drops the penalty for them from the
            score. A variant built this way never looks for an off-target of its own.
        """
        Variant.__init__(self, interval, caller_resources, var_region_kde)
        self.vartype = 'INS'
        self._allow_off_target = allow_off_target

        # Variant lengths
        seg_lens = sorted(interval.seg_len_or_dup + interval.seg_len_unaligned, reverse=True)

        if len(seg_lens) == 0:
            return

        len_aligned = sum(interval.seg_len_aligned)
        len_unaligned = sum(interval.seg_len_unaligned)
        len_dup = interval.len_outer_dup
        len_del = interval.len_outer_del

        # "varlen" is the inserted length. Deleted reference bases are emitted as their own variant (see
        # "_complete_anno_variant"), so subtracting them here would leave the pair short by that length.
        self.varlen = len_aligned + len_unaligned + len_dup

        if self.varlen <= 0:
            # Nothing inserted
            return

        if not allow_off_target and self.varlen - len_del <= 0:
            # If deleted segment is larger than inserted/duplicated segments, never call INS
            return

        # Score
        score_model = self.caller_resources.score_model

        # Gap: Outer deletion. Dropped for an off-target call, and removed from the emitted score when the
        # deletion is emitted separately, but kept on "var_score" so the optimal path is unaffected.
        self._off_target_penalty = (
            score_model.gap(len_del) * score_model.off_variant() if not allow_off_target else 0.0
        )

        self.var_score = (
            # Gap: Longest of aligned, unaligned, or duplicated segments
            score_model.gap(seg_lens[0])

            # Gap: All other segments and/or outer duplication
            + sum(
                score_model.gap(_)
                for _ in seg_lens[1:]
            ) * score_model.off_variant()

            + self._off_target_penalty
        )

        # Template switches a complex variant pays for the aligned segments (see "var_score_cmp_csv")
        self.var_score_cmp_csv = score_model.template_switch(len(interval.seg_len_aligned))

        # Set breakpoints on reference-trimmed coordinates.
        self.region_ref = interval.region_ref_qryref

        if interval.qryref_spans_outer_dup:
            # The query region comes from the same alignments so that it spans the duplicated bases of a tandem
            # duplication. Between the untrimmed anchors it would be empty, since both anchors cover those bases.
            self.region_qry = interval.region_qry_qryref
            self.qry_spans_outer_dup = True

        else:
            # Reference trimming left the anchors overlapping, so the duplicated bases appear in no query region and
            # "seq" takes them from the reference. The query region between the anchors is then empty for a variant
            # inserting nothing else, which reports as an inverted range, so report 1 bp at the breakpoint.
            self.region_qry = Region(
                interval.region_qry.chrom,
                interval.region_qry.pos,
                max(interval.region_qry.end, interval.region_qry.pos + 1),
                interval.region_qry.is_rev,
            )

            self.region_qry_seq = interval.region_qry

        # Finalize. Duplicated regions are tandem or not per region (`seg_aligned_to_dup`), and the insertion's subtype
        # comes from its regions when calls are integrated (`pav3.call.integrate.set_ins_dup_subtype`).
        self.seg_aligned_to_dup()

        self.region_ref = Region(
            chrom=interval.region_ref_qryref.chrom,
            pos=interval.region_ref_qryref.pos,
            end=interval.region_ref_qryref.pos + 1,
            is_rev=interval.region_ref_qryref.is_rev,
            pos_align_index=interval.region_ref_qryref.pos_align_index,
            end_align_index=interval.region_ref_qryref.end_align_index,
        )

        self.resolved_templ = interval.qry_aligned_pass_prop >= caller_resources.pav_params.lg_cpx_min_aligned_prop

        self._found_variant = True

    def _complete_anno_variant(self) -> None:
        """Complete annotations, finding a deletion at the insertion site."""
        if self._allow_off_target:
            return

        off_target = DeletionVariant(
            self.interval, self.caller_resources, self.var_region_kde, allow_off_target=True
        )

        if off_target.is_null:
            return

        self.off_target_del = off_target
        self.var_score_primary = self.var_score - self._off_target_penalty

    @classmethod
    def _row_set(cls) -> set[str]:
        """Get a set of row names for this variant call."""
        return {'varsubtype', 'dup'}


class DeletionVariant(Variant):
    """Deletion variant call."""

    # Simple deletion
    # Qry: ---->---------->--------->                  --------->-------->--------->-------
    # Ref: --------------------------------------------------------------------------------

    def __init__(
            self,
            interval: AnchoredInterval,
            caller_resources: CallerResources,
            var_region_kde: VarRegionKde,
            allow_off_target: bool = False,
    ) -> None:
        """Create variant call.

        :param interval: Alignment interval.
        :param caller_resources: Caller resources.
        :param var_region_kde: Variant region KDE.
        :param allow_off_target: Build this call as another variant's off-target deletion. Accepts intervals where
            inserted bases outweigh the deleted reference bases, and drops the penalty for them from the score. A
            variant built this way never looks for an off-target of its own.
        """
        Variant.__init__(self, interval, caller_resources, var_region_kde)
        self.vartype = 'DEL'
        self._allow_off_target = allow_off_target

        if interval.len_outer_del <= 0:
            # Nothing deleted
            return

        # Stop for incompatible signatures
        if not allow_off_target and interval.len_outer_del - interval.len_qry <= 0:
            return

        self.varlen = interval.len_outer_del

        self.region_ref = interval.region_ref

        # Report a 1 bp query region at the deletion breakpoint. The query region between the anchors is empty for a
        # deletion with no inserted bases, which reports as an inverted range in 1-based coordinates (INFO/QUERY), and
        # spans the inserted bases when there are any, which the paired insertion record already covers (see
        # "_complete_anno_variant"). Intra-alignment deletions report the same 1 bp region. Homology is still measured
        # over the query region between the anchors.
        self.region_qry = Region(
            interval.region_qry.chrom,
            interval.region_qry.pos,
            interval.region_qry.pos + 1,
            interval.region_qry.is_rev,
        )

        self.region_qry_seq = interval.region_qry

        # Score
        score_model = self.caller_resources.score_model

        # Query segements (off-variant). Dropped for an off-target call, and removed from the emitted score when
        # the insertion is emitted separately, but kept on "var_score" so the optimal path is unaffected.
        self._off_target_penalty = (
            sum([score_model.gap(_) for _ in interval.seg_len]) * score_model.off_variant()
            if not allow_off_target else 0.0
        )

        self.var_score = (
            # Deletion gap
            score_model.gap(self.varlen)

            + self._off_target_penalty
        )

        # Template switches a complex variant pays for the aligned inserted segments (see "var_score_cmp_csv")
        self.var_score_cmp_csv = score_model.template_switch(len(interval.seg_len_aligned))

        self.resolved_templ = True
        self._found_variant = True

    def _complete_anno_variant(self) -> None:
        """Complete annotations, finding an insertion at the deletion site."""
        if self._allow_off_target:
            return

        off_target = InsertionVariant(
            self.interval, self.caller_resources, self.var_region_kde, allow_off_target=True
        )

        if off_target.is_null:
            return

        self.off_target_ins = off_target
        self.var_score_primary = self.var_score - self._off_target_penalty

    @classmethod
    def _row_set(cls) -> set[str]:
        """Get a set of row names for this variant call."""
        return {'varsubtype', 'dup'}  # Same as INS, will be placed in the same table


class InversionVariant(Variant):
    """Balanced inversion variant call."""

    # Note: Breakpoints may not be placed consistently in inverted repeats on each end, the aligner makes an
    # alignment decision independently for each breakpoint. Therefore, the inverted segment may not align to the
    # reference gap between the repeats. An alignment penalty should be applied to discourage inversion calls
    # that do not fit the classic model (an inverted alignment in a reference gap), but not penalize alignment
    # this common alignment artifact.
    #
    #            [ > >  Repeat  > > ]                                        [ < <  Repeat  < < ]
    # Flank: --->--------->------->                                                          --->----
    #   INV:       <---------<---------<---------<---------<---------<---------
    # Trace:  NML    |   DUP      |                  INV                       |    DEL      |   NML
    #
    # The pattern above is apparent in trimmed alignments (by query trimming). The un-trimmed alignment will
    # typically align through both repeats:
    #
    #            [ > >  Repeat  > > ]                                        [ < <  Repeat  < < ]
    # Flank: --->--------->------->--                                        --------->------->------
    #   INV:     --<---------<---------<---------<---------<---------<---------<---------<-------
    # Trace:  NML    |   DUP      |                  INV                       |    DEL      |   NML
    #
    # These two sources of information are combined. The qry-trimmed alignment is used to score the inversion after
    # redundant alignments are removed so complex patterns can be penalized appropriately. The untrimmed alignment
    # is used for setting inner- and outer-breakpoint locations.

    def __init__(
            self,
            interval: AnchoredInterval,
            caller_resources: CallerResources,
            var_region_kde: VarRegionKde,
    ) -> None:
        """Create variant call."""
        Variant.__init__(self, interval, caller_resources, var_region_kde)
        self.vartype = 'INV'

        self.region_ref_outer = None  # Also a sentinel for a successful call when trying multiple approaches
        self.region_qry_outer = None
        self.size_gap = 0

        # Base inversion checks
        if self.interval.len_ref <= 0 or self.interval.len_qry <= 0:
            # Balanced inversions consume ref & query bases
            return

        if min(self.interval.len_ref, self.interval.len_qry) / max(self.interval.len_ref, self.interval.len_qry) < 0.5:
            # Neither ref nor query region may be 2x greater than the other
            return

        df_int = (
            interval.df_segment
            .filter(~ pl.col('is_anchor'))
            .with_columns(
                (
                    pl.col('is_aligned') &
                    (pl.col('pos') < self.interval.region_ref.end) &
                    (pl.col('end') > self.interval.region_ref.pos)
                ).alias('is_prox')
            )
            .with_columns(
                (~ pl.col('is_prox') & pl.col('is_aligned')).alias('is_dist')
            )
        )

        # Try inversion by untrimmed alignment
        if (
                self.interval.seg_n_aligned == 1
                and df_int.filter('is_aligned').select((pl.col('is_rev') != self.interval.is_rev).all()).item()
                and df_int.filter('is_aligned').select((pl.col('chrom') == self.interval.chrom).all()).item()
        ):
            # Pre-trimmed alignments of the anchors and the inverted segment in reference order
            df_align_none = interval.untrimmed_aligned().sort('pos', 'end')

            ref_pos_outer = df_align_none[1, 'pos']
            ref_end_outer = df_align_none[1, 'end']

            ref_pos_inner = df_align_none[0, 'end']
            ref_end_inner = df_align_none[2, 'pos']

            if not interval.is_rev:
                qry_pos_outer = df_align_none[1, 'qry_pos']
                qry_end_outer = df_align_none[1, 'qry_end']

                qry_pos_inner = df_align_none[0, 'qry_end']
                qry_end_inner = df_align_none[2, 'qry_pos']
            else:
                qry_pos_outer = df_align_none[1, 'qry_pos']
                qry_end_outer = df_align_none[1, 'qry_end']

                qry_pos_inner = df_align_none[2, 'qry_end']
                qry_end_inner = df_align_none[0, 'qry_pos']

            if (
                    qry_pos_inner <= qry_pos_outer and qry_end_outer <= qry_end_inner
                    and qry_pos_outer - qry_pos_inner <= const.DEFAULT_LG_INV_QRY_FLANK
                    and qry_end_inner - qry_end_outer <= const.DEFAULT_LG_INV_QRY_FLANK
            ):
                # The inverted segment is inside the query gap between the anchors (e.g. an alignment of unaligned
                # query sequence between records, or of an insertion's sequence), so it does not show how far the
                # inversion reaches into the anchors on the query. Both query regions are the gap. Only a few
                # unaligned query bases are allowed around the segment (penalized below); more is inserted sequence
                # that is not part of a balanced inversion.
                qry_pos_outer, qry_end_outer = qry_pos_inner, qry_end_inner

            if (
                (ref_pos_outer <= ref_pos_inner)
                and (ref_end_outer >= ref_end_inner)
                and (ref_pos_inner <= ref_end_inner)
                and (qry_pos_outer <= qry_pos_inner)
                and (qry_end_outer >= qry_end_inner)
                and (qry_pos_inner <= qry_end_inner)
            ):

                self.region_ref_outer = Region(interval.chrom, ref_pos_outer, ref_end_outer)
                self.region_ref = Region(interval.chrom, ref_pos_inner, ref_end_inner)

                self.region_qry_outer = Region(interval.qry_id, qry_pos_outer, qry_end_outer)
                self.region_qry = Region(interval.qry_id, qry_pos_inner, qry_end_inner)

                self.align_gap = abs(interval.len_qry - interval.len_ref)
                self.resolved_templ = True

                self.res_type = 'ALIGN'

                self.var_score = (
                    # Penalize reference gap and inverted alignment diff
                    caller_resources.score_model.gap(self.align_gap)

                    # Penalized unaligned query sequences
                    + (
                            self.df_segment
                            .filter(~pl.col('is_aligned'))
                            .select(
                                pl.col('len_qry')
                                .map_elements(caller_resources.score_model.gap)
                                .sum()
                            ).item()
                    )

                    # Penalize template switches
                    + caller_resources.score_model.template_switch() * 2
                )

        # Try call by KDE
        if self.region_ref_outer is None:

            if not interval.allow_kde_inv:
                # Query coordinates cannot be lifted to the reference through the interval's alignments
                return

            # Pre-checks before trying inversion by KDE
            if df_int.filter('is_dist').select('len_qry').sum().item() > self.interval.len_qry * 0.1:
                # No more than 10% aligned outside the inversion site (allow for small alignments)
                return

            if (
                not var_region_kde.try_inv_kde
                or df_int.filter('is_prox').select(
                    (
                        pl.col('len_qry').filter(pl.col('is_rev') == interval.is_rev).sum()
                        > pl.col('len_qry').filter(pl.col('is_rev') != interval.is_rev).sum()
                    )
                ).item()
            ):
                # Inverted by KDE, or Inverted segment lengths should outweigh the
                # non-inverted segments if the inversion is called by alignment.
                return

            # Call variant by KDE
            self.region_qry, self.region_qry_outer = get_inv_qry_regions(
                region_flag=self.interval.region_ref,
                ref_fa_filename=self.caller_resources.ref_fa_filename,
                qry_fa_filename=self.caller_resources.qry_fa_filename,
                df_ref_fai=self.caller_resources.df_ref_fai,
                df_qry_fai=self.caller_resources.df_qry_fai,
                align_lift=self.caller_resources.align_lift,
                pav_params=self.caller_resources.pav_params,
                k_util=self.caller_resources.k_util,
                kde_model=self.caller_resources.kde_model,
                stop_on_lift_fail=True,
                log_file=None,
            )

            if self.region_qry is not None and self.region_qry_outer is not None:
                # Found inversion by KDE

                # Lift to reference
                self.region_ref = caller_resources.align_lift.region_to_ref(
                    self.region_qry, same_align=True
                )

                self.region_ref_outer = caller_resources.align_lift.region_to_ref(
                    self.region_qry_outer, same_align=True
                )

                if self.region_ref is None:
                    # Lift failed on inner coordinates - breakpoints at the edge of an alignment record
                    self.region_ref = self.interval.region_ref

                if self.region_ref_outer is None or not self.region_ref_outer.contains(self.region_ref):
                    # Lift failed on inner coordinates - may be a short alignment record at the flanks
                    self.region_ref_outer = self.region_ref

                self.align_gap = 0
                self.resolved_templ = False

                self.res_type = 'KDE'

                self.var_score = self.caller_resources.score_model.template_switch() * 2

        # Call variant
        if self.region_ref_outer is None:
            # No variant by any method
            return

        self.varlen = len(self.region_ref)

        self.outer_ref = self.region_ref_outer.as_dict()
        self.outer_qry = self.region_qry_outer.as_dict()

        self._found_variant = True

        return

    @classmethod
    def _row_set(cls) -> set[str]:
        """Get a set of row names for this variant call."""
        return {'outer_ref', 'outer_qry', 'align_gap'}


def seq_ref_region(
        interval: AnchoredInterval,
        qry_spans_outer_dup: bool,
) -> tuple[int, int]:
    """Get the reference region a complex variant's sequence replaces.

    Replacing reference bases [pos, end) with the variant sequence ("seq") reconstructs the haplotype across the
    variant, which is how a sequence-resolved VCF record describes it. The region depends on how the anchors meet:

    * Anchors do not overlap on the reference (`len_ref` >= 0): The reference between the anchors, which is empty at an
      insertion site.
    * Anchors overlap and the query region comes from the query-reference-trimmed alignments
      (`qry_spans_outer_dup`): The query bases between the trimmed anchors include the duplicated bases and replace
      the reference between the trimmed anchors (usually empty, an insertion where they meet).
    * Anchors overlap and the duplicated bases are taken from the reference: The sequence is the query between the
      anchors followed by the reference over the duplicated region, which is inserted at the end of the left anchor
      (reference orientation).

    :param interval: Anchored interval of the variant.
    :param qry_spans_outer_dup: True if the variant's query region comes from the query-reference-trimmed alignments
        and spans the duplicated bases.

    :returns: Tuple of reference start and end positions (0-based, half-open).
    """
    if interval.len_ref >= 0:
        return interval.region_ref.pos, interval.region_ref.pos + interval.len_ref

    if qry_spans_outer_dup:
        return (
            interval.region_ref_qryref.pos,
            interval.region_ref_qryref.pos + max(interval.len_ref_qryref, 0)
        )

    return interval.region_ref.end, interval.region_ref.end


class ComplexVariant(Variant):
    """Complex variant call."""

    def __init__(
            self,
            interval: AnchoredInterval,
            caller_resources: CallerResources,
            var_region_kde: VarRegionKde,
    ) -> None:
        """Create variant call."""
        Variant.__init__(self, interval, caller_resources, var_region_kde)

        # Check pre-conditions
        if interval.len_qry <= 0:
            return

        # Set base properties
        len_dup = interval.len_outer_dup

        self.vartype = 'CPX'
        self.region_ref = interval.region_ref

        if interval.qryref_spans_outer_dup:
            # The query region comes from the query-reference-trimmed alignments so that it spans the duplicated bases
            # of a tandem duplication at the variant site. Between the untrimmed anchors it excludes them, because
            # both anchors cover those bases.
            self.region_qry = interval.region_qry_qryref
            self.qry_spans_outer_dup = True

        else:
            # Reference trimming left the anchors overlapping, so the duplicated bases appear in no query region and
            # "seq" takes them from the reference.
            self.region_qry = interval.region_qry

        # Reference region "seq" replaces
        self.seq_ref_pos, self.seq_ref_end = seq_ref_region(interval, self.qry_spans_outer_dup)

        self.varlen = interval.len_qry + len_dup

        # Pre-score and check
        score_model = self.caller_resources.score_model
        ts = score_model.template_switch()

        n_features = (
            # Aligned segments
            len(interval.seg_len_aligned)

            # Outer DEL or DUP
            + (interval.len_ref != 0)

            # Unaligned segments add up to more than template switches
            + sum([score_model.gap(_) < ts for _ in interval.seg_len_unaligned])
        )

        if n_features < 2:
            return

        # Compute variant score
        self.var_score = (
            # Aligned segments
            sum([score_model.gap(_) for _ in interval.seg_len_aligned])

            # Gap or template switch
            + sum([
                min([score_model.gap(_), ts])
                for _ in interval.seg_len_unaligned_or_outer
            ])

            # Template switch for aligned segments
            + score_model.template_switch(interval.seg_n_aligned + 1)
        )

        # Finalize
        self.df_ref_trace = get_ref_trace(
            interval=self.interval,
            df_ref_fai=self.caller_resources.df_ref_fai,
            varlen=self.varlen,
        )

        self.resolved_templ = interval.qry_aligned_pass_prop >= caller_resources.pav_params.lg_cpx_min_aligned_prop

        self.seg_aligned_to_dup()

        self._found_variant = True

    def _complete_anno_variant(self):
        """Complete variant annotations."""
        self.trace_qry = qry_trace_str(self.interval.df_segment, self.is_pass)
        self.trace_ref = ref_trace_str(self.df_ref_trace, with_len=True)
        self.varsubtype = ref_trace_str(self.df_ref_trace, with_len=False)

    @classmethod
    def _row_set(cls) -> set[str]:
        """Get a set of row names for this variant call."""
        return {'varsubtype', 'seg_n', 'trace_qry', 'trace_ref', 'seg', 'dup', 'seq_ref_pos', 'seq_ref_end'}


class NullVariant(Variant):
    """Represents no variant call."""

    def __init__(
            self,
            start_index: int,
            end_index: int,
    ) -> None:
        """Create variant call."""
        Variant.__init__(
            self, None, None, None,
            is_null=True, start_index=start_index, end_index=end_index
        )
        self.vartype = 'NULL'

    @classmethod
    def _row_set(cls) -> set[str]:
        """No row sets, raisse an error."""
        raise ValueError('Null variant has no row')


class PatchVariant(Variant):
    """Patch variant call for spanning segments with no variant.

    Represents no-variant call around alignment errors that do not represent real variation. For example, alignment
    artifacts around inverted repeats often break the alignment into pieces, but inspection of the pieces finds that
    they are largely contiguous with the reference. This patch variant type has a score of 0 and is treated as a bridge
    from one alignment anchor to another by graph traversal and prevents it from being pushed down non-optimal paths.
    """

    def __init__(self, start_index: int, end_index: int) -> None:
        """Start and end indices of the patch variant."""
        Variant.__init__(
            self, None, None, None,
            is_patch=True, start_index=start_index, end_index=end_index
        )
        self.vartype = 'PATCH'

        self.var_score = 0.0
        self.is_patch = True

    @classmethod
    def _row_set(cls) -> set[str]:
        """No row sets, raisse an error."""
        raise RuntimeError('Null variant does not have a row')


class DevVariant(Variant):
    """A convenience class for development purposes. Not used by PAV."""

    def __init__(
            self,
            interval: AnchoredInterval,
            caller_resources: CallerResources,
            var_region_kde: VarRegionKde,
    ) -> None:
        """Create variant call."""
        Variant.__init__(self, interval, caller_resources, var_region_kde)

        self.vartype = 'DEV'

    @classmethod
    def _row_set(cls) -> set[str]:
        """No row sets, raisse an error."""
        raise ValueError('Dev variant does not have a row')
