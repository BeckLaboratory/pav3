"""Program constants."""

from types import MappingProxyType
from typing import Any, Mapping

__all__ = [
    'FILTER_REASON',
    'DEFAULT_MIN_ANCHOR_SCORE',
    'DEFAULT_LG_OFF_GAP_MULT',
    'DEFAULT_LG_GAP_SCALE',
    'DEFAULT_LG_REF_MATCH_PROP',
    'DEFAULT_LG_TRACE_MERGE_LEN',
    'DEFAULT_LG_TRACE_MERGE_PROP',
    'DEFAULT_LG_TRACE_TRIM_LEN',
    'DEFAULT_LG_TRACE_TRIM_PROP',
    'DEFAULT_ALIGN_SCORE_MATCH',
    'DEFAULT_ALIGN_SCORE_MISMATCH',
    'DEFAULT_ALIGN_SCORE_GAP',
    'DEFAULT_ALIGN_SCORE_TS',
    'DEFAULT_ALIGN_SCORE_OFF_VARIANT',
    'DEFAULT_ALIGN_SCORE_PARAMS',
    'DEFAULT_ALIGN_SCORE_MODEL',
    'DEFAULT_ALIGN_MERGE',
    'DEFAULT_ALIGN_MERGE_MAX_GAP',
    'DEFAULT_ALIGN_MERGE_FLANK',
    'DEFAULT_ALIGN_MERGE_ZDROP',
    'DEFAULT_ALIGN_MERGE_ZDROP_MODEL',
    'DEFAULT_ALIGN_EXTEND',
    'DEFAULT_REF_MMI_K',
    'DEFAULT_REF_MMI_W',
    'DEFAULT_ALIGN_REMAP',
    'DEFAULT_INS_REMAP',
    'DEFAULT_REMAP_MIN_LEN',
    'DEFAULT_REMAP_MAX_LEN',
    'DEFAULT_REMAP_MAX_REP_PROP',
    'DEFAULT_TD_SITE_PROP',
    'DEFAULT_TD_SITE_MAX',
    'DEFAULT_TD_MAX_GAP_LEN',
    'DEFAULT_TD_ABUT_BAND',
    'DEFAULT_LG_REMAP_LOCAL_MIN',
    'DEFAULT_LG_CPX_MIN_ALIGNED_PROP',
    'DEFAULT_LG_INV_QRY_FLANK',
    'ALIGNMENT_SOURCE_ALIGNER',
    'ALIGNMENT_SOURCE_MERGE',
    'ALIGNMENT_SOURCE_UNALIGNED',
    'ALIGNMENT_SOURCE_INS',
    'ALIGNMENT_SOURCE_EXTEND',
    'CALL_SOURCE_INTRA',
    'CALL_SOURCE_INTER',
    'VAR_INDEX_SOURCE_SHIFT',
    'VAR_INDEX_SOURCE',
    'DUP_SUBTYPE_DISPERSED',
    'DUP_SUBTYPE_TANDEM',
    'DUP_SUBTYPE_INV',
    'DUP_SUBTYPE_TANDEM_INV',
    'DUP_SUBTYPES',
    'INV_K_SIZE',
    'INV_INIT_EXPAND',
    'INV_EXPAND_FACTOR',
    'INV_REGION_LIMIT',
    'INV_MIN_KMERS',
    'INV_MIN_QRY_REF_PROP',
    'INV_MIN_EXPAND_COUNT',
    'INV_MAX_REF_KMER_COUNT',
    'INV_KDE_BANDWIDTH',
    'INV_KDE_TRUNC_Z',
    'INV_KDE_FUNC',
]


#
# Call parameters
#

DEFAULT_MIN_ANCHOR_SCORE: str | float = '50bp'
"""Minimum score for anchoring sites in large alignment-truncating SVs (LGSV module)"""

DEFAULT_LG_OFF_GAP_MULT: float = 4.5
"""
For large variantns, multiply penalties for gaps inconsistent with their variant types (e.g. DEL around an INS) by
this factor. A higher number will require cleaner variants for simple variant types (INS, DEL, INV) and push noisier
breakpoints into complex (CPX) events.
"""

DEFAULT_LG_GAP_SCALE: float = 0.2
"""
Controls how strong anchoring alignments need to be to support large alignment-truncatincg variants. The gap is penalty
calculated on the number of query bases between the anchors and multiplied by this factor, and if the magnitude of the
penalty exceeds the magnitude of the anchor score, the two alignments are not allowed to anchor a variant. A number
less than 1.0 will allow smaller anchors to support larger variants, and a number greater than 1.0 will require stronger
anchors.
"""


DEFAULT_LG_REF_MATCH_PROP: float = 0.90
"""
Large variant candidates with no aligned segments between the anchors are not called if the unaligned query sequence
and the reference sequence between the anchors differ in length by no more than this proportion (the shorter is at
least this proportion of the longer) and the query sequence realigns to the reference sequence with at least this
identity (matched bases over alignment columns). These are aligner artifacts splitting one alignment into two records
over sequence matching the reference. Candidates differing more in length are called without realignment.
"""

DEFAULT_LG_TRACE_MERGE_LEN: int = 50
"""
Reference trace intervals of a complex variant (CPX) between two neighbors of the same type (e.g. "DUP") are absorbed
into their neighbors if they are shorter than this many bases and no longer than
DEFAULT_LG_TRACE_MERGE_PROP of the variant. These are breakpoint jitter where two alignment records meet, for example
"DUP:NML[1]:DUP" at the insertion site of a tandem duplication. Features of at least this length are always kept.
"""

DEFAULT_LG_TRACE_MERGE_PROP: float = 0.05
"""
Reference trace intervals between two neighbors of the same type are absorbed only if they are no longer than this
proportion of the variant (see DEFAULT_LG_TRACE_MERGE_LEN).
"""

DEFAULT_LG_TRACE_TRIM_LEN: int = 50
"""
Reference trace intervals at the ends of a complex variant's trace shorter than this many bases and shorter than
DEFAULT_LG_TRACE_TRIM_PROP of the variant are removed (see :func:`pav3.lgsv.struct.trim_ref_trace`).
"""

DEFAULT_LG_TRACE_TRIM_PROP: float = 0.01
"""
Reference trace intervals at the ends of the trace are removed only if they are shorter than this proportion of the
variant (see DEFAULT_LG_TRACE_TRIM_LEN).
"""


#
# Align parameters
#

# Score model defaults are PAV's own. pav3.params.get_score_model() fills parameters a score model string leaves out
# from DEFAULT_ALIGN_SCORE_PARAMS, so a change to agglovar's defaults does not change PAV's models.

DEFAULT_ALIGN_SCORE_MATCH: float = 2.0
"""Match score of the default alignment score model (minimap2 2.26 default)."""

DEFAULT_ALIGN_SCORE_MISMATCH: float = 4.0
"""Mismatch penalty of the default alignment score model (minimap2 2.26 default)."""

DEFAULT_ALIGN_SCORE_GAP: tuple[tuple[float, float], ...] = ((4.0, 2.0), (24.0, 1.0))
"""Gap (open, extend) penalties of the default alignment score model, one per affine piece (minimap2 2.26 default)."""

DEFAULT_ALIGN_SCORE_TS: tuple[float, int] = (1.0, 50)
"""Template switch penalty as (multiplier, gap size): the penalty of one 50 bp gap in the same score model."""

DEFAULT_ALIGN_SCORE_OFF_VARIANT: float = 2.0
"""Multiplier for scored features incompatible with a variant type (e.g. a reference gap at an insertion site)."""

DEFAULT_ALIGN_SCORE_PARAMS: Mapping[str, Any] = MappingProxyType({
    'score_match': DEFAULT_ALIGN_SCORE_MATCH,
    'score_mismatch': DEFAULT_ALIGN_SCORE_MISMATCH,
    'score_affine_gap': DEFAULT_ALIGN_SCORE_GAP,
    'score_template_switch': DEFAULT_ALIGN_SCORE_TS,
    'mul_off_variant': DEFAULT_ALIGN_SCORE_OFF_VARIANT,
})
"""Default alignment score model parameters keyed by agglovar AffineScoreModel argument name. Fills every parameter a
score model string leaves out (`defaults` argument to :func:`agglovar.align.score.get_score_model`)."""

DEFAULT_ALIGN_SCORE_MODEL: str = (
    f'affine::match={DEFAULT_ALIGN_SCORE_MATCH},mismatch={DEFAULT_ALIGN_SCORE_MISMATCH},'
    f'gap={";".join(f"{gap_open}:{gap_extend}" for gap_open, gap_extend in DEFAULT_ALIGN_SCORE_GAP)},'
    f'ts=({DEFAULT_ALIGN_SCORE_TS[0]}:{DEFAULT_ALIGN_SCORE_TS[1]}),off_var={DEFAULT_ALIGN_SCORE_OFF_VARIANT}'
)
"""Default alignment score model (string argument to :func:`pav3.params.get_score_model`)."""

DEFAULT_ALIGN_TRIM_MAX_DEPTH = 20
"""Default maximum depth for alignments before applying the DEPTH filter."""

DEFAULT_MIN_MAPQ = 20
"""Default minimum MAPQ for alignment records. Records below this threshold are tagged with the MAPQ filter."""

DEFAULT_ALIGN_MERGE: bool = True
"""Merge colinear alignment records fragmented by the aligner (alignment finishing, see pav3.align.merge)."""

DEFAULT_ALIGN_MERGE_MAX_GAP: int = 25_000
"""Maximum reference or query gap between two alignment records to merge them. Negative reference gaps (overlaps) of
up to this size are also allowed."""

DEFAULT_ALIGN_MERGE_FLANK: int = 50
"""Number of aligned bases each alignment record is cut back from a junction (or from unaligned sequence it is extended
into) before alignment finishing aligns it again with the gap."""

DEFAULT_ALIGN_MERGE_ZDROP: float = 200.0
"""Reject a finishing fill, or truncate a finishing extension, where its score drops by more than this value beyond the
drop explained by gap lengths (minimap2 Z-drop test, minimap2 "asm20" default)."""

DEFAULT_ALIGN_MERGE_ZDROP_MODEL: str = 'affine::match=1,mismatch=4,gap=6:2;26:1'
"""Score model for the alignment finishing Z-drop test (minimap2 "asm20" scoring). Penalizes mismatches more than the
PAV alignment score model (relative to matches), which separates diverged alignments from alignments through unrelated
sequence."""

DEFAULT_ALIGN_EXTEND: bool = True
"""Extend alignment records into adjacent unaligned query sequence (alignment finishing, see pav3.align.merge)."""

DEFAULT_REF_MMI_K: int = 19
"""k-mer size for the reference minimap2 index PAV builds for mapping query segments with mappy."""

DEFAULT_REF_MMI_W: int = 10
"""Minimizer window size for the reference minimap2 index (denser than "-x asm5" so short segments have enough
minimizers to map)."""

DEFAULT_ALIGN_REMAP: bool = True
"""Map unaligned query sequence between alignment records and add the alignments to the alignment tables."""

DEFAULT_INS_REMAP: bool = True
"""Map the inserted sequence of intra-alignment insertions to the reference."""

DEFAULT_REMAP_MIN_LEN: int = 50
"""Minimum length of unaligned query sequence and insertions to map."""

DEFAULT_REMAP_MAX_LEN: int = 1_000_000
"""Maximum length of unaligned query sequence and insertions to map."""

DEFAULT_REMAP_MAX_REP_PROP: float = 0.5
"""Do not map sequence if at least this proportion of its minimizers is repetitive in the reference."""

# Tandem duplication thresholds are constants, not PAV parameters (they may be made tunable later).

DEFAULT_TD_SITE_PROP: float = 0.1
"""Tandem duplications of remapped insertions: maximum distance from the insertion site to the mapped copy (one
fragment) or the junction between fragments (two fragments), and maximum length of deletions adjacent to the
insertion, as a proportion of the insertion length (default of `site_prop` in :func:`pav3.call.td.annotate_td`)."""

DEFAULT_TD_SITE_MAX: int = 50
"""Tandem duplications of remapped insertions: maximum distance from the insertion site and maximum adjacent deletion
length (bp), capping DEFAULT_TD_SITE_PROP (default of `site_max` in :func:`pav3.call.td.annotate_td`)."""

DEFAULT_TD_MAX_GAP_LEN: int = 50
"""Tandem duplications of remapped insertions: unaligned flanks, adjacent deletions, and gaps between fragments must
score at least as well as one gap of this length under the alignment score model (default of `max_gap_len` in
:func:`pav3.call.td.annotate_td`)."""

DEFAULT_TD_ABUT_BAND: int = 200
"""Tandem duplications of remapped insertions: band width (beyond the length difference of the sequences) of the
alignments comparing an inserted sequence with the reference copies next to its insertion site (default of
`abut_band` in :func:`pav3.call.td.annotate_td`)."""

DEFAULT_LG_CPX_MIN_ALIGNED_PROP: float = 0.8
"""Default of parameter "lg_cpx_min_aligned_prop": proportion of a variant's inserted bases that must be aligned to the
reference. Large variant calls over remapped insertions are used only if the mapped copies cover this proportion of the
inserted bases (:func:`pav3.lgsv.remap.call_remapped_ins`)."""

DEFAULT_LG_INV_QRY_FLANK: int = 50
"""Inversions called by alignment from an inverted record inside the query gap between the anchors (it does not reach
into the anchors on the query, e.g. a mapped unaligned segment or a remapped insertion): the most unaligned query bases
allowed on each side of the inverted record. More unaligned sequence is not part of a balanced inversion. Not a PAV
parameter."""

DEFAULT_LG_REMAP_LOCAL_MIN: int = 1000
"""Large variant calls from remapped insertions: a mapped copy of the inserted sequence on the insertion's reference
sequence and within max(insertion length, this distance) of the insertion site is local, a likely copy of a tandem
repeat unit rather than a dispersed duplication. An insertion without an adjacent deletion is called by lgsv only if it
has a copy that is not local (default of `local_min` in :func:`pav3.lgsv.remap.call_remapped_ins`). Not a PAV
parameter."""

#
# Alignment record sources ("alignment_source" column of alignment tables)
#

ALIGNMENT_SOURCE_ALIGNER: int = 0
"""Alignment record from the aligner."""

ALIGNMENT_SOURCE_MERGE: int = 1
"""Alignment record merging aligner records across a gap aligned by PAV (pav3.align.merge)."""

ALIGNMENT_SOURCE_UNALIGNED: int = 2
"""Alignment record for unaligned query sequence between alignment records, mapped by PAV (pav3.align.remap)."""

ALIGNMENT_SOURCE_INS: int = 3
"""Alignment record for inserted sequence of an intra-alignment insertion, mapped by PAV (pav3.align.remap)."""

ALIGNMENT_SOURCE_EXTEND: int = 4
"""Alignment record extended into adjacent unaligned query sequence by PAV (pav3.align.merge)."""


#
# Variant call sources ("call_source" column of variant tables)
#

CALL_SOURCE_INTRA: str = 'INTRA'
"""Intra-alignment variant, called inside one alignment record."""

CALL_SOURCE_INTER: str = 'INTER'
"""Inter-alignment variant, called between alignment records."""


#
# Variant index ("var_index" column of variant tables)
#
# Every variant in a haplotype's call tables has a "var_index" unique across all variant types and sources. It is
# assigned when the variant is called, before IDs are versioned at integration, so tables written before integration
# (e.g. remapped insertion records) link to variants by "var_index". Each source numbers its variants in its own range:
# the source code is in the high bits (VAR_INDEX_SOURCE_SHIFT) and the variant's number in the low bits.
#

VAR_INDEX_SOURCE_SHIFT: int = 28
"""Bit position of the source code in "var_index". A source can number up to 2^28 (268,435,456) variants."""

VAR_INDEX_SOURCE: dict[str, int] = {
    'inter': 0,
    'intra_snv': 1,
    'intra_insdel': 2,
    'intra_inv': 3,
    'inner_snv': 4,
    'inner_insdel': 5,
    'derived': 6,
}
"""Source codes of "var_index" by variant source.

* inter: Large variant calls (pav3.lgsv), all variant types.
* intra_snv, intra_insdel, intra_inv: Intra-alignment variants.
* inner_snv, inner_insdel: Variants called on remapped insertion records (inner variants).
* derived: Variants derived from other calls at integration (pav3.call.integrate).
"""


#
# Duplication subtypes ("varsubtype" of duplications and of the insertions they are derived from)
#
# Each value is the ID of the symbolic ALT allele a duplication is written with in the VCF. An insertion carrying a
# duplication gets the same subtype as the duplication derived from it.
#

DUP_SUBTYPE_DISPERSED: str = 'DUP'
"""Dispersed duplication: the copy is not adjacent to the duplicated region. It is in the same orientation if on the
same reference sequence, and in either orientation if on another reference sequence."""

DUP_SUBTYPE_TANDEM: str = 'DUP:TANDEM'
"""Tandem duplication: the copy is adjacent to the duplicated region in the same orientation."""

DUP_SUBTYPE_INV: str = 'DUP:INV'
"""Dispersed inverted duplication: the copy is on the same reference sequence as the duplicated region, in the opposite
orientation, and not adjacent to it."""

DUP_SUBTYPE_TANDEM_INV: str = 'DUP:TANDEM:INV'
"""Inverted tandem duplication: the copy is adjacent to the duplicated region in the opposite orientation."""

DUP_SUBTYPES: tuple[str, ...] = (DUP_SUBTYPE_DISPERSED, DUP_SUBTYPE_TANDEM, DUP_SUBTYPE_INV, DUP_SUBTYPE_TANDEM_INV)
"""All duplication subtypes."""


#
# Inversion parameters
#

INV_K_SIZE: int = 31
"""K-mer size for inversion calling."""

INV_INIT_EXPAND: int = 4000
"""Expand the flagged region by this much before starting."""

INV_EXPAND_FACTOR: float = 1.5
"""Expand by this factor while searching"""

INV_REGION_LIMIT: int = 1_000_000
"""Maximum region size"""

INV_MIN_KMERS: int = 1000
"""
Minimum number of k-mers with a distinct state (sum of FWD, FWDREV, and REV). Stop if the number of k-mers is less after
filtering uninformative and high-count k-mers.
"""

INV_MIN_QRY_REF_PROP: float = 0.6
"""
The query and reference region sizes must be within this factor (reciprocal) or the event is likely unbalanced
(INS or DEL) and would already be in the callset
"""

INV_MIN_EXPAND_COUNT: int = 3
"""
The default number of region expansions to try (including the initial expansion) and finding only fwd k-mer states
after smoothing before giving up on the region.
"""

INV_MAX_REF_KMER_COUNT: int = 10
"""If canonical reference k-mers have a higher count than this, they are discarded"""

INV_KDE_BANDWIDTH: float = 100.0
"""Convolution KDE bandwidth for KDE smoothing."""

INV_KDE_TRUNC_Z: float = 3.0
"""Convolution KDE truncated normal at Z (in standard normal, scaled by bandwidth)"""

INV_KDE_FUNC: float | str = 'auto'
"""Inversion convolution method.

Convolution method. "fft" is a Fast-Fourier Transform, "conv" is a standard linear convolution. "auto" uses "fft" if
available and falls back to "conv" otherwise.
"""

DEFAULT_MERGE_PARAMS: dict[str, list[dict[str, Any]]] = {
    'insdel': [
        {
            'offset_max': 0,
            'size_ro_min': 0.998,
            'match_prop_min': 0.998,
            'match_vartype': True,
        },
    ],
    'inv': [
        {
            'ro_min': 0.2,
        },
    ],
    'snv': [
        {
            'offset_max': 0,
            'match_ref': True,
            'match_alt': True,
        },
    ],
    'cpx': [
        {
            'offset_max': 0,
            'ro_min': 0.5,
            'seg_ro_min': 0.8,
            'match_prop_min': 0.98,
        },
    ],
    'dup': [
        {
            'ro_min': 0.5,
        },
    ],
}
"""Default parameters for merging haplotypes.

Haplotypes of one sample are aligned and called the same way, so an allele present on both haplotypes is called at the
same position with the same sequence. These parameters merge only those (a small size and sequence tolerance remains
for large variants). Looser parameters collapse distinct alleles into one homozygous record and relocate variants from
one haplotype to the position of the other. Override with config parameter "merge_params".
"""


#
# Workflow parameters
#

DEFAULT_PERF_LOG_INTERVAL: int = 30
"""Seconds between resource snapshots when config parameter "perf_log" is "true" (same as variant_discovery)."""


#
# Filters
#

# Explanations for filter codes
FILTER_REASON: dict[str, str] = {
    'LCALIGN': 'Variant inside a low-confidence alignment record',
    'ALIGN': 'Variant inside an alignment record that had a filtered flag (matches 0x700 in alignment flags)',
    'MAPQ': 'Variant inside an alignment record that did not meet the minimum MAPQ threshold (parameter min_mapq)',
    'DISCORD': 'Discordant with another variant (i.e. small variants inside a deletion)',
    'INNER': 'Part of a larger variant call (i.e. SNVs and indels inside a duplication or complex event, or in the '
             'inserted copy of a reference region)',
    'DERIVED': 'A noncanonical variant form derived from another (i.e. DUP derived from an INS variant or DELs and '
               'DUPs from complex events)',
    'VARLEN': 'Variant size out of set bounds (sizes set in the PAV config file)',
    'TRIMREF': 'Alignment trimming in reference coordinates removed variant',
    'TRIMQRY': 'Alignment trimming in query coordinates removed variant',
    'DEPTH': f'Region was covered by many redundant alignments '
             f'({DEFAULT_ALIGN_TRIM_MAX_DEPTH} by default, tunable with parameter align_trim_max_depth)'
}
"""Explanation of filter codes found in alignment and variant records."""
