"""Tests for skipping split alignments whose unaligned query sequence realigns to the reference gap."""
from __future__ import annotations

import math
import random
from types import SimpleNamespace

import Bio.Seq
import pytest
from pav3 import const
from pav3.aligner import AlignMode, PAVAligner
from pav3.lgsv.interval import ref_gap_match_prop
from pav3.lgsv.region_kde import VarRegionKde
from pav3.lgsv.resources import GAP_ALIGNER_BAND
from pav3.region import Region


FLANK = 100

# chr18-80045395-CPX-52 (HG00171 h1)
GAP_52 = 'TTCAGCTGGCGGGATCTGGAGTGAGCGTGTGAGATGTTTCCCAGCGTGAGGG'

_rng = random.Random(1)
GAP_600 = ''.join(_rng.choice('ACGT') for _ in range(600))

MIN_PROP = const.DEFAULT_LG_REF_MATCH_PROP


def _rc(seq: str) -> str:
    return str(Bio.Seq.Seq(seq).reverse_complement())


def _mismatch(seq: str, pos: int) -> str:
    return seq[:pos] + ('A' if seq[pos] != 'A' else 'C') + seq[pos + 1:]


def _match_prop(
        ref_gap: str,
        qry_gap: str,
        min_prop: float = MIN_PROP,
        seg_n_aligned: int = 0,
        is_rev: bool = False,
        len_ref: int | None = None,
        len_qry: int | None = None,
        max_cells: int | None = None,
) -> float | None:
    """Embed gaps in flanking sequence and get the match proportion.

    :param ref_gap: Reference sequence between the anchors.
    :param qry_gap: Query sequence between the anchors in reference orientation.
    :param min_prop: Minimum match proportion.
    :param seg_n_aligned: Number of aligned segments between the anchors.
    :param is_rev: Store the query reverse-complemented (alignment on the reverse strand).
    :param len_ref: Override the reference gap length.
    :param len_qry: Override the query gap length.
    :param max_cells: Gap aligner cell limit (aligner default if None).
    """
    ref_seq = 'A' * FLANK + ref_gap + 'C' * FLANK
    qry_seq = 'A' * FLANK + qry_gap + 'C' * FLANK

    qry_pos, qry_end = FLANK, FLANK + len(qry_gap)

    if is_rev:
        qry_seq = _rc(qry_seq)
        qry_pos, qry_end = len(qry_seq) - qry_end, len(qry_seq) - qry_pos

    caller_resources = SimpleNamespace(
        cache_ref={'chr1': ref_seq},
        cache_qry={'q1': qry_seq},
        gap_aligner=PAVAligner(
            mode=AlignMode.GLOBAL, band=GAP_ALIGNER_BAND, **({} if max_cells is None else {'max_cells': max_cells})
        ),
    )

    return ref_gap_match_prop(
        region_ref=Region('chr1', FLANK, FLANK + len(ref_gap), is_rev),
        region_qry=Region('q1', qry_pos, qry_end, is_rev),
        len_ref=len(ref_gap) if len_ref is None else len_ref,
        len_qry=len(qry_gap) if len_qry is None else len_qry,
        seg_n_aligned=seg_n_aligned,
        min_prop=min_prop,
        caller_resources=caller_resources,
    )


def test_default():
    """Default threshold is between 0 and 1 (exclusive) so it neither disables the check nor requires exact matches."""
    assert 0.0 < MIN_PROP < 1.0


@pytest.mark.parametrize('min_prop', [MIN_PROP, 1.0])
@pytest.mark.parametrize('is_rev', [False, True])
def test_exact_match(min_prop, is_rev):
    """Identical gap sequences match on either strand."""
    assert _match_prop(GAP_52, GAP_52, min_prop=min_prop, is_rev=is_rev) == 1.0


@pytest.mark.parametrize('min_prop', [MIN_PROP, 1.0])
def test_case_insensitive(min_prop):
    """Soft-masked (lower-case) bases match."""
    assert _match_prop(GAP_52, GAP_52.lower(), min_prop=min_prop) == 1.0


def test_short_gap_mismatches():
    """Identity is matched bases over alignment columns: one mismatch in 52 bp passes, six do not."""
    assert _match_prop(GAP_52, _mismatch(GAP_52, 20)) == pytest.approx(51 / 52)

    qry_gap = GAP_52

    for pos in (5, 13, 21, 29, 37, 45):
        qry_gap = _mismatch(qry_gap, pos)

    assert _match_prop(GAP_52, qry_gap) == pytest.approx(46 / 52)
    assert 46 / 52 < MIN_PROP


def test_long_gap_one_mismatch():
    """One mismatch in a long gap passes the default, but not an exact-match threshold."""
    qry_gap = _mismatch(GAP_600, 300)

    assert _match_prop(GAP_600, qry_gap) >= MIN_PROP
    assert _match_prop(GAP_600, qry_gap, min_prop=1.0) == 0.0


def test_indel_counts():
    """Gap bases count against identity: a 30 bp deletion in a 600 bp gap leaves 570 matched of 600 columns."""
    qry_gap = GAP_600[:200] + GAP_600[230:]

    assert _match_prop(GAP_600, qry_gap) == pytest.approx(570 / 600)


def test_rotation():
    """A rotated gap is a different sequence end to end and does not match."""
    qry_gap = GAP_600[300:] + GAP_600[:300]

    assert _match_prop(GAP_600, qry_gap) < MIN_PROP
    assert _match_prop(GAP_600, qry_gap, min_prop=1.0) == 0.0


def test_unrelated():
    """Unrelated sequences of the same length do not match."""
    assert _match_prop(GAP_600, GAP_600[::-1]) < 0.75


def test_too_large():
    """A gap too large for the aligner is not tested (the variant is called)."""
    assert _match_prop(GAP_600, GAP_600, max_cells=1000) is None


def test_length_ratio():
    """Gaps differing in length by more than the threshold are not tested."""
    min_len = math.ceil(len(GAP_600) * MIN_PROP)  # Shortest query gap tested

    assert _match_prop(GAP_600, GAP_600[:min_len - 1]) is None
    assert _match_prop(GAP_600, GAP_600[:min_len]) is not None
    assert _match_prop(GAP_600, GAP_600[:-1], min_prop=1.0) is None


def test_aligned_segments():
    """Intervals with aligned segments between the anchors are not tested."""
    assert _match_prop(GAP_52, GAP_52, seg_n_aligned=1) is None


@pytest.mark.parametrize('len_ref,len_qry', [
    (0, 52),    # Anchors meet on the reference (insertion)
    (-10, 52),  # Anchors overlap on the reference (duplication)
    (52, 0),    # Anchors meet on the query (deletion)
])
def test_no_gap(len_ref, len_qry):
    """Only intervals with a gap on both the reference and the query are tested."""
    assert _match_prop(GAP_52, GAP_52, len_ref=len_ref, len_qry=len_qry) is None


@pytest.mark.parametrize('min_prop', [0.0, 0])
def test_disabled(min_prop):
    """A threshold of 0 disables the check."""
    assert _match_prop(GAP_52, GAP_52, min_prop=min_prop) is None


def test_var_region_kde_skips():
    """A matching gap is not tried as a variant by VarRegionKde (caller emits a patch variant)."""
    interval = SimpleNamespace(seg_n=1, qry_matches_ref_gap=True)

    var_region_kde = VarRegionKde(interval, caller_resources=None)

    assert not var_region_kde.try_var
    assert not var_region_kde.try_inv_kde
