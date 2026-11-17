"""Tests for skipping split alignments whose unaligned query sequence matches the reference gap."""
from __future__ import annotations

import math
import random
from types import SimpleNamespace

import Bio.Seq
import pytest
from agglovar.seqmatch import MatchScoreModel

from pav3 import const
from pav3.lgsv.interval import ref_gap_match_prop
from pav3.lgsv.region_kde import VarRegionKde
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
) -> float | None:
    """Embed gaps in flanking sequence and get the match proportion.

    :param ref_gap: Reference sequence between the anchors.
    :param qry_gap: Query sequence between the anchors in reference orientation.
    :param min_prop: Minimum match proportion.
    :param seg_n_aligned: Number of aligned segments between the anchors.
    :param is_rev: Store the query reverse-complemented (alignment on the reverse strand).
    :param len_ref: Override the reference gap length.
    :param len_qry: Override the query gap length.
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
        match_model=MatchScoreModel(),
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


def test_short_gap_one_mismatch():
    """One mismatch in a short gap costs more than the default allows."""
    prop = _match_prop(GAP_52, _mismatch(GAP_52, 20))

    assert prop is not None and prop < MIN_PROP


def test_long_gap_one_mismatch():
    """One mismatch in a long gap passes the default, but not an exact-match threshold."""
    qry_gap = _mismatch(GAP_600, 300)

    assert _match_prop(GAP_600, qry_gap) >= MIN_PROP
    assert _match_prop(GAP_600, qry_gap, min_prop=1.0) == 0.0


def test_rotation():
    """A rotated gap matches by match_prop (tandem repeats), but is not an exact match."""
    qry_gap = GAP_600[300:] + GAP_600[:300]

    assert _match_prop(GAP_600, qry_gap) >= MIN_PROP
    assert _match_prop(GAP_600, qry_gap, min_prop=1.0) == 0.0


def test_unrelated():
    """Unrelated sequences of the same length do not match."""
    assert _match_prop(GAP_600, GAP_600[::-1]) < 0.5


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
