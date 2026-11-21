"""Region kernel density estimator (KDE).

Decides whether to try a variant over an inter-alignment interval, and whether a k-mer kernel density estimate (KDE) of
the query region against the reference region supports an inversion (forward- and reverse-oriented segments of the
query relative to the reference).
"""

__all__ = [
    'VarRegionKde',
]

from functools import cached_property
from typing import Optional

import polars as pl

from ..inv import get_state_table, test_kde, KDE_STATE_FWDREV, KDE_STATE_REV
from ..kde import rl_encoder

from .interval import AnchoredInterval
from .resources import CallerResources

_MAX_QRY_LEN_KDE = int(1e6)


class VarRegionKde:
    """
    Describes whether to try a variant over an interval and whether k-mer density supports an inversion.

    :ivar try_var: If True, try to call a variant. False indicates that the interval describes no change (the query
        sequence between the anchors realigns to the reference gap, see parameter "lg_ref_match_prop") or has too many
        segments.
    """

    def __init__(self,
                 interval: AnchoredInterval,
                 caller_resources: Optional[CallerResources],
                 max_seg_n: Optional[int] = 50,
                 max_qry_len_kde: Optional[int] = _MAX_QRY_LEN_KDE
                 ) -> None:
        """Decide whether to try a variant over an interval.

        The KDE is built only when an inversion by k-mer density is tested (:attr:`try_inv_kde`).

        :param interval: Anchored interval over alignment fragments.
        :param caller_resources: Caller resources.
        :param max_seg_n: If the number of segments is greater than this value, do not try a variant call. No limit if
            None.
        :param max_qry_len_kde: If the query sequence length (with flanks) is greater than this value, do not build the
            KDE (no inversion by k-mer density). No limit if None.
        """
        self.interval = interval
        self.caller_resources = caller_resources
        self.max_qry_len_kde = max_qry_len_kde

        # Do not try a variant over too many segments or a split alignment with the unaligned query sequence realigning
        # to the reference gap (no change or a few small variants, see parameter "lg_ref_match_prop"). Small variants
        # inside the gap are not recovered.
        self.try_var = not (
            (max_seg_n is not None and interval.seg_n > max_seg_n)
            or interval.qry_matches_ref_gap
        )

    @cached_property
    def try_inv_kde(self) -> bool:
        """True if k-mer density supports an inversion over the interval (try to call an inversion by KDE)."""
        if not self.try_var:
            return False

        interval = self.interval
        caller_resources = self.caller_resources
        k_size = caller_resources.k_util.k_size

        if len(interval.region_qry) < k_size:
            # No k-mers in the query region (may be a large DEL)
            return False

        # Expand regions by 20% of the region length (10% each flank) and 4x KDE band bound
        # (density model limit flank limit, 2x each flank)
        region_ref_exp = interval.region_ref.expand(
            max((len(interval.region_ref) * 0.2, caller_resources.kde_model.band_bound * 4)),
            max_end=caller_resources.df_ref_fai,
            shift=False,
        )

        region_qry_exp = interval.region_qry.expand(
            max((len(interval.region_qry) * 0.2, caller_resources.kde_model.band_bound * 4)),
            max_end=caller_resources.df_qry_fai,
            shift=False,
        )

        if self.max_qry_len_kde is not None and len(region_qry_exp) > self.max_qry_len_kde:
            return False

        # Match query sequence to the gap region
        df_kde = get_state_table(
            region_ref=region_ref_exp,
            region_qry=region_qry_exp,
            ref_fa_filename=caller_resources.ref_fa_filename,
            qry_fa_filename=caller_resources.qry_fa_filename,
            df_ref_fai=caller_resources.df_ref_fai,
            df_qry_fai=caller_resources.df_qry_fai,
            is_rev=interval.region_qry.is_rev,
            k_util=caller_resources.k_util,
            kde_model=caller_resources.kde_model,
            max_ref_kmer_count=caller_resources.pav_params.inv_max_ref_kmer_count,
            expand_bound=True,
        )

        if not (df_kde['state'] == KDE_STATE_REV).any():
            # No matching k-mers or no inverted states
            return False

        # K-mers in just the variant region, cut the flanks. "index" is the k-mer start (0-based) in the expanded
        # region. Only k-mers inside the region are kept (k-mers reaching into the flanks match the reference forward).
        expand_l = interval.region_qry.pos - region_qry_exp.pos
        expand_r = region_qry_exp.end - interval.region_qry.end

        df_kde_noexp = (
            df_kde
            .filter(
                (pl.col('index') >= expand_l)
                & (pl.col('index') <= len(region_qry_exp) - expand_r - k_size)
            )
        )

        if df_kde_noexp.height == 0:
            return False

        # Test the KDE for inverted state significance, and at least half of the matching k-mers in the region must be
        # in inverted states. Only k-mers matching the reference region are in the KDE table, so this is a proportion of
        # matching k-mers, not of the query sequence.
        if (
            test_kde(rl_encoder(df_kde)) >= 0.01
            or df_kde_noexp['state'].is_in([KDE_STATE_FWDREV, KDE_STATE_REV]).mean() < 0.5
        ):
            return False

        # Check all segments, should belong to the gap region
        qry_start = region_qry_exp.pos

        for row in interval.df_segment.filter(~ pl.col('is_anchor')).iter_rows(named=True):
            index_start = max(0, row['qry_pos'] - qry_start)
            index_end = max(0, row['qry_end'] - qry_start)

            df_kde_seg = df_kde_noexp.filter(
                (pl.col('index') >= index_start) & (pl.col('index') <= index_end)
            )

            if df_kde_seg.height / len(interval.region_qry) < 0.1:  # Skip small segments
                continue

            df_kde_seg = df_kde_seg.filter(pl.col('state').is_in({KDE_STATE_FWDREV, KDE_STATE_REV}))

            if df_kde_seg.height / (index_end - index_start) < 0.2:
                return False

        return True
