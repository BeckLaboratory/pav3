"""Tests for deciding whether to try a large variant over an interval (pav3.lgsv.region_kde, interval realignment).

Each query contig is aligned in two records with sequence between them that the records do not cover.
"""

from pathlib import Path

import agglovar
import numpy as np
import polars as pl
import pysam
import pytest

from pav3.align.score import get_score_model
from pav3.align.tables import sam_to_align_table
from pav3.align.trim import trim_alignments_qry
from pav3.kde import KdeTruncNorm
from pav3.lgsv.call import call_interval
from pav3.lgsv.interval import AnchoredInterval
from pav3.lgsv.region_kde import VarRegionKde
from pav3.lgsv.resources import CallerResources
from pav3.params import PavParams

MIN_MAPQ = 20


def _rand(rng: np.random.Generator, n: int) -> str:
    return ''.join(rng.choice(np.array(list('ACGT')), n))


def _mutate(seq: str, rng: np.random.Generator, prop: float) -> str:
    """Substitute a proportion of bases."""
    seq = list(seq)

    for i in rng.choice(len(seq), int(len(seq) * prop), replace=False):
        seq[i] = str(rng.choice([b for b in 'ACGT' if b != seq[i]]))

    return ''.join(seq)


class _Data:
    """Reference, query contigs, and caller resources.

    Each case: (left record reference start and length, query between the records, right record reference start and
    length). Contigs:

    * q1: chr1:0-10,000, 3,000 novel bases with two 31-mers copied from the reference next to the site (forward
      matches), chr1:10,000-20,000. An insertion of mostly novel sequence.
    * q2: chr1:20,000-24,700, chr1:24,700-25,300 unaligned, chr1:25,300-30,000. A split alignment over sequence
      matching the reference.
    * q3: chr1:30,000-34,700, chr1:34,700-35,300 with 20% of bases substituted, chr1:35,300-40,000. Divergent sequence
      below the identity threshold.
    """

    def __init__(self, path: Path):
        rng = np.random.default_rng(3)
        self.chr1 = _rand(rng, 50_000)
        c1 = self.chr1

        novel = _rand(rng, 3_000)
        novel = novel[:1_000] + c1[9_900:9_931] + novel[1_031:2_000] + c1[10_050:10_081] + novel[2_031:]

        cases = {
            'q1': (0, 10_000, novel, 10_000, 10_000),
            'q2': (20_000, 4_700, c1[24_700:25_300], 25_300, 4_700),
            'q3': (30_000, 4_700, _mutate(c1[34_700:35_300], rng, 0.2), 35_300, 4_700),
        }

        self.qry = {}
        sam_lines = []

        for qry_id, (pos_l, len_l, gap_seq, pos_r, len_r) in cases.items():
            self.qry[qry_id] = c1[pos_l:pos_l + len_l] + gap_seq + c1[pos_r:pos_r + len_r]
            len_q = len(self.qry[qry_id])

            sam_lines.append(f'{qry_id}\t0\tchr1\t{pos_l + 1}\t60\t{len_l}={len_q - len_l}H\t*\t0\t0\t*\t*\n')
            sam_lines.append(
                f'{qry_id}\t2048\tchr1\t{pos_r + 1}\t60\t{len_q - len_r}H{len_r}=\t*\t0\t0\t*\t*\n'
            )

        self.ref_fa = str(path / 'ref.fa')
        self.qry_fa = str(path / 'qry.fa')

        with open(self.ref_fa, 'w') as out_file:
            out_file.write(f'>chr1\n{c1}\n')

        with open(self.qry_fa, 'w') as out_file:
            out_file.write(''.join(f'>{qry_id}\n{seq}\n' for qry_id, seq in self.qry.items()))

        pysam.faidx(self.ref_fa)
        pysam.faidx(self.qry_fa)

        df_qry_fai = pl.DataFrame({'qry_id': list(self.qry), 'len': [len(seq) for seq in self.qry.values()]})

        sam_path = path / 'align.sam'

        with open(sam_path, 'w') as out_file:
            out_file.write(f'@HD\tVN:1.6\n@SQ\tSN:chr1\tLN:{len(c1)}\n')
            out_file.write(''.join(sam_lines))

        df_none = sam_to_align_table(sam_path=sam_path, df_qry_fai=df_qry_fai, min_mapq=MIN_MAPQ)
        self.df_qry = trim_alignments_qry(df_none, df_qry_fai)

        pav_params = PavParams()

        self.caller_resources = CallerResources(
            df_align_qry=self.df_qry,
            df_align_qryref=self.df_qry,
            df_align_none=df_none,
            ref_fa_filename=self.ref_fa,
            qry_fa_filename=self.qry_fa,
            score_model=get_score_model(),
            k_util=agglovar.kmer.util.KmerUtil(pav_params.inv_k_size),
            kde_model=KdeTruncNorm(pav_params.inv_kde_bandwidth, pav_params.inv_kde_trunc_z, pav_params.inv_kde_func),
            log_file=None,
            verbose=False,
            pav_params=pav_params,
        )

    def interval(self, qry_id: str) -> AnchoredInterval:
        """Get the interval between a contig's two records."""
        df_align = (
            self.caller_resources.df_align_qry
            .filter(pl.col('qry_id') == qry_id)
            .sort('qry_order')
            .drop('align_ops')
            .collect()
        )

        return AnchoredInterval(0, 1, df_align, df_align, self.caller_resources)


@pytest.fixture(scope='module')
def data(tmp_path_factory) -> _Data:
    return _Data(tmp_path_factory.mktemp('region_kde'))


def test_setup(data):
    """Each contig has two records with the expected gaps between them."""
    assert data.df_qry.group_by('qry_id').len().sort('qry_id')['len'].to_list() == [2, 2, 2]

    assert [(data.interval(q).len_qry, data.interval(q).len_ref) for q in ('q1', 'q2', 'q3')] == [
        (3_000, 0), (600, 600), (600, 600)
    ]


def test_novel_insertion_called(data):
    """An insertion whose few matching k-mers are forward is called (no forward-similarity patch)."""
    interval = data.interval('q1')

    kde = VarRegionKde(interval, data.caller_resources)

    assert kde.df_kde is not None and kde.df_kde.height > 0  # The copied 31-mers match the reference forward
    assert kde.try_var

    variant = call_interval(interval, data.caller_resources)

    assert not variant.is_patch
    assert (variant.vartype, variant.varlen) == ('INS', 3_000)


def test_matching_gap_skipped(data):
    """A gap whose query sequence realigns to the reference gap is not called."""
    interval = data.interval('q2')

    assert interval.ref_match_prop == 1.0
    assert interval.qry_matches_ref_gap
    assert not VarRegionKde(interval, data.caller_resources).try_var
    assert call_interval(interval, data.caller_resources).is_patch


def test_divergent_gap_called(data):
    """A gap realigning below the identity threshold is tried as a variant."""
    interval = data.interval('q3')

    assert interval.ref_match_prop is not None
    assert interval.ref_match_prop < data.caller_resources.pav_params.lg_ref_match_prop
    assert not interval.qry_matches_ref_gap
    assert VarRegionKde(interval, data.caller_resources).try_var
