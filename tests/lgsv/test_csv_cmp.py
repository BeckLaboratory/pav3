"""Tests for choosing between a complex variant (CSV) and an insertion or deletion over one interval.

A complex variant pays a template switch for each aligned segment, but an insertion or deletion scores its inserted
sequence as gaps. When the two are compared, the insertion or deletion carries those template switches
(`Variant.var_score_cmp_csv`), so a feature becomes a CSV at the same size whether or not inserted sequence aligns
elsewhere.
"""

from pathlib import Path

import agglovar
import numpy as np
import polars as pl
import pysam
import pytest

from pav3.align.tables import sam_to_align_table
from pav3.align.trim import trim_alignments_qry
from pav3.kde import KdeTruncNorm
from pav3.lgsv.call import call_interval, try_variant
from pav3.lgsv.interval import RemapInsInterval
from pav3.lgsv.region_kde import VarRegionKde
from pav3.lgsv.resources import CallerResources
from pav3.lgsv.variant import DeletionVariant, InsertionVariant, NullVariant
from pav3.params import PavParams, get_score_model

SCORE_MODEL = get_score_model()
TS = SCORE_MODEL.template_switch()
GAP = SCORE_MODEL.gap


#
# Comparison rule (stub variants)
#

def _stub(vartype: str, var_score: float, var_score_cmp_csv: float = 0.0) -> type:
    """Get a variant class whose calls have a fixed type and score."""
    class _Stub:
        def __init__(self, *args):
            self.vartype = vartype
            self.var_score = var_score
            self.var_score_cmp_csv = var_score_cmp_csv
            self.is_null = False

    return _Stub


def _choose(*var_types: type):
    """Try variant classes in order, as `call_interval` does, and return the chosen call."""
    variant = NullVariant(0, 1)

    for var_type in var_types:
        variant = try_variant(var_type, None, None, variant, None)

    return variant


@pytest.mark.parametrize(('cpx_score', 'expected'), [
    (-150.0, 'CPX'),  # Beats the insertion's -100 + -74
    (-174.0, 'INS'),  # Tie keeps the earlier call
    (-180.0, 'INS'),
])
def test_csv_comparison_uses_adjustment(cpx_score, expected):
    """A complex variant is compared with an insertion's score plus its adjustment."""
    variant = _choose(_stub('INS', -100.0, TS), _stub('CPX', cpx_score))

    assert variant.vartype == expected


def test_csv_comparison_is_symmetric():
    """The adjustment applies whichever call is tried first."""
    assert _choose(_stub('CPX', -150.0), _stub('INS', -100.0, TS)).vartype == 'CPX'
    assert _choose(_stub('CPX', -180.0), _stub('INS', -100.0, TS)).vartype == 'INS'


@pytest.mark.parametrize('vartype', ['INS', 'DEL'])
def test_non_csv_comparison_ignores_adjustment(vartype):
    """Calls that are not complex are compared by their scores alone."""
    assert _choose(_stub(vartype, -100.0, TS), _stub('INV', -150.0)).vartype == vartype
    assert _choose(_stub(vartype, -100.0, TS), _stub('INV', -90.0)).vartype == 'INV'
    assert _choose(_stub('INS', -100.0, TS), _stub('DEL', -120.0, 0.0)).vartype == 'INS'


def test_scores_unchanged():
    """The chosen call keeps its score."""
    variant = _choose(_stub('INS', -100.0, TS), _stub('CPX', -150.0))

    assert variant.var_score == -150.0


#
# Calls over intervals
#

REF_POS = 10_000
FLANK = 10_000


class _Data:
    """Reference, one query contig per case aligned in one record, and caller resources.

    The record is split at the variant site into two anchors (`RemapInsInterval`), and the inserted sequence is
    unaligned or aligned (in pieces) to distant chr2 loci.
    """

    def __init__(self, path: Path, cases: dict[str, tuple[list[tuple[int, int] | int], int]]):
        rng = np.random.default_rng(11)

        self.chr1 = ''.join(rng.choice(np.array(list('ACGT')), 2 * FLANK + 10_000))
        self.chr2 = ''.join(rng.choice(np.array(list('ACGT')), 50_000))

        self.cases = cases
        self.qry = {}
        sam_lines = []

        for qry_id, (pieces, len_del) in cases.items():
            ins_seq = ''.join(
                self.chr2[piece[0]:piece[1]] if isinstance(piece, tuple)
                else ''.join(rng.choice(np.array(list('ACGT')), piece))
                for piece in pieces
            )

            self.qry[qry_id] = (
                self.chr1[REF_POS - FLANK:REF_POS] + ins_seq + self.chr1[REF_POS + len_del:REF_POS + len_del + FLANK]
            )

            cigar = f'{FLANK}={len(ins_seq)}I' + (f'{len_del}D' if len_del else '') + f'{FLANK}='
            sam_lines.append(f'{qry_id}\t0\tchr1\t{REF_POS - FLANK + 1}\t60\t{cigar}\t*\t0\t0\t*\t*\n')

        self.ref_fa = str(path / 'ref.fa')
        self.qry_fa = str(path / 'qry.fa')

        with open(self.ref_fa, 'w') as out_file:
            out_file.write(f'>chr1\n{self.chr1}\n>chr2\n{self.chr2}\n')

        with open(self.qry_fa, 'w') as out_file:
            out_file.write(''.join(f'>{qry_id}\n{seq}\n' for qry_id, seq in self.qry.items()))

        pysam.faidx(self.ref_fa)
        pysam.faidx(self.qry_fa)

        df_qry_fai = pl.DataFrame({'qry_id': list(self.qry), 'len': [len(seq) for seq in self.qry.values()]})

        sam_path = path / 'align.sam'

        with open(sam_path, 'w') as out_file:
            out_file.write('@HD\tVN:1.6\n')
            out_file.write(f'@SQ\tSN:chr1\tLN:{len(self.chr1)}\n@SQ\tSN:chr2\tLN:{len(self.chr2)}\n')
            out_file.write(''.join(sam_lines))

        self.df_none = sam_to_align_table(sam_path=sam_path, df_qry_fai=df_qry_fai, min_mapq=20)
        self.df_qry = trim_alignments_qry(self.df_none, df_qry_fai)

        pav_params = PavParams()

        self.caller_resources = CallerResources(
            df_align_qry=self.df_qry,
            df_align_qryref=self.df_qry,
            df_align_none=self.df_none,
            ref_fa_filename=self.ref_fa,
            qry_fa_filename=self.qry_fa,
            score_model=SCORE_MODEL,
            k_util=agglovar.kmer.util.KmerUtil(pav_params.inv_k_size),
            kde_model=KdeTruncNorm(pav_params.inv_kde_bandwidth, pav_params.inv_kde_trunc_z, pav_params.inv_kde_func),
            log_file=None,
            verbose=False,
            pav_params=pav_params,
        )

    def interval(self, qry_id: str) -> RemapInsInterval:
        """Get the interval over a case's inserted (and deleted) bases."""
        pieces, len_del = self.cases[qry_id]

        def anchor(df: pl.DataFrame) -> dict:
            return df.filter(pl.col('qry_id') == qry_id).drop('align_ops', strict=False).row(0, named=True)

        anchor_row = anchor(self.df_qry)
        seg_cols = [
            'chrom', 'pos', 'end', 'qry_id', 'qry_pos', 'qry_end', 'filter', 'is_rev', 'align_index', 'qry_order',
            'score',
        ]

        seg_list = []
        qry_pos = FLANK

        for i, piece in enumerate(pieces):
            if isinstance(piece, tuple):
                seg_list.append({
                    **{col: anchor_row[col] for col in seg_cols},
                    'chrom': 'chr2', 'pos': piece[0], 'end': piece[1],
                    'qry_pos': qry_pos, 'qry_end': qry_pos + piece[1] - piece[0],
                    'filter': [], 'align_index': 1_000 + i,
                })
                qry_pos += piece[1] - piece[0]
            else:
                qry_pos += piece

        return RemapInsInterval(
            ref_pos=REF_POS,
            ref_end=REF_POS + len_del,
            qry_pos=FLANK,
            qry_end=qry_pos,
            anchor_qry=anchor_row,
            anchor_qryref=anchor_row,
            anchor_none=anchor(self.df_none),
            df_seg=pl.DataFrame(seg_list, schema={col: self.df_qry.schema[col] for col in seg_cols}),
            caller_resources=self.caller_resources,
        )

    def call(self, qry_id: str):
        """Call a variant over a case's interval."""
        return call_interval(self.interval(qry_id), self.caller_resources)


# Case: (inserted pieces, deleted reference bases). A piece is a chr2 region (aligned) or a length (unaligned).
CASES = {
    'ins_unaligned_del50': ([2_000], 50),
    'ins_unaligned_del51': ([2_000], 51),
    'ins_aligned_del50': ([(10_000, 12_000)], 50),
    'ins_aligned_del51': ([(10_000, 12_000)], 51),
    'del_aligned_ins50': ([(20_000, 20_050)], 2_000),
    'del_aligned_ins51': ([(20_000, 20_051)], 2_000),
    'ins_two_pieces50': ([(10_000, 12_000), (30_000, 30_050)], 0),
    'ins_two_pieces51': ([(10_000, 12_000), (30_000, 30_051)], 0),
    'ins_aligned_unaligned50': ([(10_000, 12_000), 50], 0),
    'ins_aligned_unaligned51': ([(10_000, 12_000), 51], 0),
}


@pytest.fixture(scope='module')
def data(tmp_path_factory) -> _Data:
    """Test data with one contig per case."""
    return _Data(tmp_path_factory.mktemp('csv_cmp'), CASES)


@pytest.mark.parametrize(('qry_id', 'expected'), [
    ('ins_unaligned_del50', 'INS'),
    ('ins_unaligned_del51', 'CPX'),
    ('ins_aligned_del50', 'INS'),
    ('ins_aligned_del51', 'CPX'),  # Was CPX at 125 bp
    ('del_aligned_ins50', 'DEL'),
    ('del_aligned_ins51', 'CPX'),  # Was CPX at 125 bp
    ('ins_two_pieces50', 'INS'),
    ('ins_two_pieces51', 'CPX'),  # Was CPX at 199 bp
    ('ins_aligned_unaligned50', 'INS'),
    ('ins_aligned_unaligned51', 'CPX'),  # Was CPX at 125 bp
])
def test_csv_threshold(data, qry_id, expected):
    """A feature over 50 bp makes a CSV whether or not the inserted sequence aligns elsewhere."""
    assert data.call(qry_id).vartype == expected


def test_csv_threshold_scores(data):
    """Variant scores do not include the adjustment."""
    ins = data.call('ins_aligned_del50')
    cpx = data.call('ins_aligned_del51')

    assert ins.var_score == pytest.approx(GAP(2_000) + 2 * GAP(50))
    assert ins.var_score_cmp_csv == pytest.approx(TS)
    assert cpx.var_score == pytest.approx(GAP(2_000) + min(GAP(51), TS) + 2 * TS)
    assert cpx.var_score_cmp_csv == 0.0


@pytest.mark.parametrize(('cls', 'qry_id', 'n_aligned'), [
    (InsertionVariant, 'ins_unaligned_del50', 0),
    (InsertionVariant, 'ins_aligned_del50', 1),
    (InsertionVariant, 'ins_two_pieces50', 2),
    (DeletionVariant, 'del_aligned_ins50', 1),
])
def test_adjustment_counts_aligned_segments(data, cls, qry_id, n_aligned):
    """Insertions and deletions carry one template switch per aligned segment."""
    interval = data.interval(qry_id)
    variant = cls(interval, data.caller_resources, VarRegionKde(interval, data.caller_resources))

    assert not variant.is_null
    assert variant.var_score_cmp_csv == pytest.approx(TS * n_aligned)
