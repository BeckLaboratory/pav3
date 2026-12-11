"""Tests for large variant calls over remapped insertions (pav3.lgsv.remap).

The query has one contig per case, each aligned in one record with the case's insertion (and deletion) in the record's
operations. Insertions are called from the records, remapped, and tested for tandem duplications as in the workflow.
"""

from pathlib import Path
from types import SimpleNamespace

import agglovar
from agglovar.align.score import get_score_model
import numpy as np
import polars as pl
import pysam
import pytest

from pav3.align import remap
from pav3.align.tables import sam_to_align_table
from pav3.align.trim import trim_alignments_qry
from pav3.aligner.mmi import build_mmi
from pav3.aligner.seed import AlignSeed
from pav3.call.intra import variant_tables_snv_insdel
from pav3.call.td import annotate_td, apply_td
from pav3.call.util import var_index_source_expr
from pav3.kde import KdeTruncNorm
from pav3.lgsv import remap as lg_remap
from pav3.lgsv.interval import RemapInsInterval
from pav3.lgsv.resources import CallerResources
from pav3.params import PavParams
from pav3.seq import rev_compl

MIN_MAPQ = 20


def _rand(rng: np.random.Generator, n: int) -> str:
    return ''.join(rng.choice(np.array(list('ACGT')), n))


class _Data:
    """Reference, query, alignment records, and remapped insertions.

    Contigs (reference-orientation layout; "q4" is stored reverse-complemented and aligned in reverse):

    * q1: chr1:1,000-11,000, chr2:5,000-5,600 inserted, chr1:11,000-21,000. A dispersed duplication.
    * q2: chr1:25,000-35,000, chr2:10,000-10,400 and chr2:20,000-20,400 inserted, chr1:35,000-45,000. Two templated
      pieces from distant loci: a complex insertion.
    * q3: chr1:50,000-60,000, the reverse complement of chr1:60,000-61,000 in place of it, chr1:61,000-71,000. An
      INS/DEL pair that is an inversion.
    * q4: chr1:75,000-85,000, chr2:25,000-25,500 inserted, chr1:85,000-95,000, aligned in reverse.
    * q5: chr1:100,000-110,300, chr1:110,000-110,300 inserted (tandem duplication), chr1:110,300-120,000.
    * q6: chr1:120,000-125,000, chr1:125,500-125,800 inserted (a copy 500 bp away, local), chr1:125,000-135,000.
    * q7: chr1:140,000-150,000, 1,000 novel bases, chr2:28,000-28,200, and the base before the site inserted (1 bp of
      breakpoint homology), chr1:150,000-160,000. Mostly unexplained inserted sequence.
    * q8: chr1:165,000-175,300, a rotated copy of chr1:175,000-175,600 (175,300-175,600 then 175,000-175,300) inserted
      with 1 bp deleted (chr1:175,300), chr1:175,301-185,301. A split tandem duplication with a small deletion.
    * q9: chr1:186,000-196,000, 120 novel bases, the reverse complement of chr1:196,000-197,000, and 120 novel bases
      in place of it, chr1:197,000-207,000. An inversion with inserted sequence at both breakpoints.
    * q10: chr1:208,000-218,000, the reverse complement of chr1:218,050-219,050 in place of chr1:218,000-219,100,
      chr1:219,100-229,100. An inverted copy narrower than the deletion.
    """

    def __init__(self, path: Path):
        rng = np.random.default_rng(5)

        self.chr1 = _rand(rng, 230_000)
        self.chr2 = _rand(rng, 30_000)

        c1, c2 = self.chr1, self.chr2

        # (contig, reference start, left flank length, inserted sequence, deleted length, right flank length, is_rev)
        cases = [
            ('q1', 1_000, 10_000, c2[5_000:5_600], 0, 10_000, False),
            ('q2', 25_000, 10_000, c2[10_000:10_400] + c2[20_000:20_400], 0, 10_000, False),
            ('q3', 50_000, 10_000, rev_compl(c1[60_000:61_000]), 1_000, 10_000, False),
            ('q4', 75_000, 10_000, c2[25_000:25_500], 0, 10_000, True),
            ('q5', 100_000, 10_300, c1[110_000:110_300], 0, 9_700, False),
            ('q6', 120_000, 5_000, c1[125_500:125_800], 0, 10_000, False),
            ('q7', 140_000, 10_000, _rand(rng, 1_000) + c2[28_000:28_200] + c1[149_999], 0, 10_000, False),
            ('q8', 165_000, 10_300, c1[175_300:175_600] + c1[175_000:175_300], 1, 10_000, False),
            ('q9', 186_000, 10_000, _rand(rng, 120) + rev_compl(c1[196_000:197_000]) + _rand(rng, 120), 1_000, 10_000,
             False),
            ('q10', 208_000, 10_000, rev_compl(c1[218_050:219_050]), 1_100, 10_000, False),
        ]

        self.qry = {}
        sam_lines = []

        for qry_id, ref_pos, len_l, ins_seq, len_del, len_r, is_rev in cases:
            flank_r = ref_pos + len_l + len_del
            seq = c1[ref_pos:ref_pos + len_l] + ins_seq + c1[flank_r:flank_r + len_r]
            self.qry[qry_id] = rev_compl(seq) if is_rev else seq

            cigar = f'{len_l}={len(ins_seq)}I' + (f'{len_del}D' if len_del else '') + f'{len_r}='
            sam_lines.append(f'{qry_id}\t{16 if is_rev else 0}\tchr1\t{ref_pos + 1}\t60\t{cigar}\t*\t0\t0\t*\t*\n')

        self.ref_fa = str(path / 'ref.fa')
        self.qry_fa = str(path / 'qry.fa')

        with open(self.ref_fa, 'w') as out_file:
            out_file.write(f'>chr1\n{self.chr1}\n>chr2\n{self.chr2}\n')

        with open(self.qry_fa, 'w') as out_file:
            out_file.write(''.join(f'>{qry_id}\n{seq}\n' for qry_id, seq in self.qry.items()))

        pysam.faidx(self.ref_fa)
        pysam.faidx(self.qry_fa)

        self.df_qry_fai = pl.DataFrame({'qry_id': list(self.qry), 'len': [len(seq) for seq in self.qry.values()]})

        sam_path = path / 'align.sam'

        with open(sam_path, 'w') as out_file:
            out_file.write('@HD\tVN:1.6\n')
            out_file.write(f'@SQ\tSN:chr1\tLN:{len(self.chr1)}\n@SQ\tSN:chr2\tLN:{len(self.chr2)}\n')
            out_file.write(''.join(sam_lines))

        self.df_none = sam_to_align_table(sam_path=sam_path, df_qry_fai=self.df_qry_fai, min_mapq=MIN_MAPQ)
        self.df_qry = trim_alignments_qry(self.df_none, self.df_qry_fai)

        # Intra-alignment calls, remapped insertions, and tandem duplication tests
        pav_params = PavParams()

        _, self.df_insdel = variant_tables_snv_insdel(
            self.df_none, self.ref_fa, self.qry_fa, pav_params=pav_params
        )

        mmi = str(path / 'ref.mmi')
        build_mmi(self.ref_fa, mmi)

        self.df_remap, _ = remap.map_insertions(
            df_ins=self.df_insdel,
            df_qry_fai=self.df_qry_fai,
            align_seed=AlignSeed(
                mmi, rep_occ=10, preset=remap.REMAP_PRESET, map_opt=remap.REMAP_MAP_OPT, ref_fa_filename=self.ref_fa
            ),
            start_index=self.df_none['align_index'].max() + 1,
            df_table=self.df_none.head(0),
            min_mapq=MIN_MAPQ,
        )

        self.df_td = annotate_td(self.df_insdel, self.df_remap, ref_fa_filename=self.ref_fa)

        self.caller_resources = CallerResources(
            df_align_qry=self.df_qry,
            df_align_qryref=self.df_qry,
            df_align_none=self.df_none,
            ref_fa_filename=self.ref_fa,
            qry_fa_filename=self.qry_fa,
            score_model=get_score_model(),
            k_util=agglovar.kmer.util.KmerUtil(pav_params.inv_k_size),
            kde_model=KdeTruncNorm(pav_params.inv_kde_bandwidth, pav_params.inv_kde_trunc_z, pav_params.inv_kde_func),
            log_file=None,
            verbose=False,
            pav_params=pav_params,
        )

    def ins_index(self, qry_id: str) -> int:
        """Get the variant index of a contig's insertion."""
        return (
            self.df_insdel
            .filter(pl.col('qry_id') == qry_id, pl.col('vartype') == 'INS')
            ['var_index'][0]
        )


@pytest.fixture(scope='module')
def data(tmp_path_factory) -> _Data:
    return _Data(tmp_path_factory.mktemp('remap_ins'))


@pytest.fixture(scope='module')
def remap_calls(data) -> dict[str, lg_remap.RemapInsCall]:
    """Calls over remapped insertions by contig."""
    call_list = lg_remap.call_remapped_ins(data.caller_resources, data.df_insdel, data.df_remap, data.df_td)

    index_qry = dict(zip(data.df_insdel['var_index'], data.df_insdel['qry_id']))

    return {index_qry[call.ins_index]: call for call in call_list}


def test_setup(data):
    """Each contig has one insertion (and q3 a deletion), all remapped to their source."""
    assert data.df_insdel.filter(pl.col('vartype') == 'INS').height == 10
    assert data.df_insdel.filter(pl.col('vartype') == 'DEL').select('chrom', 'pos', 'end').sort('pos').rows() == [
        ('chr1', 60_000, 61_000), ('chr1', 175_300, 175_301), ('chr1', 196_000, 197_000), ('chr1', 218_000, 219_100),
    ]

    td_status = dict(
        data.df_td.join(data.df_none.select(pl.col('align_index').alias('var_align_index'), 'qry_id'),
                        on='var_align_index')
        .select('qry_id', 'td_status').rows()
    )

    assert {qry_id: td_status[qry_id] for qry_id in ('q1', 'q2', 'q3', 'q4', 'q5', 'q6', 'q7', 'q8')} == {
        'q1': 'CHROM', 'q2': 'CHROM', 'q3': 'DEL', 'q4': 'CHROM', 'q5': 'TD', 'q6': 'SITE', 'q7': 'CHROM', 'q8': 'TD',
    }


def test_var_index(data):
    """Variants are numbered in their source's range, in the same order each time they are called.

    Remapped insertion records link to their insertion by its index.
    """
    df_snv, df_insdel = variant_tables_snv_insdel(data.df_none, data.ref_fa, data.qry_fa, pav_params=PavParams())

    assert df_insdel.equals(data.df_insdel)
    assert df_insdel['var_index'].is_unique().all()
    assert set(df_insdel.select(var_index_source_expr())['var_index_source']) == {'intra_insdel'}
    assert set(df_snv.select(var_index_source_expr())['var_index_source']) <= {'intra_snv'}

    _, df_inner = variant_tables_snv_insdel(
        data.df_remap, data.ref_fa, data.qry_fa, pav_params=PavParams(), source='inner'
    )
    assert set(df_inner.select(var_index_source_expr())['var_index_source']) <= {'inner_insdel'}

    df_link = data.df_remap.select('var_index', 'var_id', 'var_qry_pos', 'var_qry_end').unique()
    assert df_link.join(
        df_insdel.select('var_index', pl.col('id').alias('var_id'), pl.col('qry_pos').alias('var_qry_pos'),
                         pl.col('qry_end').alias('var_qry_end')),
        on=['var_index', 'var_id', 'var_qry_pos', 'var_qry_end'], how='anti'
    ).height == 0


def test_selection(remap_calls):
    """Insertions that are tandem duplications or have only local copies are not called.

    Tandem duplications are not called with or without an adjacent deletion.
    """
    assert sorted(remap_calls) == ['q1', 'q10', 'q2', 'q3', 'q4', 'q7', 'q9']


def test_call_source(remap_calls):
    """Calls over a remapped insertion are intra-alignment calls (one record anchors both sides) for any action."""
    assert {call.action for call in remap_calls.values()} == {'DUP', 'NONE', 'REPLACE'}
    assert {call.variant.call_source for call in remap_calls.values()} == {'INTRA'}

    assert {
        row['call_source']
        for call in remap_calls.values() if call.action == 'REPLACE'
        for row in call.variant.rows()
    } == {'INTRA'}


def test_inter_exclusions(data):
    """Insertions on an aligned segment of a large variant call or inside its reference region are not called."""
    index = dict(zip(data.df_none['qry_id'], data.df_none['align_index']))

    inter_variants = [
        SimpleNamespace(  # q1's record is an aligned segment
            is_null=False, is_patch=False, chrom='chr2', pos=0, end=1,
            df_segment=pl.DataFrame({
                'is_aligned': [True, True, True],
                'is_anchor': [True, False, True],
                'align_index': [900, index['q1'], 901],
            }),
        ),
        SimpleNamespace(  # q4's site is inside a deletion
            is_null=False, is_patch=False, chrom='chr1', pos=84_000, end=86_000,
            df_segment=pl.DataFrame({'is_aligned': [True], 'is_anchor': [True], 'align_index': [902]}),
        ),
    ]

    call_list = lg_remap.call_remapped_ins(
        data.caller_resources, data.df_insdel, data.df_remap, data.df_td, inter_variants=inter_variants
    )

    index_qry = dict(zip(data.df_insdel['var_index'], data.df_insdel['qry_id']))
    assert sorted(index_qry[call.ins_index] for call in call_list) == ['q10', 'q2', 'q3', 'q7', 'q9']


def test_inversion_with_inserted_flanks(remap_calls):
    """Unaligned inserted sequence around an inverted copy is not absorbed into a balanced inversion."""
    call = remap_calls['q9']

    assert call.action == lg_remap.REMAP_ACTION_REPLACE
    assert call.variant.vartype == 'CPX'
    assert call.variant.varlen == 1_240


def test_inversion_narrower_than_deletion(remap_calls):
    """An inverted copy narrower than the deletion is not an inversion.

    The k-mer density path cannot lift the insertion's query bases to the reference.
    """
    call = remap_calls['q10']

    assert call.action == lg_remap.REMAP_ACTION_REPLACE
    assert call.variant.vartype == 'CPX'


def test_mostly_unaligned(data, remap_calls):
    """An insertion whose copies cover too little of it is unchanged."""
    call = remap_calls['q7']

    assert call.action == lg_remap.REMAP_ACTION_NONE
    assert call.dup is None

    # Without the coverage requirement, the insertion is called (k-mers of the inserted sequence reaching into the
    # flank match the reference with breakpoint homology, but they are not inside the inserted sequence)
    call_list = lg_remap.call_remapped_ins(
        data.caller_resources, data.df_insdel, data.df_remap, data.df_td, min_aligned_prop=0.0
    )

    index_qry = dict(zip(data.df_insdel['var_index'], data.df_insdel['qry_id']))
    call = {index_qry[call.ins_index]: call for call in call_list}['q7']

    assert not call.variant.is_patch
    assert call.action == lg_remap.REMAP_ACTION_REPLACE
    assert call.variant.vartype == 'CPX'


@pytest.mark.parametrize(('qry_id', 'dup'), [
    ('q1', ('chr2', 5_000, 5_600)),
    ('q4', ('chr2', 25_000, 25_500)),  # Reverse record: the copy has the anchors' orientation
])
def test_dispersed_duplication(remap_calls, qry_id, dup):
    """An insertion of one distant copy keeps its call and gets the copy as a dispersed duplication."""
    call = remap_calls[qry_id]

    assert call.action == lg_remap.REMAP_ACTION_DUP
    assert call.variant.vartype == 'INS'
    assert call.dup == [{'chrom': dup[0], 'pos': dup[1], 'end': dup[2], 'is_rev': False, 'is_tandem': False}]
    assert call.del_index == []


def test_complex_insertion(data, remap_calls):
    """Two templated pieces from distant loci are a complex insertion replacing the intra-alignment call."""
    call = remap_calls['q2']

    assert call.action == lg_remap.REMAP_ACTION_REPLACE
    assert call.variant.vartype == 'CPX'
    assert (call.variant.pos, call.variant.varlen) == (35_000, 800)
    # Pieces meet on the query, where a base matching both sources may go to either piece
    seg_list = call.variant.seg
    assert [seg['chrom'] for seg in seg_list] == ['chr2', 'chr2']
    assert [(seg['pos'], seg['end']) for seg in seg_list] == [
        (10_000, pytest.approx(10_400, abs=2)), (pytest.approx(20_000, abs=2), 20_400)
    ]

    # Anchors are the record split at the site, with the record's score
    interval = call.variant.interval
    anchor_index = data.df_insdel.filter(pl.col('var_index') == call.ins_index)['align_source'][0][0]
    record = data.df_qry.filter(pl.col('align_index') == anchor_index).row(0, named=True)

    assert interval.df_segment.filter('is_anchor').select('align_index', 'pos', 'end', 'score').rows() == [
        (anchor_index, 25_000, 35_000, record['score']), (anchor_index, 35_000, 45_000, record['score']),
    ]


def test_inversion_pair(remap_calls):
    """An INS/DEL pair whose inserted sequence is the inverted deleted sequence is an inversion."""
    call = remap_calls['q3']

    assert call.action == lg_remap.REMAP_ACTION_REPLACE
    assert call.variant.vartype == 'INV'
    assert (call.variant.chrom, call.variant.pos, call.variant.end) == ('chr1', 60_000, 61_000)
    assert len(call.del_index) == 1


def test_interval_reverse(data, remap_calls):
    """On a reverse record, the query head anchors right of the site."""
    interval = remap_calls['q4'].variant.interval

    assert interval.is_rev
    assert interval.df_segment.select('is_anchor', 'pos', 'end').rows() == [
        (True, 85_000, 95_000), (False, 25_000, 25_500), (True, 75_000, 85_000),
    ]
    assert (interval.region_ref.pos, interval.region_ref.end, interval.len_ref) == (85_000, 85_001, 0)
    assert interval.len_qry == 500


def test_interval_outside_record(data):
    """Breakpoints must be inside the anchoring record."""
    record = data.df_none.filter(pl.col('qry_id') == 'q1').row(0, named=True)

    with pytest.raises(ValueError, match='not inside'):
        RemapInsInterval(
            record['pos'], record['pos'], 0, 0, record, record, record, data.df_remap.head(0), data.caller_resources
        )


def test_action_table_and_apply(data, remap_calls):
    """Replaced calls are dropped and duplicated regions are added to insertions without them."""
    call_list = list(remap_calls.values())

    with pytest.raises(ValueError, match='var_index'):
        lg_remap.remap_action_table(call_list)

    for i, call in enumerate(call_list):
        call.variant.var_index = i

    df_action = lg_remap.remap_action_table(call_list)

    assert df_action.select('action', 'vartype').sort('action', 'vartype').rows() == (
        [('DUP', 'INS')] * 2 + [('NONE', 'INS')] + [('REPLACE', 'DEL')] * 3 + [('REPLACE', 'INS')] * 4
    )

    df = lg_remap.apply_remap_action(
        apply_td(data.df_insdel.lazy(), data.df_td), df_action
    ).collect()

    index_qry = dict(zip(data.df_none['align_index'], data.df_none['qry_id']))

    by_qry = {
        index_qry[row['align_source'][0]]: row for row in df.filter(pl.col('vartype') == 'INS').iter_rows(named=True)
    }

    assert sorted(by_qry) == ['q1', 'q4', 'q5', 'q6', 'q7', 'q8']
    assert df.filter(pl.col('vartype') == 'DEL').select('pos').rows() == [(175_300,)]  # TD's deletion is kept

    assert [(d['chrom'], d['pos'], d['is_tandem']) for d in by_qry['q1']['dup']] == [('chr2', 5_000, False)]
    assert [(d['chrom'], d['pos'], d['is_tandem']) for d in by_qry['q5']['dup']] == [('chr1', 110_000, True)]
    assert by_qry['q6']['dup'] is None
    assert by_qry['q7']['dup'] is None
