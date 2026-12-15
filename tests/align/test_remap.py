"""Tests for mapping unaligned and inserted query sequence (pav3.align.remap).

The reference has a unique chromosome ("chr2") that unaligned segments and insertions are copied from, and a chromosome
("chr1") the query's aligned flanks come from, with 40 diverged copies of a 300 bp repeat element.
"""

from pathlib import Path

from agglovar.align import op
import numpy as np
import polars as pl
import pysam
import pytest

from pav3 import const
from pav3.align import remap
from pav3.align.features import FeatureGenerator
from pav3.align.merge import MERGE_TABLE_SCHEMA, extend_alignments, map_and_extend
from pav3.align.records import check_matched_bases, check_record
from pav3.align.tables import sam_to_align_table
from pav3.align.trim import trim_alignments_qry
from pav3.aligner.mmi import build_mmi
from pav3.aligner.seed import SEED_HIT_SCHEMA, AlignSeed
from pav3.seq import rev_compl

MIN_MAPQ = 20


def _rand(rng: np.random.Generator, n: int) -> str:
    return ''.join(rng.choice(np.array(list('ACGT')), n))


def _mutate(seq: str, rng: np.random.Generator, rate: float) -> str:
    seq = list(seq)
    for i in np.flatnonzero(rng.random(len(seq)) < rate):
        seq[i] = 'ACGT'[('ACGT'.index(seq[i]) + int(rng.integers(1, 4))) % 4]
    return ''.join(seq)


def _repeat_chrom(rng: np.random.Generator, n: int, element: str, pos_range: np.ndarray) -> list[str]:
    """Get random sequence (as a list of bases) with 40 diverged copies of a repeat element."""
    chrom = list(_rand(rng, n))

    for p in rng.choice(pos_range, 40, replace=False):
        chrom[p:p + len(element)] = list(_mutate(element, rng, 0.03))

    return chrom


class _Inputs:
    """Indexed reference and query FASTA files, a reference minimap2 index, and alignment records read from SAM."""

    def __init__(self, path: Path, ref: dict[str, str], qry: str):
        self.ref = ref
        self.ref_fa = str(path / 'ref.fa')
        self.qry_fa = str(path / 'qry.fa')
        self.path = path

        with open(self.ref_fa, 'w') as out_file:
            out_file.write(''.join(f'>{name}\n{seq}\n' for name, seq in ref.items()))

        with open(self.qry_fa, 'w') as out_file:
            out_file.write(f'>q1\n{qry}\n')

        pysam.faidx(self.ref_fa)
        pysam.faidx(self.qry_fa)

        self.mmi = str(path / 'ref.mmi')
        build_mmi(self.ref_fa, self.mmi)

        self.df_qry_fai = pl.DataFrame({'qry_id': ['q1'], 'len': [len(qry)]})

    def align_table(self, records: list[tuple[int, int, int]]) -> pl.DataFrame:
        """Get an alignment table of forward exact-match records on chr1, each (ref_pos, qry_pos, length)."""
        qry_len = self.df_qry_fai['len'][0]
        sam_records = []

        for i, (ref_pos, qry_pos, length) in enumerate(records):
            clip_r = qry_len - qry_pos - length
            cigar = (f'{qry_pos}H' if qry_pos else '') + f'{length}=' + (f'{clip_r}H' if clip_r else '')
            sam_records.append(f'q1\t{2048 if i else 0}\tchr1\t{ref_pos + 1}\t60\t{cigar}\t*\t0\t0\t*\t*')

        sam_path = self.path / 'align.sam'

        with open(sam_path, 'w') as out_file:
            out_file.write('@HD\tVN:1.6\n')
            out_file.write(''.join(f'@SQ\tSN:{name}\tLN:{len(seq)}\n' for name, seq in self.ref.items()))
            out_file.write(''.join(f'{record}\n' for record in sam_records))

        return sam_to_align_table(sam_path=sam_path, df_qry_fai=self.df_qry_fai, min_mapq=MIN_MAPQ)

    def seed(self) -> AlignSeed:
        """Get a seed object with remapping options and a repeat threshold for this small reference."""
        return AlignSeed(
            self.mmi, rep_occ=10, preset=remap.REMAP_PRESET, map_opt=remap.REMAP_MAP_OPT, ref_fa_filename=self.ref_fa
        )


class _Data(_Inputs):
    """Reference, query, and alignment records of the query's flanks.

    Query "q1" alternates flanks copied from chr1 (aligned records) with segments between them:

    * uniq_fwd: chr2:50,000-50,500.
    * uniq_rev: Reverse complement of chr2:70,000-70,300.
    * novel: Random 400 bp (no hit).
    * short: Random 30 bp (shorter than the minimum length).
    * repeat: A diverged repeat element copy (repetitive).
    * split: chr2:20,000-20,200 followed by chr2:80,000-80,200 (two records).
    * multi: chr2:30,000-30,400, which is also at chr2:60,000-60,400 (MAPQ 0).
    """

    def __init__(self, path: Path):
        rng = np.random.default_rng(11)

        element = _rand(rng, 300)
        self.chr1 = ''.join(_repeat_chrom(rng, 200_000, element, np.arange(1000, 199_000, 2000)))
        chr2 = _rand(rng, 100_000)
        self.chr2 = chr2[:60_000] + chr2[30_000:30_400] + chr2[60_400:]

        self.segments = {
            'uniq_fwd': self.chr2[50_000:50_500],
            'uniq_rev': rev_compl(self.chr2[70_000:70_300]),
            'novel': _rand(rng, 400),
            'short': _rand(rng, 30),
            'repeat': _mutate(element, rng, 0.02),
            'split': self.chr2[20_000:20_200] + self.chr2[80_000:80_200],
            'multi': self.chr2[30_000:30_400],
        }

        # Query: flank, segment, flank, ..., flank
        qry = []
        self.flanks = []  # (ref_pos, qry_pos, length)
        self.seg_pos = {}
        ref_pos = 10_000
        qry_pos = 0

        for name, seg in [(None, None)] + list(self.segments.items()):
            if seg is not None:
                self.seg_pos[name] = (qry_pos, qry_pos + len(seg))
                qry.append(seg)
                qry_pos += len(seg)

            qry.append(self.chr1[ref_pos:ref_pos + 20_000])
            self.flanks.append((ref_pos, qry_pos, 20_000))
            ref_pos += 20_000
            qry_pos += 20_000

        self.qry = ''.join(qry)

        super().__init__(path, {'chr1': self.chr1, 'chr2': self.chr2}, self.qry)

        self.df_none = self.align_table(self.flanks)
        self.df_qry = trim_alignments_qry(self.df_none, self.df_qry_fai)


@pytest.fixture(scope='module')
def data(tmp_path_factory) -> _Data:
    return _Data(tmp_path_factory.mktemp('remap'))


def _check_split(rec: list[tuple], split_pos: int, split_end: int, trimmed: bool = False) -> None:
    """Check records of the "split" segment: chr2:20,000-20,200 then chr2:80,000-80,200.

    The aligner may extend each record a few bases past the junction where the two source sequences match by chance,
    so untrimmed records may overlap on the query. Query-trimmed records meet without overlapping.

    :param rec: Two records as (chrom, pos, end, qry_pos, qry_end, is_rev).
    :param split_pos: Query start of the segment.
    :param split_end: Query end of the segment.
    :param trimmed: True if the records are query-trimmed.
    """
    rec = sorted(rec, key=lambda r: r[3])

    assert len(rec) == 2
    (chrom_a, pos_a, end_a, qpos_a, qend_a, rev_a), (chrom_b, pos_b, end_b, qpos_b, qend_b, rev_b) = rec

    assert (chrom_a, pos_a, qpos_a, rev_a) == ('chr2', 20_000, split_pos, False)
    assert (chrom_b, end_b, qend_b, rev_b) == ('chr2', 80_200, split_end, False)
    assert end_a - pos_a == qend_a - qpos_a and end_b - pos_b == qend_b - qpos_b  # Exact matches

    if trimmed:
        assert qend_a == qpos_b
    else:
        assert 0 <= qend_a - qpos_b <= 5

    assert abs(qend_a - (split_pos + 200)) <= 5 and abs(qpos_b - (split_pos + 200)) <= 5


def test_unaligned_segments():
    """Segments are gaps between records adjacent on the query, at least the minimum length."""
    df = pl.DataFrame({
        'qry_id': ['q1', 'q1', 'q1', 'q1', 'q1', 'q2', 'q2'],
        'qry_pos': [0, 1000, 1030, 1100, 5000, 100, 600],
        'qry_end': [900, 1030, 1080, 2000, 6000, 500, 700],
        'align_index': [0, 1, 2, 3, 4, 5, 6],
    })

    # Untrimmed records may overlap on the query: a contained record (index 7) does not split the gap after record 3,
    # and a record overlapping record 3 (index 8) starts the gap at its end.
    df = pl.concat([
        df,
        pl.DataFrame({'qry_id': ['q1', 'q1'], 'qry_pos': [1200, 1950], 'qry_end': [1300, 2050], 'align_index': [7, 8]}),
    ])

    df_seg = remap.get_unaligned_segments(df, min_len=50)

    assert df_seg.schema == pl.Schema(remap.UNALIGNED_SEGMENT_SCHEMA)
    assert df_seg.rows() == [
        ('q1', 900, 1000),
        ('q1', 2050, 5000),
        ('q2', 500, 600),
    ]

    # Gap of 20 bp (1080-1100) is shorter than the minimum, and query ends are not segments
    assert remap.get_unaligned_segments(df, min_len=101).rows() == [('q1', 2050, 5000)]


def test_map_unaligned(data):
    """Unaligned segments are mapped and added to the untrimmed table, and query-trimming the table trims them."""
    max_index = data.df_none['align_index'].max()

    df_none, df_seg = remap.map_unaligned(
        df_none=data.df_none,
        qry_fa_filename=data.qry_fa,
        df_qry_fai=data.df_qry_fai,
        align_seed=data.seed(),
        min_mapq=MIN_MAPQ,
    )

    # Segments and their status ("short" is below the minimum length)
    seg_status = {
        name: df_seg.filter(pl.col('qry_pos') == data.seg_pos[name][0]).row(0, named=True)
        for name in data.segments if name != 'short'
    }

    assert df_seg.height == len(data.segments) - 1
    # Two-copy segment: alignments below the minimum MAPQ are not added
    assert {name: row['status'] for name, row in seg_status.items()} == {
        'uniq_fwd': 'MAPPED', 'uniq_rev': 'MAPPED', 'novel': 'NO_HIT', 'repeat': 'SKIP_REP', 'split': 'MAPPED',
        'multi': 'LOW_MAPQ',
    }
    assert seg_status['multi']['n_record'] == 0
    assert seg_status['split']['n_record'] == 2

    for name, row in seg_status.items():
        assert (row['qry_pos'], row['qry_end']) == data.seg_pos[name]

    # New records
    df_new = df_none.filter(pl.col('alignment_source') == const.ALIGNMENT_SOURCE_UNALIGNED).sort('qry_pos')

    assert df_none.height == data.df_none.height + df_new.height
    assert set(df_none.columns) == set(data.df_none.columns)
    assert df_none.schema == data.df_none.schema
    assert sorted(df_new['align_index'].to_list()) == list(range(max_index + 1, max_index + 1 + df_new.height))
    assert (df_none.filter(pl.col('alignment_source') != const.ALIGNMENT_SOURCE_UNALIGNED)['alignment_source']
            == const.ALIGNMENT_SOURCE_ALIGNER).all()

    rec = [
        (row['chrom'], row['pos'], row['end'], row['qry_pos'], row['qry_end'], row['is_rev'])
        for row in df_new.iter_rows(named=True)
    ]

    fwd_pos, fwd_end = data.seg_pos['uniq_fwd']
    rev_pos, rev_end = data.seg_pos['uniq_rev']
    split_pos, split_end = data.seg_pos['split']

    assert rec[:2] == [
        ('chr2', 50_000, 50_500, fwd_pos, fwd_end, False),
        ('chr2', 70_000, 70_300, rev_pos, rev_end, True),
    ]

    # Split segment: two records meeting on the query
    _check_split(rec[2:], split_pos, split_end)

    # Query trimming: new records are trimmed only against records from the same segment, and other records are
    # trimmed as they were without the new records.
    df_qry = trim_alignments_qry(df_none, data.df_qry_fai)

    df_new_qry = df_qry.filter(pl.col('alignment_source') == const.ALIGNMENT_SOURCE_UNALIGNED).sort('qry_pos')

    assert df_qry.height == data.df_qry.height + df_new.height
    assert df_new_qry['align_index'].to_list() == df_new['align_index'].to_list()
    assert (
        df_qry.filter(pl.col('alignment_source') != const.ALIGNMENT_SOURCE_UNALIGNED)
        .drop('qry_order').sort('align_index')
        .equals(data.df_qry.drop('qry_order').sort('align_index'))
    )

    _check_split(
        [
            (row['chrom'], row['pos'], row['end'], row['qry_pos'], row['qry_end'], row['is_rev'])
            for row in df_new_qry.iter_rows(named=True)
        ][2:],
        split_pos, split_end, trimmed=True
    )

    assert df_new['filter'].to_list() == [[], [], [], []]
    assert df_new['flags'].to_list()[:2] == [0, 16]
    assert sorted(df_new['flags'].to_list()[2:]) == [0, 2048]  # Second record of one segment is supplementary

    # Records are valid and features are computed
    for row in df_new.iter_rows(named=True):
        check_record(row, data.df_qry_fai)

    check_matched_bases(df_new, data.ref_fa, data.qry_fa)

    # Exact matches (default score model: 2 per matching base)
    assert (df_new['score'] == 2 * (df_new['qry_end'] - df_new['qry_pos'])).all()
    assert (df_new['qry_prop'] > 0).all() and (df_new['match_prop'] == 1.0).all()

    # Query order follows query position in both tables
    for df in (df_none, df_qry):
        df_sort = df.sort('qry_pos')
        assert df_sort['qry_order'].to_list() == list(range(df.height))


def test_map_unaligned_none(data):
    """The table is unchanged when no segment maps."""
    df_none, df_seg = remap.map_unaligned(
        df_none=data.df_none,
        qry_fa_filename=data.qry_fa,
        df_qry_fai=data.df_qry_fai,
        align_seed=data.seed(),
        min_len=1000,  # Longer than every segment
    )

    assert df_seg.height == 0
    assert df_none.equals(data.df_none)


def test_map_unaligned_segments(data):
    """Given segments are mapped as they are when all segments are mapped."""
    kwargs = dict(
        qry_fa_filename=data.qry_fa, df_qry_fai=data.df_qry_fai, align_seed=data.seed(), min_mapq=MIN_MAPQ,
    )

    df_all, df_seg_all = remap.map_unaligned(df_none=data.df_none, **kwargs)
    assert df_seg_all.schema == pl.Schema(remap.UNALIGNED_STATUS_SCHEMA)

    subset = [data.seg_pos[name] for name in ('uniq_fwd', 'split')]
    df_subset = df_seg_all.filter(
        pl.struct('qry_pos', 'qry_end').is_in([{'qry_pos': p, 'qry_end': e} for p, e in subset])
    )

    df_none, df_seg = remap.map_unaligned(
        df_none=data.df_none, segments=df_subset.select(remap.UNALIGNED_SEGMENT_SCHEMA.keys()), **kwargs
    )

    assert df_seg.equals(df_subset)

    # Records of the given segments are the same (indexes differ)
    def mapped(df):
        return _rows(df.filter(pl.col('alignment_source') == const.ALIGNMENT_SOURCE_UNALIGNED))

    in_subset = [row for row in mapped(df_all) if any(p <= row[3] and row[4] <= e for p, e in subset)]
    assert len(in_subset) == 3
    assert mapped(df_none) == in_subset


def test_map_insertions(data):
    """Insertions are mapped in query orientation and linked to the insertion."""
    fwd_pos, fwd_end = data.seg_pos['uniq_fwd']
    rev_pos, rev_end = data.seg_pos['uniq_rev']
    split_pos, split_end = data.seg_pos['split']

    def ins(var_id, qry_pos, qry_end, qry_rev, align_index, vartype='INS', site=('chr1', 1000)):
        seq = data.qry[qry_pos:qry_end]
        return {
            'id': var_id, 'vartype': vartype, 'varlen': qry_end - qry_pos, 'chrom': site[0], 'pos': site[1],
            'qry_id': 'q1', 'qry_pos': qry_pos, 'qry_end': qry_end, 'qry_rev': qry_rev, 'align_source': [align_index],
            'seq': rev_compl(seq) if qry_rev else seq,  # Reference orientation
        }

    df_ins = pl.DataFrame([
        ins('ins_fwd', fwd_pos, fwd_end, False, 0),
        ins('ins_fwd_dup', fwd_pos, fwd_end, False, 5),  # Same bases called on another record
        ins('ins_rev', rev_pos, rev_end, True, 1),  # Called on a reverse-complemented record
        ins('ins_split', split_pos, split_end, False, 2),
        # Two identical reference copies (chr2:30,000-30,400 and 60,000-60,400; MAPQ 0): the copy nearest the
        # insertion site is used.
        ins('ins_multi_a', *data.seg_pos['multi'], False, 3, site=('chr2', 30_400)),
        ins('ins_multi_b', *data.seg_pos['multi'], False, 6, site=('chr2', 60_000)),
        ins('ins_short', fwd_pos, fwd_pos + 40, False, 0),  # Shorter than the minimum length
        ins('del', fwd_pos, fwd_pos + 1, False, 0, vartype='DEL'),
    ]).with_row_index('var_index')

    start_index = 100

    df_rec, df_status = remap.map_insertions(
        df_ins=df_ins,
        df_qry_fai=data.df_qry_fai,
        align_seed=data.seed(),
        start_index=start_index,
        df_table=data.df_none.head(0),
        min_mapq=MIN_MAPQ,
    )

    assert df_rec.columns == data.df_none.columns + list(remap.INS_LINK_SCHEMA.keys())
    assert (df_rec['alignment_source'] == const.ALIGNMENT_SOURCE_INS).all()
    assert sorted(df_rec['align_index'].to_list()) == list(range(start_index, start_index + df_rec.height))

    assert sorted(df_status['var_id'].to_list()) == [
        'ins_fwd', 'ins_fwd_dup', 'ins_multi_a', 'ins_multi_b', 'ins_rev', 'ins_split'
    ]
    assert (df_status['status'] == 'MAPPED').all()

    # Remapped insertion records below the minimum MAPQ are kept with the MAPQ filter. Of two equally scoring copies,
    # the one nearest the insertion site is used, and the record keeps the primary alignment's MAPQ and flags.
    df_multi = df_rec.filter(pl.col('var_id').str.starts_with('ins_multi')).sort('var_id')
    assert df_multi.select('var_id', 'chrom', 'pos', 'end', 'is_rev', 'flags').rows() == [
        ('ins_multi_a', 'chr2', 30_000, 30_400, False, 0),
        ('ins_multi_b', 'chr2', 60_000, 60_400, False, 0),
    ]
    assert df_multi['filter'].to_list() == [['MAPQ'], ['MAPQ']]
    assert (df_multi['mapq'] < MIN_MAPQ).all()

    for row in df_multi.iter_rows(named=True):
        check_record(row, data.df_qry_fai)

    check_matched_bases(df_multi, data.ref_fa, data.qry_fa)

    df_rec = df_rec.filter(~pl.col('var_id').str.starts_with('ins_multi'))
    assert (df_rec['filter'].list.len() == 0).all()

    rec = sorted(
        (row['var_id'], row['var_align_index'], row['chrom'], row['pos'], row['end'], row['qry_pos'], row['qry_end'],
         row['is_rev'])
        for row in df_rec.iter_rows(named=True)
    )

    # The reverse-record insertion is mapped as it is in the query: the reverse complement of chr2:70,000-70,300
    assert rec[:3] == [
        ('ins_fwd', 0, 'chr2', 50_000, 50_500, fwd_pos, fwd_end, False),
        ('ins_fwd_dup', 5, 'chr2', 50_000, 50_500, fwd_pos, fwd_end, False),
        ('ins_rev', 1, 'chr2', 70_000, 70_300, rev_pos, rev_end, True),
    ]

    assert [r[:2] for r in rec[3:]] == [('ins_split', 2), ('ins_split', 2)]
    _check_split([r[2:] for r in rec[3:]], split_pos, split_end, trimmed=True)

    for row in df_rec.iter_rows(named=True):
        assert (row['var_qry_pos'], row['var_qry_end']) == (
            data.seg_pos[{'ins_fwd': 'uniq_fwd', 'ins_fwd_dup': 'uniq_fwd', 'ins_rev': 'uniq_rev',
                          'ins_split': 'split'}[row['var_id']]]
        )
        check_record(row, data.df_qry_fai)

    check_matched_bases(df_rec, data.ref_fa, data.qry_fa)


def test_map_insertions_repeat(data):
    """Repetitive insertions are not mapped."""
    qry_pos, qry_end = data.seg_pos['repeat']

    df_ins = pl.DataFrame([{
        'id': 'ins_rep', 'vartype': 'INS', 'varlen': qry_end - qry_pos, 'chrom': 'chr1', 'pos': 1000, 'qry_id': 'q1',
        'qry_pos': qry_pos, 'qry_end': qry_end, 'qry_rev': False, 'align_source': [0], 'seq': data.qry[qry_pos:qry_end],
    }]).with_row_index('var_index')

    df_rec, df_status = remap.map_insertions(
        df_ins=df_ins, df_qry_fai=data.df_qry_fai, align_seed=data.seed(), start_index=0,
        df_table=data.df_none.head(0),
    )

    assert df_rec.height == 0
    assert df_rec.columns == data.df_none.columns + list(remap.INS_LINK_SCHEMA.keys())
    assert df_status['status'].to_list() == ['SKIP_REP']


def _site_hit(seq_index: int, pos: int, end: int, is_rev: bool, is_primary: bool, score: float = 100.0) -> dict:
    """Hit for :func:`remap._place_near_site` (query bases 0-100)."""
    return {
        'seq_index': seq_index, 'chrom': 'chr1', 'pos': pos, 'end': end, 'qry_pos': 0, 'qry_end': 100,
        'is_rev': is_rev, 'is_primary': is_primary, 'mapq': 30 if is_primary else 0, 'score': score,
        'identity': 1.0, 'match_bp': 100, 'block_bp': 100, 'n_seed': None, 'n_seed_rep': None, 'n_ref_seed': None,
        'n_anchor': None, 'align_ops': {'op_code': [op.EQ], 'op_len': [100]},
    }


def test_place_near_site():
    """Equally scoring alternatives in the same orientation nearest the site (by alignment end) replace primaries."""
    hit_schema = {'seq_index': pl.Int64} | {
        col: dtype for col, dtype in SEED_HIT_SCHEMA.items() if col != 'qry_id'
    }

    site = 10_000

    df_hit = pl.DataFrame([
        _site_hit(0, 50_000, 50_100, False, True),          # Primary, far from the site
        _site_hit(0, site - 100, site, True, False),        # Ends at the site, other orientation
        _site_hit(0, site - 40, site + 60, False, False),   # Contains the site, ends 40 and 60 bp from it
        _site_hit(0, site + 10, site + 110, False, False),  # Starts 10 bp from the site
        _site_hit(0, site, site + 100, False, False, score=90.0),  # Starts at the site, lower score
    ], schema=hit_schema, orient='row')

    df_site = pl.DataFrame({'seq_index': [0], '_site_chrom': ['chr1'], '_site_pos': [site]})

    df = remap._place_near_site(df_hit, df_site)

    assert df.height == 1
    row = df.row(0, named=True)
    assert (row['pos'], row['end'], row['is_rev']) == (site + 10, site + 110, False)
    assert (row['mapq'], row['is_primary']) == (30, True)  # Kept from the primary

    # Without same-orientation alternatives, the primary is kept even if an inverted copy is at the site
    df = remap._place_near_site(df_hit.head(2), df_site)
    assert df.select('pos', 'is_rev').rows() == [(50_000, False)]


def test_trim_overlapping(data):
    """Records overlapping on the query are trimmed, other records are unchanged."""
    row = data.df_none.row(0, named=True)  # First flank: query 0-20,000, chr1:10,000-30,000
    qry_len = len(data.qry)

    assert (row['qry_pos'], row['qry_end'], row['pos']) == (0, 20_000, 10_000)

    # Two pieces of the first flank overlapping by 1 kbp: query 0-15,000 and 14,000-20,000
    rec_a = row | {
        'end': 25_000, 'qry_end': 15_000,
        'align_ops': op.arr_to_row(np.array([[op.EQ, 15_000], [op.H, qry_len - 15_000]])),
    }
    rec_b = row | {
        'pos': 24_000, 'qry_pos': 14_000, 'align_index': 999, 'flags': 2048,
        'align_ops': op.arr_to_row(np.array([[op.H, 14_000], [op.EQ, 6_000], [op.H, qry_len - 20_000]])),
    }

    df_ovl = FeatureGenerator(features=None, force_all=True)(
        pl.DataFrame([rec_a, rec_b], schema=data.df_none.schema), data.df_qry_fai
    ).select(data.df_none.columns)

    df_trim = remap._trim_overlapping(df_ovl, data.df_qry_fai, None)

    assert df_trim.height == 2
    assert df_trim['qry_end'][0] <= df_trim['qry_pos'][1]
    assert (df_trim['qry_end'] - df_trim['qry_pos']).sum() == 20_000

    for rec in df_trim.iter_rows(named=True):
        check_record(rec, data.df_qry_fai)

    check_matched_bases(df_trim, data.ref_fa, data.qry_fa)

    # Non-overlapping records are returned unchanged
    df = data.df_none.head(3)
    assert remap._trim_overlapping(df, data.df_qry_fai, None).equals(df)

    # With a group column, only records in the same group are trimmed against each other
    df_grp = df_ovl.with_columns(pl.Series('seq_index', [0, 1]))
    assert remap._trim_overlapping(df_grp, data.df_qry_fai, None, group='seq_index').equals(df_grp)

    df_grp = df_ovl.with_columns(pl.Series('seq_index', [0, 0]))
    df_trim_grp = remap._trim_overlapping(df_grp, data.df_qry_fai, None, group='seq_index')
    assert df_trim_grp.drop('seq_index').equals(df_trim)


def _rows(df: pl.DataFrame) -> list[tuple]:
    """Get the coordinates and source of records in query order."""
    return df.sort('qry_pos').select('chrom', 'pos', 'end', 'qry_pos', 'qry_end', 'alignment_source').rows()


def test_map_and_extend_repeat(tmp_path):
    """A repeat at the edge of a record keeps unaligned sequence from mapping until the record is extended through it.

    The left record stops before a consensus copy of a repeat element that follows it in the reference (40 diverged
    copies elsewhere). The unaligned sequence is the repeat copy and 200 bp of unique sequence from chr2. Most of its
    minimizers are repetitive, so it is not mapped. Extending the left record through the repeat leaves the unique
    sequence, which maps in the second round.
    """
    rng = np.random.default_rng(31)

    element = _rand(rng, 300)
    chr1 = _repeat_chrom(rng, 120_000, element, np.arange(40_000, 119_000, 1_500))
    chr1[20_000:20_300] = list(element)
    chr1 = ''.join(chr1)
    chr2 = _rand(rng, 30_000)

    qry = chr1[:20_300] + chr2[10_000:10_200] + chr1[30_000:40_000]

    inputs = _Inputs(tmp_path, {'chr1': chr1, 'chr2': chr2}, qry)

    df_none = inputs.align_table([(0, 0, 20_000), (30_000, 20_500, 10_000)])

    df_mapped, df_merge, df_seg = map_and_extend(
        df_none, pl.DataFrame([], schema=MERGE_TABLE_SCHEMA), inputs.ref_fa, inputs.qry_fa, inputs.df_qry_fai,
        align_seed=inputs.seed(), min_mapq=MIN_MAPQ,
    )

    # Round 1: mostly repeat. Round 2: the unique sequence left after extending through the repeat.
    assert df_seg.select('round', 'qry_pos', 'qry_end', 'status').rows() == [
        (1, 20_000, 20_500, 'SKIP_REP'),
        (2, 20_300, 20_500, 'MAPPED'),
    ]

    # The left record is extended through the repeat, the right record is not. The mapped record has no unaligned
    # sequence next to it.
    assert sorted(df_merge['status'].to_list()) == ['EXTENDED', 'SHORT']

    assert _rows(df_mapped) == [
        ('chr1', 0, 20_300, 0, 20_300, const.ALIGNMENT_SOURCE_EXTEND),
        ('chr2', 10_000, 10_200, 20_300, 20_500, const.ALIGNMENT_SOURCE_UNALIGNED),
        ('chr1', 30_000, 40_000, 20_500, 30_500, const.ALIGNMENT_SOURCE_ALIGNER),
    ]

    check_matched_bases(df_mapped, inputs.ref_fa, inputs.qry_fa)


def test_map_before_extend(tmp_path):
    """Unaligned sequence is mapped before records next to it are extended into a paralog of it.

    The unaligned sequence is 1 kbp of unique chr2 sequence. The reference between the two records on chr1 is a copy of
    it with 10% SNVs, which both records extend into without mapping. Mapping first places it on chr2 and leaves no
    unaligned sequence to extend into.
    """
    rng = np.random.default_rng(32)

    chr2 = _rand(rng, 30_000)
    uniq = chr2[10_000:11_000]
    chr1 = _rand(rng, 40_000)
    chr1 = chr1[:20_000] + _mutate(uniq, rng, 0.1) + chr1[21_000:]

    qry = chr1[:20_000] + uniq + chr1[21_000:31_000]

    inputs = _Inputs(tmp_path, {'chr1': chr1, 'chr2': chr2}, qry)

    df_none = inputs.align_table([(0, 0, 20_000), (21_000, 21_000, 10_000)])

    df_merge = pl.DataFrame([], schema=MERGE_TABLE_SCHEMA)

    # Extension without mapping aligns the unaligned sequence to the paralog
    _, df_merge_ext = extend_alignments(df_none, df_merge, inputs.ref_fa, inputs.qry_fa, inputs.df_qry_fai)
    assert df_merge_ext['status'].to_list() == ['EXTENDED', 'EXTENDED']

    # Mapping first
    df_mapped, df_merge_mapped, df_seg = map_and_extend(
        df_none, df_merge, inputs.ref_fa, inputs.qry_fa, inputs.df_qry_fai, align_seed=inputs.seed(),
        min_mapq=MIN_MAPQ,
    )

    assert df_seg.select('round', 'qry_pos', 'qry_end', 'status').rows() == [(1, 20_000, 21_000, 'MAPPED')]
    assert df_merge_mapped.height == 0

    assert _rows(df_mapped) == [
        ('chr1', 0, 20_000, 0, 20_000, const.ALIGNMENT_SOURCE_ALIGNER),
        ('chr2', 10_000, 11_000, 20_000, 21_000, const.ALIGNMENT_SOURCE_UNALIGNED),
        ('chr1', 21_000, 31_000, 21_000, 31_000, const.ALIGNMENT_SOURCE_ALIGNER),
    ]

    check_matched_bases(df_mapped, inputs.ref_fa, inputs.qry_fa)
