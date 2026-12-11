"""Tests for seeding query sequences against a reference index (pav3.aligner.seed)."""

from pathlib import Path

from agglovar.align import op
from agglovar.align.score import get_score_model
import mappy
import numpy as np
import polars as pl
import pysam
import pytest

from pav3.aligner import _seed_kernel as kernel
from pav3.aligner.mmi import build_mmi, check_mmi, read_mmi_minimizers
from pav3.aligner.seed import (
    REF_SEED_SCHEMA, SEED_HIT_SCHEMA, SEED_SCHEMA, SEED_SUMMARY_SCHEMA, AlignSeed, MinimizerOcc,
)

_BASES = np.array(list('ACGT'))


def _rand(rng: np.random.Generator, n: int) -> str:
    return ''.join(rng.choice(_BASES, n))


def _mutate(seq: str, rng: np.random.Generator, rate: float) -> str:
    """Add SNVs at a rate."""
    seq = list(seq)
    for i in np.flatnonzero(rng.random(len(seq)) < rate):
        seq[i] = 'ACGT'[('ACGT'.index(seq[i]) + int(rng.integers(1, 4))) % 4]
    return ''.join(seq)


class _Genome:
    """Reference with a 300 bp repeat element ("mobile element") in 40 diverged copies on chr1."""

    def __init__(self, path: Path):
        rng = np.random.default_rng(5)

        self.me = _rand(rng, 300)
        chr1 = list(_rand(rng, 300_000))

        self.me_pos = sorted(int(p) for p in rng.choice(np.arange(1000, 299_000, 1000), 40, replace=False))

        for p in self.me_pos:
            chr1[p:p + 300] = list(_mutate(self.me, rng, 0.03))

        self.chr1 = ''.join(chr1)
        self.chr2 = _rand(rng, 100_000)

        self.fa = str(path / 'ref.fa')

        with open(self.fa, 'w') as out_file:
            out_file.write(f'>chr1\n{self.chr1}\n>chr2\n{self.chr2}\n')

        pysam.faidx(self.fa)

        self.mmi = str(path / 'ref.mmi')
        build_mmi(self.fa, self.mmi)

        # Unique source segments (not overlapping element copies)
        self.uniq_pos = next(
            p for p in range(200_123, 290_000, 997) if all(abs(p - me) > 700 for me in self.me_pos)
        )
        self.rev_pos = next(
            p for p in range(50_017, 120_000, 997) if all(abs(p - me) > 700 for me in self.me_pos)
        )

        self.queries = {
            'me_new': _mutate(self.me, rng, 0.02),
            'dup_uniq': _mutate(self.chr1[self.uniq_pos:self.uniq_pos + 300], rng, 0.01),
            'dup_rev': mappy.revcomp(_mutate(self.chr1[self.rev_pos:self.rev_pos + 300], rng, 0.01)),
            'chimera': (
                _mutate(self.chr1[self.uniq_pos:self.uniq_pos + 150], rng, 0.01) + _mutate(self.me, rng, 0.02)
            ),
            'novel': _rand(rng, 300),
        }


@pytest.fixture(scope='module')
def genome(tmp_path_factory) -> _Genome:
    return _Genome(tmp_path_factory.mktemp('seed_genome'))


@pytest.mark.parametrize('k, w', [(19, 10), (15, 5), (19, 19), (21, 11), (11, 1), (28, 3)])
def test_sketch_matches_index(tmp_path, k, w):
    """Minimizers are identical to the minimizers minimap2 stores in an index (hash, position, and strand)."""
    rng = np.random.default_rng(3)

    seq = ''.join([
        _rand(rng, 3000), 'A' * 50, 'NNNNN', _rand(rng, 500).lower(), 'ACGT' * 40, 'N',
        ''.join(rng.choice(['A', 'C'], 300)), 'GAATTC' * 30, _rand(rng, 2000),
    ])

    fa = tmp_path / 'r.fa'
    fa.write_text(f'>s\n{seq}\n')

    mmi = tmp_path / 'r.mmi'
    build_mmi(fa, mmi, k=k, w=w)

    df_index = read_mmi_minimizers(mmi).select('hash', 'pos', 'is_rev').sort('pos', 'hash')

    hashes, last_base, strand = kernel.sketch(kernel.encode_seq(seq), w, k)
    df_sketch = pl.DataFrame({'hash': hashes, 'pos': last_base - k + 1, 'is_rev': strand.astype(bool)})

    assert df_index.height > 0
    assert df_sketch.sort('pos', 'hash').equals(df_index)


def test_occ_table(genome, tmp_path):
    """Occurrence counts equal the occurrences in the index, and tables save and load."""
    df_index = read_mmi_minimizers(genome.mmi).group_by('hash').len('count')

    occ_all = MinimizerOcc.from_mmi(genome.mmi, min_occ=1)
    occ = MinimizerOcc.from_mmi(genome.mmi)

    assert occ_all.n_minimizer == occ.n_minimizer == df_index.height
    assert occ_all.n_occ == occ.n_occ == df_index['count'].sum()
    assert occ_all.hash.shape[0] == df_index.height
    assert occ.hash.shape[0] == (df_index['count'] >= 2).sum()

    hashes = df_index['hash'].to_numpy()
    count = df_index['count'].to_numpy()

    assert np.array_equal(occ_all.lookup(hashes), count)
    assert np.array_equal(occ.lookup(hashes), np.where(count >= 2, count, 0))
    assert np.array_equal(occ.lookup(np.array([np.uint64(2**40 + 12345)])), [0])  # Not in the index

    # mid_occ: one more than the count at the (1 - 2e-4) quantile of distinct minimizers (minimap2)
    srt = np.sort(count)
    assert occ.mid_occ == max(int(srt[int((1 - 2e-4) * srt.shape[0])]) + 1, 2)

    # Save and load
    occ.save(tmp_path / 'occ.npz')
    occ_load = MinimizerOcc.load(tmp_path / 'occ.npz')

    assert occ_load == occ
    assert np.array_equal(occ_load.hash, occ.hash) and np.array_equal(occ_load.count, occ.count)

    with pytest.raises(ValueError, match='min_occ'):
        MinimizerOcc.from_mmi(genome.mmi, min_occ=3)


def test_summary(genome):
    """Repeat element queries are made of repetitive minimizers, unique and novel queries are not."""
    seed = AlignSeed(genome.mmi, rep_occ=10)
    df = seed.summary(genome.queries)

    assert df.schema == pl.Schema(SEED_SUMMARY_SCHEMA)
    assert seed._aligner is None  # Summaries do not load the mappy index

    row = {r['qry_id']: r for r in df.iter_rows(named=True)}

    assert row['me_new']['n_seed_rep'] / row['me_new']['n_seed'] > 0.8
    assert row['me_new']['occ_med'] >= 10
    assert row['me_new']['qry_bp_rep'] > 250

    for qry_id in ('dup_uniq', 'dup_rev', 'novel'):
        assert row[qry_id]['n_seed'] > 30
        assert row[qry_id]['n_seed_rep'] == 0 and row[qry_id]['qry_bp_rep'] == 0

    assert 100 < row['chimera']['qry_bp_rep'] <= 300  # Element half only

    df_seed = seed.seeds(genome.queries['me_new'], qry_id='me_new')

    assert df_seed.schema == pl.Schema(SEED_SCHEMA)
    assert df_seed.height == row['me_new']['n_seed']
    assert (df_seed['qry_end'] - df_seed['qry_pos'] == seed.k).all()


def _check_hits(df: pl.DataFrame, genome: _Genome, score_model) -> None:
    """Check hit coordinates, operations, and scores against the sequences."""
    seq = {'chr1': genome.chr1, 'chr2': genome.chr2}

    for row in df.iter_rows(named=True):
        op_arr = op.row_to_arr(row)

        ref_bp = op_arr[np.isin(op_arr[:, 0], [op.EQ, op.X, op.D]), 1].sum()
        qry_bp = op_arr[np.isin(op_arr[:, 0], [op.EQ, op.X, op.I]), 1].sum()

        assert ref_bp == row['end'] - row['pos']
        assert qry_bp == row['qry_end'] - row['qry_pos']
        assert row['score'] == pytest.approx(score_model.score_op_arr(op_arr))

        qry = genome.queries[row['qry_id']][row['qry_pos']:row['qry_end']]
        qry = mappy.revcomp(qry) if row['is_rev'] else qry

        ref_i = row['pos']
        qry_i = 0

        for op_code, op_len in op_arr:
            if op_code == op.EQ:
                assert seq[row['chrom']][ref_i:ref_i + op_len] == qry[qry_i:qry_i + op_len]
            if op_code in (op.EQ, op.X, op.D):
                ref_i += op_len
            if op_code in (op.EQ, op.X, op.I):
                qry_i += op_len


def test_map(genome):
    """Unique duplications map to their source with unique anchors; repeat element hits have no anchors."""
    seed = AlignSeed(genome.mmi, rep_occ=10, n_threads=1)
    df = seed.map(genome.queries)

    assert df.schema == pl.Schema(SEED_HIT_SCHEMA)
    _check_hits(df, genome, get_score_model())

    by_qry = {qry_id: df.filter(pl.col('qry_id') == qry_id) for qry_id in genome.queries}

    # Unique source (forward and reverse)
    for qry_id, src_pos, is_rev in (('dup_uniq', genome.uniq_pos, False), ('dup_rev', genome.rev_pos, True)):
        hit = by_qry[qry_id].filter('is_primary').row(0, named=True)
        assert (hit['chrom'], hit['pos'], hit['is_rev']) == ('chr1', src_pos, is_rev)
        assert hit['mapq'] == 60 and hit['n_seed_rep'] == 0
        assert hit['n_anchor'] / hit['n_ref_seed'] > 0.5

    # Repeat element: many hits, few anchors (k-mers that are minimizers in one copy only)
    me_hits = by_qry['me_new']
    assert me_hits.height >= 5
    assert (me_hits['n_ref_seed'] > 40).all()
    assert (me_hits['n_anchor'] / me_hits['n_ref_seed'] < 0.1).all()
    assert (me_hits['n_seed_rep'] > 40).all()

    # Chimera: unique half anchored at the source, element half not anchored
    chimera = by_qry['chimera']
    uniq_hit = chimera.filter(pl.col('qry_end') <= 160)
    assert uniq_hit.height == 1 and uniq_hit['pos'][0] == genome.uniq_pos
    assert uniq_hit['n_anchor'][0] / uniq_hit['n_ref_seed'][0] > 0.5

    chimera_me = chimera.filter(pl.col('qry_pos') >= 140)
    assert chimera_me.height > 0 and (chimera_me['n_anchor'] / chimera_me['n_ref_seed'] < 0.1).all()

    # Novel: no hits
    assert by_qry['novel'].height == 0

    # Without seed counts
    seed_cols = ['n_seed', 'n_seed_rep', 'n_ref_seed', 'n_anchor']
    df_no_stats = seed.map(genome.queries, seed_stats=False)
    assert df_no_stats.drop(seed_cols).equals(df.drop(seed_cols))
    assert all(df_no_stats[col].is_null().all() for col in seed_cols)


@pytest.mark.parametrize('use_fa', [False, True])
def test_map_threads(genome, use_fa):
    """Threaded mapping gives the same hits in the same order, with anchors read from the index or the FASTA."""
    queries = [(f'{qry_id}_{i}', seq) for i in range(20) for qry_id, seq in genome.queries.items()]
    ref_fa = genome.fa if use_fa else None

    seed = AlignSeed(genome.mmi, rep_occ=10, ref_fa_filename=ref_fa, n_threads=1)
    seed_threads = AlignSeed(genome.mmi, rep_occ=10, ref_fa_filename=ref_fa, n_threads=4)

    df = seed.map(queries)
    assert df.height > 0
    assert seed_threads.map(queries).equals(df)

    win_pos, win_end = genome.uniq_pos - 30_000, genome.uniq_pos + 30_000
    df_local = seed.map_local(queries, 'chr1', win_pos, win_end)
    assert df_local.height > 0
    assert seed_threads.map_local(queries, 'chr1', win_pos, win_end).equals(df_local)


def test_map_local(genome):
    """Local hits of a repeat element near a locus have no unique anchors; a local unique source does."""
    seed = AlignSeed(genome.mmi, rep_occ=10, ref_fa_filename=genome.fa)

    win_pos, win_end = genome.uniq_pos - 30_000, genome.uniq_pos + 30_000
    df = seed.map_local(genome.queries, 'chr1', win_pos, win_end)

    assert seed._aligner is None  # Window sequence from the FASTA, mappy index not loaded
    _check_hits(df, genome, get_score_model())

    assert ((df['pos'] >= win_pos) & (df['end'] <= win_end)).all()

    me_hits = df.filter(pl.col('qry_id') == 'me_new')
    n_copies = sum(win_pos <= p and p + 300 <= win_end for p in genome.me_pos)

    assert n_copies > 0 and me_hits.height > 0
    assert (me_hits['identity'] > 0.9).all()  # Looks like a local source...
    assert (me_hits['n_anchor'] / me_hits['n_ref_seed'] < 0.1).all()  # ...but little sequence unique to this location

    hit = df.filter((pl.col('qry_id') == 'dup_uniq') & pl.col('is_primary')).row(0, named=True)
    assert hit['pos'] == genome.uniq_pos and hit['n_anchor'] / hit['n_ref_seed'] > 0.5

    # Window from the index (loads mappy) gives the same hits
    seed_idx = AlignSeed(genome.mmi, rep_occ=10)
    assert seed_idx.map_local(genome.queries, 'chr1', win_pos, win_end).equals(df)

    with pytest.raises(ValueError, match='Unknown reference sequence'):
        seed.map_local(genome.queries, 'chrZ', 0, 100)

    with pytest.raises(ValueError, match='Empty reference window'):
        seed.map_local(genome.queries, 'chr1', 500, 500)


def test_ref_seeds(genome):
    """Reference minimizers of a hit reproduce its "n_ref_seed" and "n_anchor" counts."""
    seed = AlignSeed(genome.mmi, rep_occ=10, ref_fa_filename=genome.fa)
    df_hit = seed.map(genome.queries)

    for hit in df_hit.iter_rows(named=True):
        df_ref = seed.ref_seeds(hit['chrom'], hit['pos'], hit['end'], hit['align_ops'])

        assert df_ref.schema == pl.Schema(REF_SEED_SCHEMA)
        assert df_ref.height == hit['n_ref_seed']
        assert df_ref['is_anchor'].sum() == hit['n_anchor']
        assert (df_ref['occ'] >= 1).all()
        assert ((df_ref['pos'] >= hit['pos']) & (df_ref['end'] <= hit['end'])).all()
        assert (df_ref['is_anchor'] == (df_ref['is_exact'] & (df_ref['occ'] == 1))).all()

    # Unique source: most reference minimizers are anchors; array alignment operations give the same table
    hit = df_hit.filter((pl.col('qry_id') == 'dup_uniq') & pl.col('is_primary')).row(0, named=True)
    df_ref = seed.ref_seeds(hit['chrom'], hit['pos'], hit['end'], hit['align_ops'])
    assert df_ref['is_anchor'].mean() > 0.5
    assert seed.ref_seeds(hit['chrom'], hit['pos'], hit['end'], op.row_to_arr(hit['align_ops'])).equals(df_ref)

    # Without an alignment, occurrence only
    df_occ = seed.ref_seeds(hit['chrom'], hit['pos'], hit['end'])
    assert df_occ.drop('is_exact', 'is_anchor').equals(df_ref.drop('is_exact', 'is_anchor'))
    assert df_occ['is_exact'].is_null().all() and df_occ['is_anchor'].is_null().all()

    with pytest.raises(ValueError, match='Unknown reference sequence'):
        seed.ref_seeds('chrZ', 0, 100)

    with pytest.raises(ValueError, match='empty or outside'):
        seed.ref_seeds('chr1', 500, 500)


def test_inputs(genome):
    """Queries may be a sequence, pairs, a mapping, or a table; short queries have no seeds."""
    seed = AlignSeed(genome.mmi, rep_occ=10)
    seq = genome.queries['dup_uniq']

    df_pairs = seed.summary([('a', seq)])
    assert df_pairs.equals(seed.summary({'a': seq}))
    assert df_pairs.equals(seed.summary(pl.DataFrame({'qry_id': ['a'], 'seq': [seq]})))

    assert seed.map(seq)['qry_id'].to_list() == [None]

    df_short = seed.summary({'short': 'ACGT'})
    assert df_short.row(0, named=True)['n_seed'] == 0
    assert seed.map({'short': 'ACGT'}).height == 0


def test_errors(genome, tmp_path):
    """Invalid thresholds, mismatched tables, and homopolymer-compressed indexes are rejected."""
    with pytest.raises(ValueError, match='rep_occ'):
        AlignSeed(genome.mmi, rep_occ=1)

    # Table from another index
    other_fa = tmp_path / 'other.fa'
    other_fa.write_text(f'>chr1\n{genome.chr1[:50_000]}\n')
    other_mmi = tmp_path / 'other.mmi'
    build_mmi(other_fa, other_mmi)

    with pytest.raises(ValueError, match='does not match the index'):
        AlignSeed(genome.mmi, occ=MinimizerOcc.from_mmi(other_mmi))

    # Homopolymer-compressed index (flag set in the header)
    data = bytearray(Path(other_mmi).read_bytes())
    data[20] |= 0x1
    hpc_mmi = tmp_path / 'hpc.mmi'
    hpc_mmi.write_bytes(bytes(data))

    with pytest.raises(ValueError, match='homopolymer'):
        AlignSeed(hpc_mmi)

    with pytest.raises(ValueError, match='homopolymer'):
        check_mmi(hpc_mmi, {'chr1': 50_000})
