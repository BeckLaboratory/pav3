"""Tests for merging fragmented alignment records (pav3.align.merge).

Each test builds a reference and a query sequence, writes synthetic SAM records for alignment fragments (exact "="
operations outside the gaps), builds the untrimmed and query-trimmed alignment tables, and merges them.
"""

from pathlib import Path

from agglovar.align import op
from agglovar.align.score import get_score_model
import numpy as np
import polars as pl
import pysam
import pytest

from pav3 import const
from pav3.align.merge import (
    FILLED_LOCI_SCHEMA, find_merge_pairs, get_filled_loci, merge_alignments, merge_remapped, zdrop_score
)
from pav3.align.records import check_matched_bases, check_record
from pav3.align.tables import add_records, sam_to_align_table
from pav3.align.trim import trim_alignments_qry
from pav3.seq import rev_compl

MIN_MAPQ = 20


def _random_seq(rng: np.random.Generator, n: int) -> str:
    return ''.join(rng.choice(np.array(list('ACGT')), n))


def _snvs(seq: str, rng: np.random.Generator, n: int) -> str:
    """Add ``n`` SNVs at random positions."""
    seq = list(seq)
    for i in rng.choice(len(seq), n, replace=False):
        seq[i] = str(rng.choice([b for b in 'ACGT' if b != seq[i]]))
    return ''.join(seq)


class _Data:
    """Reference, query, and alignment fragments for one test."""

    def __init__(self, tmp_path: Path, ref_seq: str, qry_seq: str, is_rev: bool = False):
        """Write the reference and query FASTA files (the query is reverse complemented if ``is_rev``)."""
        self.tmp_path = tmp_path
        self.ref_seq = ref_seq
        self.qry_fwd = qry_seq  # Query in reference orientation
        self.is_rev = is_rev
        self.qry_seq = rev_compl(qry_seq) if is_rev else qry_seq
        self.records = []

        self.ref_fa = str(tmp_path / 'ref.fa')
        self.qry_fa = str(tmp_path / 'qry.fa')

        with open(self.ref_fa, 'w') as out_file:
            out_file.write(f'>chr1\n{ref_seq}\n')

        with open(self.qry_fa, 'w') as out_file:
            out_file.write(f'>q1\n{self.qry_seq}\n')

        pysam.faidx(self.ref_fa)
        pysam.faidx(self.qry_fa)

        self.df_qry_fai = pl.DataFrame({'qry_id': ['q1'], 'len': [len(qry_seq)]})
        self.df_filled = None

    def add(self, ref_pos: int, qa_pos: int, length: int, mapq: int = 60, chrom: str = 'chr1', is_rev=None):
        """Add an exact-match fragment (reference orientation coordinates of the query)."""
        assert self.ref_seq[ref_pos:ref_pos + length] == self.qry_fwd[qa_pos:qa_pos + length]
        is_rev = self.is_rev if is_rev is None else is_rev
        clip_l = qa_pos
        clip_r = len(self.qry_fwd) - qa_pos - length
        cigar = (f'{clip_l}H' if clip_l else '') + f'{length}=' + (f'{clip_r}H' if clip_r else '')
        flag = (16 if is_rev else 0) | (2048 if self.records else 0)
        self.records.append(f'q1\t{flag}\t{chrom}\t{ref_pos + 1}\t{mapq}\t{cigar}\t*\t0\t0\t*\t*\n')

    def tables(self) -> tuple[pl.DataFrame, pl.DataFrame]:
        """Get untrimmed and query-trimmed alignment tables."""
        sam_path = self.tmp_path / 'align.sam'
        with open(sam_path, 'w') as out_file:
            out_file.write('@HD\tVN:1.6\n')
            out_file.write(f'@SQ\tSN:chr1\tLN:{len(self.ref_seq)}\n')
            out_file.writelines(self.records)

        df_none = sam_to_align_table(sam_path=sam_path, df_qry_fai=self.df_qry_fai, min_mapq=MIN_MAPQ)
        df_qry = trim_alignments_qry(df_none, self.df_qry_fai)

        return df_none, df_qry

    def merge(self, **kwargs) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
        """Merge fragments and check merged records."""
        df_none, df_qry = self.tables()

        df_merged, df_merge = merge_alignments(
            df_none, df_qry, self.ref_fa, self.qry_fa, self.df_qry_fai, **kwargs
        )

        for row in df_merged.iter_rows(named=True):
            check_record(row, self.df_qry_fai)

        check_matched_bases(df_merged, self.ref_fa, self.qry_fa)

        self.df_filled = get_filled_loci(df_merge)
        _check_filled_loci(self.df_filled, df_none, df_merged, df_merge, len(self.qry_seq))

        return df_none, df_merged, df_merge


def _var_ops(row: dict, qry_len: int) -> list[tuple[int, int, int, int, int]]:
    """Get mismatch and gap operations of a record.

    :returns: A list of (op_code, ref_pos, ref_end, qry_pos, qry_end) with query coordinates in original orientation.
    """
    op_arr = op.row_to_arr(row)
    ref_pos = row['pos']
    qa_pos = int(op_arr[0, 1]) if op_arr[0, 0] in op.CLIP_SET else 0
    var_list = []

    for op_code, op_len in op_arr:
        if op_code in op.CLIP_SET:
            continue

        ref_len = op_len if op_code in (op.EQ, op.X, op.D) else 0
        qa_len = op_len if op_code in (op.EQ, op.X, op.I) else 0

        if op_code != op.EQ:
            if row['is_rev']:
                var_list.append((op_code, ref_pos, ref_pos + ref_len, qry_len - qa_pos - qa_len, qry_len - qa_pos))
            else:
                var_list.append((op_code, ref_pos, ref_pos + ref_len, qa_pos, qa_pos + qa_len))

        ref_pos += ref_len
        qa_pos += qa_len

    return var_list


def _check_filled_loci(
        df_filled: pl.DataFrame,
        df_none: pl.DataFrame,
        df_merged: pl.DataFrame,
        df_merge: pl.DataFrame,
        qry_len: int,
) -> None:
    """Check the filled-loci table against the pre-merge and merged tables.

    Fragments in these tests are exact matches, so every mismatch and gap in a merged record must be in a filled locus.
    """
    assert df_filled.schema == pl.Schema(FILLED_LOCI_SCHEMA)
    assert df_filled.height == (df_merge['status'] == 'MERGED').sum()

    pre = {row['align_index']: row for row in df_none.iter_rows(named=True)}
    merged = {row['align_index']: row for row in df_merged.iter_rows(named=True)}
    max_pre = df_none['align_index'].max()

    for locus in df_filled.iter_rows(named=True):
        row = merged[locus['align_index']]
        up, dn = pre[locus['flank_align_index']['up']], pre[locus['flank_align_index']['dn']]

        assert locus['align_index'] > max_pre
        assert locus['align_index'] not in pre
        assert up['align_index'] not in merged and dn['align_index'] not in merged
        assert up['qry_pos'] < dn['qry_pos']

        assert (locus['chrom'], locus['qry_id']) == (row['chrom'], row['qry_id'])
        assert row['pos'] <= locus['pos'] <= locus['end'] <= row['end']
        assert row['qry_pos'] <= locus['qry_pos'] <= locus['qry_end'] <= row['qry_end']

        # Filled locus is between the flanking records on the query
        assert up['qry_pos'] < locus['qry_pos'] and locus['qry_end'] < dn['qry_end']

    for row in df_merged.filter(pl.col('align_index') > max_pre).iter_rows(named=True):
        loci = df_filled.filter(pl.col('align_index') == row['align_index']).iter_rows(named=True)
        loci = list(loci)

        for _, ref_pos, ref_end, qry_pos, qry_end in _var_ops(row, qry_len):
            assert any(
                locus['pos'] <= ref_pos and ref_end <= locus['end']
                and locus['qry_pos'] <= qry_pos and qry_end <= locus['qry_end']
                for locus in loci
            ), f'Variant operation outside filled loci: ref={ref_pos}-{ref_end}, qry={qry_pos}-{qry_end}'


def _ops(row: dict) -> list[list[int]]:
    """Get operations without clipping."""
    return [list(map(int, o)) for o in op.row_to_arr(row) if o[0] not in op.CLIP_SET]


def _diverged_gap_case(rng: np.random.Generator) -> tuple[str, str, int]:
    """Get a reference and query with a diverged region containing a 120 bp deletion (query in ref orientation).

    :returns: Reference sequence, query sequence, and the reference position of the deletion.
    """
    ref_seq = _random_seq(rng, 3000)
    del_pos = 1400

    # Query: ref[0:1200] + diverged ref[1200:1400] + (deletion of ref[1400:1520]) + diverged ref[1520:1700] + ref[1700:]
    qry_seq = (
        ref_seq[:1200]
        + _snvs(ref_seq[1200:1400], rng, 14)
        + _snvs(ref_seq[1520:1700], rng, 12)
        + ref_seq[1700:]
    )

    return ref_seq, qry_seq, del_pos


@pytest.mark.parametrize('is_rev', [False, True])
def test_merge_diverged_gap(tmp_path, is_rev):
    """Two fragments around a diverged region with a deletion are merged into one record."""
    rng = np.random.default_rng(1)
    ref_seq, qry_seq, del_pos = _diverged_gap_case(rng)

    data = _Data(tmp_path, ref_seq, qry_seq, is_rev=is_rev)
    data.add(0, 0, 1200)                        # Fragment before the diverged region
    data.add(1700, 1200 + 200 + 180, 1300)      # Fragment after it

    df_none, df_merged, df_merge = data.merge()

    assert df_none.height == 2
    assert df_merged.height == 1
    assert df_merge['status'].to_list() == ['MERGED']

    row = df_merged.row(0, named=True)
    assert (row['pos'], row['end']) == (0, 3000)
    assert (row['qry_pos'], row['qry_end']) == (0, len(qry_seq))
    assert row['is_rev'] == is_rev
    assert row['align_index'] == df_none['align_index'].max() + 1
    assert row['filter'] == []
    assert df_merge['align_index'].to_list() == [row['align_index']]

    # Filled locus between the two fragments (upstream and downstream in query coordinates)
    up, dn = df_none.sort('qry_pos')['align_index'].to_list()
    assert data.df_filled.height == 1
    assert data.df_filled.row(0, named=True)['flank_align_index'] == {'up': up, 'dn': dn}
    assert data.df_filled.row(0, named=True)['align_index'] == row['align_index']

    ops = _ops(row)
    assert [op.D, 120] in ops
    assert sum(o[1] for o in ops if o[0] == op.X) == 26
    assert row['score'] == pytest.approx(get_score_model().score_op_arr(np.array(ops)))


def test_merge_chain(tmp_path):
    """A chain of three fragments is merged into one record."""
    rng = np.random.default_rng(2)
    ref_seq = _random_seq(rng, 4000)

    qry_seq = (
        ref_seq[:1000]
        + _snvs(ref_seq[1000:1100], rng, 10)
        + ref_seq[1100:2000]
        + ref_seq[2080:2200]  # 80 bp deletion
        + ref_seq[2200:]
    )

    data = _Data(tmp_path, ref_seq, qry_seq)
    data.add(0, 0, 990)
    data.add(1110, 1110, 880)
    data.add(2210, 2130, 1790)

    df_none, df_merged, df_merge = data.merge()

    assert df_merged.height == 1
    assert df_merge['status'].to_list() == ['MERGED', 'MERGED']

    row = df_merged.row(0, named=True)
    assert (row['pos'], row['end'], row['qry_pos'], row['qry_end']) == (0, 4000, 0, len(qry_seq))
    assert [op.D, 80] in _ops(row)

    assert data.df_filled['flank_align_index'].to_list() == [{'up': 0, 'dn': 1}, {'up': 1, 'dn': 2}]
    assert data.df_filled['align_index'].to_list() == [row['align_index']] * 2


@pytest.mark.parametrize('is_rev', [False, True])
def test_merge_threads(tmp_path, is_rev):
    """Merging with threads gives the same records and merge table as merging without threads.

    A short fragment lies between two gaps, and the second gap has a repeat unit insertion in a tandem repeat that
    starts in the short fragment. The second fill places the insertion at the start of the fill, so it is retried with
    a larger flank, and the retry cuts back past the short fragment into the first fill. Fills aligned in parallel
    between source records cannot make that cut, so the fill is aligned again when merging. The filled locus of the
    second junction then starts upstream of the short fragment, and its upstream flanking record is the first fragment.
    """
    rng = np.random.default_rng(7)
    ref_seq = list(_random_seq(rng, 6000))
    ref_seq[1110:1200] = list('CAG' * 30)
    ref_seq = ''.join(ref_seq)

    qry_seq = (
        ref_seq[:1000]
        + _snvs(ref_seq[1000:1100], rng, 10)
        + ref_seq[1100:1185]
        + 'CAG'  # Repeat unit insertion
        + ref_seq[1185:1210]
        + _snvs(ref_seq[1210:1280], rng, 8)
        + ref_seq[1280:3000]
        + ref_seq[3080:4000]  # 80 bp deletion
        + _snvs(ref_seq[4000:4100], rng, 15)
        + ref_seq[4100:6000]
    )

    data = _Data(tmp_path, ref_seq, qry_seq, is_rev=is_rev)
    data.add(0, 0, 990)
    data.add(1105, 1105, 70)  # Short fragment between two gaps
    data.add(1285, 1288, 1700)
    data.add(3090, 3013, 900)
    data.add(4110, 4033, 1890)

    df_none, df_merged, df_merge = data.merge(n_threads=1)  # Also checks the filled loci

    assert df_merged.height == 1
    assert df_merge['status'].to_list() == ['MERGED'] * 4

    if not is_rev:
        # The retried fill cuts back past the short fragment, so the record upstream of it is the first fragment
        assert df_merge['flank'].to_list() == [50, 100, 50, 50]
        assert df_merge['flank_up'].to_list() == [0, 0, 2, 3]
        assert df_merge['index_l'].to_list() == [0, 1, 2, 3]
    else:
        assert df_merge['flank_up'].to_list() == df_merge['index_l'].to_list()

    df_qry = trim_alignments_qry(df_none, data.df_qry_fai)

    for n_threads in (2, 4):
        df_merged_t, df_merge_t = merge_alignments(
            df_none, df_qry, data.ref_fa, data.qry_fa, data.df_qry_fai, n_threads=n_threads
        )

        assert df_merged_t.equals(df_merged)
        assert df_merge_t.equals(df_merge)


def test_reject_unrelated_insertion(tmp_path):
    """A deletion replaced by an unrelated insertion is not merged."""
    rng = np.random.default_rng(3)
    ref_seq = _random_seq(rng, 3000)
    ins_seq = _random_seq(rng, 200)

    qry_seq = ref_seq[:1500] + ins_seq + ref_seq[1800:]

    data = _Data(tmp_path, ref_seq, qry_seq)
    data.add(0, 0, 1500)
    data.add(1800, 1700, 1200)

    df_none, df_merged, df_merge = data.merge()

    assert df_merge['status'].to_list() in (['ZDROP'], ['CPX'])
    assert df_merge['align_index'].to_list() == [None]
    assert data.df_filled.height == 0
    assert df_merged.sort('align_index').equals(df_none.sort('align_index'))


def test_pure_deletion_merged(tmp_path):
    """Fragments separated by a clean deletion are merged (a long gap alone does not fail the Z-drop test)."""
    rng = np.random.default_rng(4)
    ref_seq = _random_seq(rng, 6000)
    qry_seq = ref_seq[:2000] + ref_seq[4500:]

    data = _Data(tmp_path, ref_seq, qry_seq)
    data.add(0, 0, 2000)
    data.add(4500, 2000, 1500)

    _, df_merged, df_merge = data.merge()

    # Deletion is left-aligned through bases matching at both ends
    shift = 0
    while ref_seq[1999 - shift] == ref_seq[4499 - shift]:
        shift += 1

    assert df_merge['status'].to_list() == ['MERGED']
    assert _ops(df_merged.row(0, named=True)) == [[op.EQ, 2000 - shift], [op.D, 2500], [op.EQ, 1500 + shift]]


@pytest.mark.parametrize('is_rev', [False, True])
def test_tandem_repeat_expansion_left_aligned(tmp_path, is_rev):
    """A repeat expansion between fragments overlapping on the reference is one insertion left-aligned across the
    seam (past the start of the fill)."""
    rng = np.random.default_rng(7)
    unit = _random_seq(rng, 100)
    flank_l = _random_seq(rng, 1000)
    flank_r = _random_seq(rng, 1500)

    ref_seq = flank_l + unit * 3 + flank_r
    qry_seq = flank_l + unit * 4 + flank_r  # One more copy

    data = _Data(tmp_path, ref_seq, qry_seq, is_rev=is_rev)
    data.add(0, 0, 1300)       # Left flank and three copies
    data.add(1200, 1300, 1600)  # Last copy (fourth in the query) and right flank

    _, df_merged, df_merge = data.merge()

    assert df_merge['status'].to_list() == ['MERGED']
    assert df_merge['seam_shift'].to_list()[0] > 0

    # Leftmost position of an insertion explaining the expansion
    ins_pos = min(
        pos for pos in range(len(ref_seq) + 1)
        if qry_seq[:pos] == ref_seq[:pos] and qry_seq[pos + 100:] == ref_seq[pos:]
    )

    assert _ops(df_merged.row(0, named=True)) == [[op.EQ, ins_pos], [op.I, 100], [op.EQ, len(ref_seq) - ins_pos]]


def test_overlapping_fragments(tmp_path):
    """Fragments overlapping on the query (resolved by query trimming) are merged without duplicating bases."""
    rng = np.random.default_rng(5)
    ref_seq = _random_seq(rng, 3000)
    qry_seq = ref_seq[:2000] + _snvs(ref_seq[2000:2100], rng, 8) + ref_seq[2100:]

    data = _Data(tmp_path, ref_seq, qry_seq)
    data.add(0, 0, 1600)
    data.add(1550, 1550, 440)  # Overlaps the first fragment by 50 bp
    data.add(2110, 2110, 890)

    _, df_merged, df_merge = data.merge()

    assert df_merged.height == 1
    assert df_merge['status'].to_list() == ['MERGED', 'MERGED']

    ops = _ops(df_merged.row(0, named=True))
    assert sum(o[1] for o in ops if o[0] in (op.EQ, op.X)) == 3000
    assert sum(o[1] for o in ops if o[0] == op.X) == 8


def test_contained_fragment_retrimmed(tmp_path):
    """A fragment contained in another is not merged and is removed again by query trimming after merging."""
    rng = np.random.default_rng(5)
    ref_seq = _random_seq(rng, 3000)
    qry_seq = ref_seq[:1500] + _snvs(ref_seq[1500:1560], rng, 6) + ref_seq[1560:]

    data = _Data(tmp_path, ref_seq, qry_seq)
    data.add(0, 0, 1500)
    data.add(1400, 1400, 100)  # Contained in the first fragment
    data.add(1570, 1570, 1430)

    df_none, df_merged, df_merge = data.merge()

    assert df_merge['status'].to_list() == ['MERGED']
    assert df_merged.height == 2

    df_qry = trim_alignments_qry(df_merged, data.df_qry_fai)
    assert df_qry.height == 1
    assert df_qry['align_index'].to_list() == [df_none['align_index'].max() + 1]


def test_no_merge_candidates(tmp_path):
    """Fragments with a filtered record, different orientations, or a gap that is too large are not merged."""
    rng = np.random.default_rng(6)
    ref_seq = _random_seq(rng, 3000)
    qry_seq = ref_seq[:1000] + _snvs(ref_seq[1000:1100], rng, 10) + ref_seq[1100:]

    # Filtered
    data = _Data(tmp_path, ref_seq, qry_seq)
    data.add(0, 0, 990)
    data.add(1110, 1110, 1890, mapq=5)
    df_none, df_qry = data.tables()
    assert find_merge_pairs(df_qry).height == 0

    # Gap too large
    assert find_merge_pairs(trim_alignments_qry(df_none.with_columns(pl.lit([]).alias('filter')), data.df_qry_fai),
                            max_gap=50).height == 0

    df_merged, df_merge = merge_alignments(df_none, df_qry, data.ref_fa, data.qry_fa, data.df_qry_fai)
    assert df_merged.equals(df_none)
    assert df_merge.height == 0
    assert get_filled_loci(df_merge).schema == pl.Schema(FILLED_LOCI_SCHEMA)
    assert get_filled_loci(df_merge).height == 0


def test_zdrop_score():
    """Gaps alone do not produce a large Z-drop score, mismatches and unrelated sequence do."""
    score_model = get_score_model('affine::match=1,mismatch=4,gap=6:2;26:1')

    assert zdrop_score(np.array([[op.EQ, 100], [op.D, 5000], [op.EQ, 100]]), score_model) == 26.0
    assert zdrop_score(np.array([[op.EQ, 100], [op.I, 300], [op.EQ, 100]]), score_model) == 26.0
    assert zdrop_score(np.array([[op.EQ, 100], [op.X, 60], [op.EQ, 100]]), score_model) == 240.0
    assert zdrop_score(np.array([[op.EQ, 100], [op.D, 200], [op.I, 200], [op.EQ, 100]]), score_model) == 452.0
    assert zdrop_score(np.array([[op.EQ, 100]]), score_model) == 0.0


@pytest.mark.parametrize('is_rev', [False, True])
def test_merge_remapped(tmp_path, is_rev):
    """A junction rejected in the first pass is merged through a record mapped from its unaligned sequence."""
    rng = np.random.default_rng(11)
    ref_seq = _random_seq(rng, 20_000)

    # 80 bp inserted before chr1:10,000 and chr1:11,000-11,060 deleted
    qry_seq = ref_seq[:10_000] + _random_seq(rng, 80) + ref_seq[10_000:11_000] + ref_seq[11_060:]

    data = _Data(tmp_path, ref_seq, qry_seq, is_rev=is_rev)
    data.add(0, 0, 5_000)            # A1
    data.add(5_000, 5_000, 5_000)    # A2 (abuts A1)
    data.add(10_000, 10_080, 1_000)  # M: mapped from the unaligned sequence between A2 and B
    data.add(11_060, 11_080, 8_940)  # B
    df_none_all, _ = data.tables()

    index_m = df_none_all.filter(pl.col('pos') == 10_000)['align_index'][0]
    df_m = df_none_all.filter(pl.col('align_index') == index_m).with_columns(
        alignment_source=pl.lit(const.ALIGNMENT_SOURCE_UNALIGNED, pl.Int8)
    )
    df_none = df_none_all.filter(pl.col('align_index') != index_m)

    # First pass: A1 + A2 merge, A2 + B is rejected (Z-drop limit below the insertion's drop)
    df_none, df_merge = merge_alignments(
        df_none, trim_alignments_qry(df_none, data.df_qry_fai), data.ref_fa, data.qry_fa, data.df_qry_fai, zdrop=10
    )

    assert sorted(df_merge['status'].to_list()) == ['MERGED', 'ZDROP']
    assert df_merge['merge_pass'].to_list() == [1, 1]
    assert df_none.height == 2

    # Second pass through the mapped record
    df_none = add_records(df_none, df_m)

    df_none, df_merge = merge_remapped(
        df_none, df_merge, data.df_qry_fai, ref_fa_filename=data.ref_fa, qry_fa_filename=data.qry_fa,
    )

    assert df_none.height == 1

    row = df_none.row(0, named=True)
    check_record(row, data.df_qry_fai)
    check_matched_bases(df_none, data.ref_fa, data.qry_fa)

    assert (row['pos'], row['end']) == (0, 20_000)
    assert row['alignment_source'] == const.ALIGNMENT_SOURCE_MERGE

    # One insertion and one deletion
    assert sorted(
        (code, n) for code, n in zip(row['align_ops']['op_code'], row['align_ops']['op_len']) if code in (op.I, op.D)
    ) == [(op.I, 80), (op.D, 60)]

    assert sorted(zip(df_merge['merge_pass'], df_merge['status'])) == [
        (1, 'MERGED'), (1, 'ZDROP'), (2, 'MERGED'), (2, 'MERGED')
    ]

    # The first-pass merged record, and the junction rejected in the first pass, point to the record they are now
    # part of (the rejected junction keeps its status)
    assert df_merge['align_index'].to_list() == [row['align_index']] * 4

    df_filled = get_filled_loci(df_merge)
    assert df_filled.schema == pl.Schema(FILLED_LOCI_SCHEMA)
    assert sorted(df_filled['merge_pass'].to_list()) == [1, 2, 2]


def test_merge_remapped_none(tmp_path):
    """Without mapped records, the second pass changes nothing."""
    rng = np.random.default_rng(12)
    ref_seq = _random_seq(rng, 3000)

    data = _Data(tmp_path, ref_seq, ref_seq)
    data.add(0, 0, 1500)
    data.add(1600, 1600, 1400)
    df_none, df_qry = data.tables()

    df_none, df_merge = merge_alignments(df_none, df_qry, data.ref_fa, data.qry_fa, data.df_qry_fai)

    df_none_2, df_merge_2 = merge_remapped(
        df_none, df_merge, data.df_qry_fai, ref_fa_filename=data.ref_fa, qry_fa_filename=data.qry_fa,
    )

    assert df_none_2.equals(df_none)
    assert df_merge_2.equals(df_merge)
