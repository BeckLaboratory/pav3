"""Tests for merging fragmented alignment records (pav3.align.merge).

Each test builds a reference and a query sequence, writes synthetic SAM records for alignment fragments (exact "="
operations outside the gaps), builds the untrimmed and query-trimmed alignment tables, and merges them.
"""

from pathlib import Path

from agglovar.align import op
import numpy as np
import polars as pl
import pysam
import pytest

from pav3 import const
from pav3.align import merge
from pav3.align.merge import (
    DEFAULT_CPX_LEN, _has_cpx_gap,
    FILLED_LOCI_SCHEMA, MERGE_TABLE_SCHEMA, extend_alignments, find_merge_pairs, get_filled_loci, is_extension_expr,
    map_and_extend, merge_alignments, merge_remapped, zdrop_score
)
from pav3.align.records import check_matched_bases, check_record
from pav3.align.remap import UNALIGNED_STATUS_SCHEMA
from pav3.align.tables import add_records, next_align_index, sam_to_align_table
from pav3.align.trim import trim_alignments_qry
from pav3.params import get_score_model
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


#
# Record extension (second finishing pass)
#

def _rot(seq: str) -> str:
    """Substitute every base (no base matches the original at the same position)."""
    return seq.translate(str.maketrans('ACGT', 'CGTA'))


def _extend(data: _Data, df_none: pl.DataFrame, df_merge=None, **kwargs) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Extend records and check the extended table and its extension records."""
    if df_merge is None:
        df_merge = pl.DataFrame([], schema=MERGE_TABLE_SCHEMA)

    df_ext, df_merge_ext = extend_alignments(
        df_none, df_merge, data.ref_fa, data.qry_fa, data.df_qry_fai, **kwargs
    )

    # Records extended in threads give the same tables
    df_ext_thr, df_merge_ext_thr = extend_alignments(
        df_none, df_merge, data.ref_fa, data.qry_fa, data.df_qry_fai, n_threads=2, **kwargs
    )

    assert df_ext_thr.equals(df_ext)
    assert df_merge_ext_thr.equals(df_merge_ext)

    assert df_ext.schema == df_none.schema
    assert df_merge_ext.schema == pl.Schema(MERGE_TABLE_SCHEMA)
    assert df_merge_ext.head(df_merge.height).drop('align_index').equals(df_merge.drop('align_index'))

    for row in df_ext.iter_rows(named=True):
        check_record(row, data.df_qry_fai)

    check_matched_bases(df_ext, data.ref_fa, data.qry_fa)

    # Query order follows query position
    assert df_ext.sort('qry_pos')['qry_order'].to_list() == list(range(df_ext.height))

    df_row = df_merge_ext.filter(is_extension_expr())

    assert df_row.height == df_merge_ext.height - df_merge.height
    assert (df_row['merge_pass'] == 2).all()
    assert df_row['gap_ref'].is_null().all()

    # Extended records replace the records they extend
    max_index = df_none['align_index'].max()
    df_new = df_ext.filter(pl.col('align_index') > max_index)

    assert (df_new['alignment_source'] == const.ALIGNMENT_SOURCE_EXTEND).all()
    assert df_ext.height == df_none.height
    assert df_ext['align_index'].n_unique() == df_ext.height

    # No extension has an adjacent insertion and deletion a fill would reject as complex
    for row in df_new.iter_rows(named=True):
        assert not _has_cpx_gap(op.row_to_arr(row['align_ops']), DEFAULT_CPX_LEN)
    assert set(df_row.filter(pl.col('status') == 'EXTENDED')['align_index']) == set(df_new['align_index'])
    assert df_row.filter(pl.col('status') != 'EXTENDED')['align_index'].is_null().all()

    return df_ext, df_merge_ext


class _LCModel:
    """Low-confidence alignment model that flags records starting at query position 0."""

    def __call__(self, df: pl.DataFrame, existing_score_model=None, df_qry_fai=None) -> np.ndarray:
        return (df['qry_pos'] == 0).to_numpy()


def _ext_row(df_merge: pl.DataFrame, index: int) -> dict:
    """Get the extension record of a record."""
    df = df_merge.filter(is_extension_expr(), pl.coalesce('index_l', 'index_r') == index)
    assert df.height == 1
    return df.row(0, named=True)


def _index_at(df: pl.DataFrame, ref_pos: int) -> int:
    """Get the alignment index of the record starting at a reference position."""
    return df.filter(pl.col('pos') == ref_pos)['align_index'].item()


@pytest.mark.parametrize('is_rev', [False, True])
@pytest.mark.parametrize('side', ['hi', 'lo'])
def test_extend(tmp_path, side, is_rev):
    """A record is extended into unaligned query sequence matching the reference next to it."""
    rng = np.random.default_rng(21)
    ref_seq = _random_seq(rng, 12_000)

    if side == 'hi':
        # chr1:5,000-5,200 follows the left record (reference order), then unrelated sequence
        qry_seq = ref_seq[:5_200] + _rot(ref_seq[5_200:5_600]) + ref_seq[5_600:]
        exp_pos, exp_end = 0, 5_200
    else:
        # chr1:5,400-5,600 precedes the right record
        qry_seq = ref_seq[:5_000] + _rot(ref_seq[5_000:5_400]) + ref_seq[5_400:]
        exp_pos, exp_end = 5_400, 12_000

    data = _Data(tmp_path, ref_seq, qry_seq, is_rev=is_rev)
    data.add(0, 0, 5_000)
    data.add(5_600, 5_600, 6_400)
    df_none, _ = data.tables()

    index_lo, index_hi = _index_at(df_none, 0), _index_at(df_none, 5_600)
    index_ext, index_short = (index_lo, index_hi) if side == 'hi' else (index_hi, index_lo)

    df_ext, df_merge = _extend(data, df_none)

    assert df_merge.height == 2

    row = df_ext.filter(pl.col('alignment_source') == const.ALIGNMENT_SOURCE_EXTEND).row(0, named=True)
    assert (row['pos'], row['end']) == (exp_pos, exp_end)
    assert row['end'] - row['pos'] == row['qry_end'] - row['qry_pos']  # Exact match
    assert row['is_rev'] == is_rev
    assert row['mapq'] == 60
    assert row['score'] == 2 * (row['end'] - row['pos'])

    # The record on the other side is not extended
    assert df_ext.filter(pl.col('align_index') == index_short).height == 1
    assert df_ext.filter(pl.col('align_index') == index_ext).height == 0

    # Extension records: the extended record is left of the segment on the query if it extends forward on the query
    is_left = (side == 'hi') != is_rev
    ext = _ext_row(df_merge, index_ext)
    short = _ext_row(df_merge, index_short)

    assert (ext['index_l'], ext['index_r']) == ((index_ext, None) if is_left else (None, index_ext))
    assert (short['index_l'], short['index_r']) == ((None, index_short) if is_left else (index_short, None))
    assert (ext['status'], short['status']) == ('EXTENDED', 'SHORT')
    assert ext['gap_qry'] == short['gap_qry'] == 600
    assert ext['align_index'] == row['align_index']
    assert ext['seam_match']
    assert (ext['fill_x'], ext['fill_ins'], ext['fill_del'], ext['fill_zdrop']) == (0, 0, 0, 0.0)

    # The extension starts at the cut point (50 aligned bases from the segment)
    if side == 'hi':
        assert (ext['fill_pos'], ext['fill_end']) == (4_950, 5_200)
    else:
        assert (ext['fill_pos'], ext['fill_end']) == (5_400, 5_650)

    assert ext['fill_eq'] == 250

    # Filled loci: the extension with the extended record on its side
    df_filled = get_filled_loci(df_merge)
    assert df_filled.schema == pl.Schema(FILLED_LOCI_SCHEMA)
    assert df_filled.height == 1

    locus = df_filled.row(0, named=True)
    assert (locus['pos'], locus['end']) == (ext['fill_pos'], ext['fill_end'])
    assert (locus['qry_pos'], locus['qry_end']) == (ext['fill_qry_pos'], ext['fill_qry_end'])
    assert locus['align_index'] == row['align_index']
    assert locus['flank_align_index'] == ({'up': index_ext, 'dn': None} if is_left else {'up': None, 'dn': index_ext})
    assert row['qry_pos'] <= locus['qry_pos'] and locus['qry_end'] <= row['qry_end']


@pytest.mark.parametrize('is_rev', [False, True])
def test_extend_both_ends(tmp_path, is_rev):
    """A record with unaligned sequence on both sides is extended at both ends into one record."""
    rng = np.random.default_rng(22)
    ref_seq = _random_seq(rng, 10_000)

    qry_seq = (
        ref_seq[:3_000] + _rot(ref_seq[3_000:3_500]) + ref_seq[3_500:6_700] + _rot(ref_seq[6_700:7_000])
        + ref_seq[7_000:]
    )

    data = _Data(tmp_path, ref_seq, qry_seq, is_rev=is_rev)
    data.add(0, 0, 3_000)
    data.add(3_700, 3_700, 2_600)
    data.add(7_000, 7_000, 3_000)
    df_none, _ = data.tables()

    index_mid = _index_at(df_none, 3_700)

    df_ext, df_merge = _extend(data, df_none)

    df_new = df_ext.filter(pl.col('alignment_source') == const.ALIGNMENT_SOURCE_EXTEND)
    assert df_new.height == 1

    row = df_new.row(0, named=True)
    assert (row['pos'], row['end']) == (3_500, 6_700)
    assert row['end'] - row['pos'] == row['qry_end'] - row['qry_pos']

    df_row = df_merge.filter(pl.coalesce('index_l', 'index_r') == index_mid).sort('fill_pos')
    assert df_row['status'].to_list() == ['EXTENDED', 'EXTENDED']
    assert df_row['align_index'].to_list() == [row['align_index']] * 2
    assert df_row.select('fill_pos', 'fill_end').rows() == [(3_500, 3_750), (6_250, 6_700)]

    assert sorted(df_merge['status'].to_list()) == ['EXTENDED', 'EXTENDED', 'SHORT', 'SHORT']
    assert get_filled_loci(df_merge).height == 2


@pytest.mark.parametrize(('n_match', 'status'), [(49, 'SHORT'), (50, 'EXTENDED')])
def test_extend_min_len(tmp_path, n_match, status):
    """An extension is applied if it adds at least the minimum number of query bases to the record."""
    rng = np.random.default_rng(23)
    ref_seq = _random_seq(rng, 12_000)

    qry_seq = ref_seq[:5_000 + n_match] + _rot(ref_seq[5_000 + n_match:5_600]) + ref_seq[5_600:]

    data = _Data(tmp_path, ref_seq, qry_seq)
    data.add(0, 0, 5_000)
    data.add(5_600, 5_600, 6_400)
    df_none, _ = data.tables()

    df_ext, df_merge = _extend(data, df_none, min_len=50)

    ext = _ext_row(df_merge, _index_at(df_none, 0))
    assert ext['status'] == status
    assert ext['fill_end'] == 5_000 + n_match  # Reported for short extensions

    if status == 'SHORT':
        assert df_ext.equals(df_none)
    else:
        assert df_ext.filter(pl.col('alignment_source') == const.ALIGNMENT_SOURCE_EXTEND)['end'].to_list() == [5_050]


def test_extend_no_cut_and_filtered(tmp_path):
    """Records too short to cut back are not extended, and filtered records are not tried."""
    rng = np.random.default_rng(24)
    ref_seq = _random_seq(rng, 20_000)

    # Unaligned sequence matching the reference next to every record
    data = _Data(tmp_path, ref_seq, ref_seq)
    data.add(1_000, 1_000, 40)          # Short record (no cut point 50 bases from its end)
    data.add(1_200, 1_200, 5_000)       # Filtered record (MAPQ)
    data.add(6_300, 6_300, 5_000)
    data.add(11_400, 11_400, 8_600)
    df_none, _ = data.tables()

    index_short = _index_at(df_none, 1_000)
    index_filter = _index_at(df_none, 1_200)
    df_none = df_none.with_columns(
        mapq=pl.when(pl.col('align_index') == index_filter).then(0).otherwise('mapq'),
        filter=pl.when(pl.col('align_index') == index_filter).then(pl.lit(['MAPQ'])).otherwise('filter'),
    )

    df_ext, df_merge = _extend(data, df_none)

    # Short record: high end has no cut point, low end is not between records (start of the query is not tried)
    no_cut = _ext_row(df_merge, index_short)
    assert no_cut['status'] == 'NO_CUT'
    assert no_cut['fill_pos'] is None and no_cut['flank_up'] is None

    # Filtered record: not tried
    assert df_merge.filter(pl.coalesce('index_l', 'index_r') == index_filter).height == 0
    assert df_ext.filter(pl.col('align_index') == index_filter).row(0, named=True)['end'] == 6_200

    # The other two records are extended across the segments next to them (the extensions overlap on the query)
    df_new = df_ext.filter(pl.col('alignment_source') == const.ALIGNMENT_SOURCE_EXTEND).sort('pos')
    assert df_new.select('pos', 'end').rows() == [(6_200, 11_400), (11_300, 20_000)]


def test_extend_overlap_query_trimmed(tmp_path):
    """Both records bordering a segment may align the same query bases, query trimming resolves them."""
    rng = np.random.default_rng(25)
    rep = _random_seq(rng, 300)

    # Repeat copies at chr1:5,000-5,300 and chr1:7,700-8,000, the query deletes chr1:5,300-8,000 (one copy remains)
    ref_seq = _random_seq(rng, 5_000) + rep + _random_seq(rng, 2_400) + rep + _random_seq(rng, 4_000)
    qry_seq = ref_seq[:5_300] + ref_seq[8_000:]

    data = _Data(tmp_path, ref_seq, qry_seq)
    data.add(0, 0, 5_000)
    data.add(8_000, 5_300, 4_000)
    df_none, _ = data.tables()

    df_ext, df_merge = _extend(data, df_none)

    assert df_merge['status'].to_list() == ['EXTENDED', 'EXTENDED']

    df_new = df_ext.sort('qry_pos')
    assert df_new.select('pos', 'end', 'qry_pos', 'qry_end').rows() == [
        (0, 5_300, 0, 5_300), (7_700, 12_000, 5_000, 9_300)
    ]

    # Query trimming removes the redundant copy from one record
    df_qry = trim_alignments_qry(df_ext, data.df_qry_fai).sort('qry_pos')
    assert df_qry.height == 2
    assert df_qry['qry_end'][0] <= df_qry['qry_pos'][1]
    assert df_qry['qry_end'][1] - df_qry['qry_pos'][0] == 9_300


@pytest.mark.parametrize('zdrop', [200.0, 10.0])
def test_extend_zdrop(tmp_path, zdrop):
    """An extension is truncated where the Z-drop test fails."""
    rng = np.random.default_rng(26)
    ref_seq = _random_seq(rng, 12_000)

    # A 20 bp mismatch cluster, then 180 bp matching, then unrelated sequence
    qry_seq = (
        ref_seq[:5_200] + _rot(ref_seq[5_200:5_220]) + ref_seq[5_220:5_400] + _rot(ref_seq[5_400:5_600])
        + ref_seq[5_600:]
    )

    data = _Data(tmp_path, ref_seq, qry_seq)
    data.add(0, 0, 5_000)
    data.add(5_600, 5_600, 6_400)
    df_none, _ = data.tables()

    df_ext, df_merge = _extend(data, df_none, zdrop=zdrop)

    ext = _ext_row(df_merge, _index_at(df_none, 0))
    n_diff = ext['fill_x'] + ext['fill_ins'] + ext['fill_del']

    assert ext['status'] == 'EXTENDED'
    assert ext['fill_zdrop'] <= zdrop

    if zdrop == 200.0:
        # Through the cluster
        assert ext['fill_end'] == 5_400
        assert n_diff > 0
    else:
        # Stops at the cluster (a gap may shift left by a base that matches by chance)
        assert 5_190 <= ext['fill_end'] <= 5_200
        assert n_diff == 0


@pytest.mark.parametrize('is_rev', [False, True])
def test_extend_low_end_left_aligned(tmp_path, is_rev):
    """Gaps in extensions at the low end of a record are placed leftmost on the reference."""
    rng = np.random.default_rng(27)

    # chr1:5,480-5,500 is (AC)10, the query deletes one copy of AC
    ref_seq = _random_seq(rng, 5_478) + 'TT' + 'AC' * 10 + 'GG' + _random_seq(rng, 6_500)
    qry_seq = ref_seq[:5_000] + _rot(ref_seq[5_000:5_400]) + ref_seq[5_400:5_480] + ref_seq[5_482:]

    data = _Data(tmp_path, ref_seq, qry_seq, is_rev=is_rev)
    data.add(0, 0, 5_000)
    data.add(5_600, 5_598, len(ref_seq) - 5_600)
    df_none, _ = data.tables()

    df_ext, df_merge = _extend(data, df_none)

    row = df_ext.filter(pl.col('alignment_source') == const.ALIGNMENT_SOURCE_EXTEND).row(0, named=True)
    assert row['pos'] == 5_400

    var = _var_ops(row, len(qry_seq))
    assert [(code, ref_pos, ref_end) for code, ref_pos, ref_end, _, _ in var] == [(op.D, 5_480, 5_482)]


def test_extend_none(tmp_path):
    """Tables without unaligned sequence between records are returned unchanged."""
    rng = np.random.default_rng(28)
    ref_seq = _random_seq(rng, 3_000)

    data = _Data(tmp_path, ref_seq, ref_seq)
    data.add(0, 0, 1_500)
    data.add(1_500, 1_500, 1_500)
    df_none, _ = data.tables()

    df_merge = pl.DataFrame([], schema=MERGE_TABLE_SCHEMA)
    df_ext, df_merge_ext = extend_alignments(df_none, df_merge, data.ref_fa, data.qry_fa, data.df_qry_fai)

    assert df_ext.equals(df_none)
    assert df_merge_ext.equals(df_merge)


def test_extend_merged_records(tmp_path):
    """Merge table records follow extended records through both finishing passes."""
    rng = np.random.default_rng(29)
    ref_seq = _random_seq(rng, 20_000)

    # Two 30 bp mismatch clusters between the records
    qry_seq = (
        ref_seq[:5_200] + _rot(ref_seq[5_200:5_230]) + ref_seq[5_230:5_600] + _rot(ref_seq[5_600:5_630])
        + ref_seq[5_630:]
    )

    data = _Data(tmp_path, ref_seq, qry_seq)
    data.add(0, 0, 2_500)
    data.add(2_500, 2_500, 2_500)       # Merged with the first record in the first pass
    data.add(5_230, 5_230, 370)         # M: mapped from the unaligned sequence (after extension)
    data.add(6_000, 6_000, 14_000)
    df_none_all, _ = data.tables()

    index_m = _index_at(df_none_all, 5_230)
    df_m = df_none_all.filter(pl.col('align_index') == index_m).with_columns(
        alignment_source=pl.lit(const.ALIGNMENT_SOURCE_UNALIGNED, pl.Int8)
    )
    df_none = df_none_all.filter(pl.col('align_index') != index_m)

    # First pass: the first two records merge, the junction with the last record is rejected (Z-drop)
    df_none, df_merge = merge_alignments(
        df_none, trim_alignments_qry(df_none, data.df_qry_fai), data.ref_fa, data.qry_fa, data.df_qry_fai, zdrop=10
    )

    assert df_merge['status'].to_list() == ['MERGED', 'ZDROP']
    index_merged = df_merge['align_index'][0]

    # Extension stops at the mismatch clusters
    df_none, df_merge = _extend(data, df_none, df_merge, zdrop=10)

    df_ext = df_merge.filter(is_extension_expr()).sort('fill_pos')
    assert df_ext['status'].to_list() == ['EXTENDED', 'EXTENDED']
    assert df_ext.select('fill_pos', 'fill_end').rows() == [(4_950, 5_200), (5_630, 6_050)]

    # The first-pass merged record was extended
    assert df_ext['index_l'][0] == index_merged
    assert df_merge['align_index'][0] == df_ext['align_index'][0]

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

    # Every record of the merge table points to the final record
    assert sorted(zip(df_merge['merge_pass'], df_merge['status'])) == [
        (1, 'MERGED'), (1, 'ZDROP'), (2, 'EXTENDED'), (2, 'EXTENDED'), (2, 'MERGED'), (2, 'MERGED')
    ]
    assert df_merge['align_index'].to_list() == [row['align_index']] * 6

    df_filled = get_filled_loci(df_merge)
    assert sorted(df_filled['merge_pass'].to_list()) == [1, 2, 2, 2, 2]
    assert (df_filled['align_index'] == row['align_index']).all()


def test_extend_cpx(tmp_path):
    """An extension stops before an adjacent insertion and deletion that a fill would reject as complex."""
    rng = np.random.default_rng(34)
    ref_seq = _random_seq(rng, 12_000)
    ref_seq = ref_seq[:5_000] + 'C' * 60 + ref_seq[5_060:]

    # 60 bp of poly-C replaced by poly-A after the left record, then matching sequence
    qry_seq = ref_seq[:5_000] + 'A' * 60 + ref_seq[5_060:]

    data = _Data(tmp_path, ref_seq, qry_seq)
    data.add(0, 0, 5_000)
    data.add(5_600, 5_600, 6_400)
    df_none, _ = data.tables()

    df_ext, df_merge = _extend(data, df_none)

    # The left record stops at the replaced sequence, and the right record is extended to it
    left, right = _ext_row(df_merge, _index_at(df_none, 0)), _ext_row(df_merge, _index_at(df_none, 5_600))
    assert left['status'] == 'SHORT'
    assert right['status'] == 'EXTENDED'
    assert (right['fill_pos'], right['fill_qry_pos']) == (5_060, 5_060)

    df_ext_none, df_ext_merge = extend_alignments(
        df_none, pl.DataFrame([], schema=MERGE_TABLE_SCHEMA), data.ref_fa, data.qry_fa, data.df_qry_fai, cpx_len=100
    )

    # A longer complex length lets the left record extend through it
    assert _ext_row(df_ext_merge, _index_at(df_none, 0))['status'] == 'EXTENDED'


def test_extend_lc(tmp_path):
    """An extension is not applied if the low-confidence alignment model flags the extended record."""
    rng = np.random.default_rng(35)
    ref_seq = _random_seq(rng, 20_000)

    data = _Data(tmp_path, ref_seq, ref_seq)
    data.add(0, 0, 5_000)
    data.add(5_600, 5_600, 14_400)
    df_none, _ = data.tables()

    df_ext, df_merge = _extend(data, df_none, lc_model=_LCModel())

    # The left record is flagged after extending, so it is kept as it was
    assert df_merge.select('index_l', 'index_r', 'status').rows() == [
        (_index_at(df_none, 0), None, 'LCALIGN'), (None, _index_at(df_none, 5_600), 'EXTENDED')
    ]
    assert df_merge['align_index'][0] is None

    assert df_ext.filter(pl.col('qry_pos') == 0).drop('qry_order').equals(
        df_none.filter(pl.col('qry_pos') == 0).drop('qry_order')
    )
    assert df_ext['filter'].list.len().sum() == 0
    assert df_ext.filter(pl.col('alignment_source') == const.ALIGNMENT_SOURCE_EXTEND)['qry_pos'].to_list() == [5_000]


def test_extend_unknown_bases(tmp_path):
    """Extensions stop before unknown bases, which would otherwise match unknown bases in the reference."""
    rng = np.random.default_rng(38)
    ref_seq = _random_seq(rng, 12_000)
    ref_seq = ref_seq[:5_200] + 'N' * 300 + ref_seq[5_500:]

    data = _Data(tmp_path, ref_seq, ref_seq)
    data.add(0, 0, 5_000)
    data.add(5_600, 5_600, 6_400)
    df_none, _ = data.tables()

    df_ext, df_merge = _extend(data, df_none)

    assert df_merge['status'].to_list() == ['EXTENDED', 'EXTENDED']
    assert df_ext.sort('qry_pos').select('pos', 'end', 'qry_pos', 'qry_end').rows() == [
        (0, 5_200, 0, 5_200), (5_500, 12_000, 5_500, 12_000),
    ]


def test_extend_merge_remapped(tmp_path):
    """Records extended through the same unaligned sequence are merged in the second pass with nothing to map."""
    rng = np.random.default_rng(36)
    ref_seq = _random_seq(rng, 20_000)

    data = _Data(tmp_path, ref_seq, ref_seq)
    data.add(0, 0, 5_000)
    data.add(5_600, 5_600, 14_400)
    df_none, _ = data.tables()

    df_none, df_merge = _extend(data, df_none)
    assert df_merge['status'].to_list() == ['EXTENDED', 'EXTENDED']

    df_none, df_merge = merge_remapped(
        df_none, df_merge, data.df_qry_fai, ref_fa_filename=data.ref_fa, qry_fa_filename=data.qry_fa,
    )

    assert df_none.height == 1

    row = df_none.row(0, named=True)
    check_record(row, data.df_qry_fai)
    check_matched_bases(df_none, data.ref_fa, data.qry_fa)
    assert (row['pos'], row['end'], row['qry_pos'], row['qry_end']) == (0, 20_000, 0, 20_000)

    assert sorted(df_merge['status'].to_list()) == ['EXTENDED', 'EXTENDED', 'MERGED']
    assert df_merge['align_index'].to_list() == [row['align_index']] * 3


#
# Mapping and extension rounds (second finishing pass)
#

def _stub_map(placements: dict[tuple[int, int], pl.DataFrame], calls: list[list[tuple[int, int]]]):
    """Get a stand-in for :func:`pav3.align.remap.map_unaligned` that places records for given segments.

    :param placements: Records to add when a segment with these query coordinates is mapped.
    :param calls: Query coordinates of the segments mapped by each call are appended to this list.
    """
    def map_unaligned(df_none, segments, **kwargs):
        segs = segments.select('qry_pos', 'qry_end').rows()
        calls.append(segs)

        df_seg = segments.with_columns(
            qry_len=pl.col('qry_end') - pl.col('qry_pos'),
            n_seed=pl.lit(None), n_seed_rep=pl.lit(None),
            status=pl.Series(['MAPPED' if seg in placements else 'NO_HIT' for seg in segs], dtype=pl.String),
            n_record=pl.Series([placements[seg].height if seg in placements else 0 for seg in segs]),
        ).cast(UNALIGNED_STATUS_SCHEMA)

        df_new = [placements[seg] for seg in segs if seg in placements]

        if df_new:
            df_none = add_records(df_none, pl.concat(df_new).with_columns(
                align_index=(pl.int_range(pl.len()) + next_align_index(df_none)).cast(df_none.schema['align_index']),
                alignment_source=pl.lit(const.ALIGNMENT_SOURCE_UNALIGNED),
            ))

        return df_none, df_seg

    return map_unaligned


def _rounds_data(tmp_path: Path) -> tuple[_Data, pl.DataFrame, pl.DataFrame]:
    """Get records around an unaligned segment that is mapped after the left record is extended.

    The unaligned segment (query 5,000-6,000) does not map. The reference after the left record matches the first 200
    bases, and the rest of the segment maps in the second round (query 5,400-5,800 to chr1:20,000-20,400). The 100 bases
    before it on the query match the reference before chr1:20,000, the other unaligned bases match nothing.

    :returns: Test data, the untrimmed table, and the record mapped in the second round.
    """
    rng = np.random.default_rng(37)
    ref_seq = _random_seq(rng, 30_000)

    qry_seq = (
        ref_seq[:5_200] + _rot(ref_seq[5_200:5_300]) + ref_seq[19_900:20_400] + _rot(ref_seq[5_800:6_000])
        + ref_seq[6_000:12_000]
    )

    data = _Data(tmp_path, ref_seq, qry_seq)
    data.add(0, 0, 5_000)
    data.add(6_000, 6_000, 6_000)
    df_none, _ = data.tables()

    data.add(20_000, 5_400, 400)
    df_all, _ = data.tables()

    return data, df_none, df_all.filter(pl.col('pos') == 20_000)


def test_map_and_extend_rounds(tmp_path, monkeypatch):
    """Mapping and extension alternate until no unaligned sequence changes, and records mapped later are extended."""
    data, df_none, df_mapped = _rounds_data(tmp_path)
    index_l, index_r = _index_at(df_none, 0), _index_at(df_none, 6_000)

    calls = []
    monkeypatch.setattr(merge, 'map_unaligned', _stub_map({(5_200, 6_000): df_mapped}, calls))

    df_ext, df_merge, df_seg = map_and_extend(
        df_none, pl.DataFrame([], schema=MERGE_TABLE_SCHEMA), data.ref_fa, data.qry_fa, data.df_qry_fai,
        align_seed=object(),
    )

    # Round 1 maps the segment, round 2 what the left record's extension left, and round 3 what the mapped record's
    # extension left. Segments a mapping left that no extension changed are not mapped again (5,800-6,000).
    assert calls == [[(5_000, 6_000)], [(5_200, 6_000)], [(5_200, 5_300)]]
    assert df_seg.select('round', 'qry_pos', 'qry_end', 'status').rows() == [
        (1, 5_000, 6_000, 'NO_HIT'), (2, 5_200, 6_000, 'MAPPED'), (3, 5_200, 5_300, 'NO_HIT'),
    ]

    # The left record and the mapped record are extended toward each other
    assert df_ext.sort('qry_pos').select('pos', 'end', 'qry_pos', 'qry_end', 'alignment_source').rows() == [
        (0, 5_200, 0, 5_200, const.ALIGNMENT_SOURCE_EXTEND),
        (19_900, 20_400, 5_300, 5_800, const.ALIGNMENT_SOURCE_EXTEND),
        (6_000, 12_000, 6_000, 12_000, const.ALIGNMENT_SOURCE_ALIGNER),
    ]

    for row in df_ext.iter_rows(named=True):
        check_record(row, data.df_qry_fai)

    check_matched_bases(df_ext, data.ref_fa, data.qry_fa)

    # Each record end is tried once (the left record extended in round 1 is not tried again in round 2)
    index_mapped = next_align_index(df_none) + 1  # After the left record's extension
    df_row = df_merge.filter(is_extension_expr())

    assert df_row.height == df_merge.height == 4
    assert df_row.select('index_l', 'index_r', 'status').rows() == [
        (index_l, None, 'EXTENDED'), (None, index_r, 'SHORT'),
        (index_mapped, None, 'SHORT'), (None, index_mapped, 'EXTENDED'),  # High reference end first
    ]
    assert set(df_row['align_index'].drop_nulls()) == set(
        df_ext.filter(pl.col('alignment_source') == const.ALIGNMENT_SOURCE_EXTEND)['align_index']
    )


def test_map_and_extend_one_step(tmp_path, monkeypatch):
    """Without mapping, records are extended once. Without extension, unaligned sequence is mapped once."""
    data, df_none, df_mapped = _rounds_data(tmp_path)
    df_merge = pl.DataFrame([], schema=MERGE_TABLE_SCHEMA)

    # Extension only
    df_ext, df_merge_ext, df_seg = map_and_extend(
        df_none, df_merge, data.ref_fa, data.qry_fa, data.df_qry_fai, align_seed=None,
    )

    df_ext_exp, df_merge_exp = extend_alignments(df_none, df_merge, data.ref_fa, data.qry_fa, data.df_qry_fai)

    assert df_ext.equals(df_ext_exp)
    assert df_merge_ext.equals(df_merge_exp)
    assert df_seg.schema == pl.Schema(UNALIGNED_STATUS_SCHEMA | {'round': pl.Int32})
    assert df_seg.height == 0

    # Mapping only
    calls = []
    monkeypatch.setattr(merge, 'map_unaligned', _stub_map({(5_000, 6_000): df_mapped}, calls))

    df_map, df_merge_map, df_seg = map_and_extend(
        df_none, df_merge, data.ref_fa, data.qry_fa, data.df_qry_fai, align_seed=object(), extend=False,
    )

    assert calls == [[(5_000, 6_000)]]
    assert df_seg.select('round', 'status').rows() == [(1, 'MAPPED')]
    assert df_map.height == 3
    assert df_merge_map.equals(df_merge)
