"""Tests for reading alignment records: secondary alignments and "M" operations without SEQ.

Imported alignments may come from an aligner run without PAV's options (e.g. minimap2 without "--secondary=no" or
"--eqx"). Secondary alignments are dropped before alignment indexes are assigned, and "M" operations are expanded to
"=" and "X" with the assembly sequence when SEQ is removed, so the alignment table is the same as for PAV's own
alignments.
"""
from __future__ import annotations

from pathlib import Path

from agglovar.align import op
import mappy
import numpy as np
import polars as pl
import pysam
import pytest

from pav3.align.tables import align_to_seq_ops, sam_to_align_table
from pav3.seq import rev_compl

RNG = np.random.default_rng(23)


def _rand_seq(n: int) -> str:
    return ''.join(RNG.choice(np.array(list('ACGT')), n))


REF_SEQ = _rand_seq(200)

BLOCK = REF_SEQ[37:57]
BLOCK_MM = BLOCK[:5] + ('A' if BLOCK[5] != 'A' else 'C') + BLOCK[6:]  # One mismatch at block position 5

QRY_F = _rand_seq(10) + BLOCK_MM + _rand_seq(15)  # Aligned forward with 10H20M15H
QRY_R = rev_compl(QRY_F)  # Aligned reverse with 10H20M15H

QRY = {'qF': QRY_F, 'qR': QRY_R, 'qU': _rand_seq(30)}

DF_QRY_FAI = pl.DataFrame({'qry_id': list(QRY), 'len': [len(seq) for seq in QRY.values()]})


def _write_fa(path: Path, seq_dict: dict[str, str]) -> Path:
    path.write_text(''.join(f'>{name}\n{seq}\n' for name, seq in seq_dict.items()))
    pysam.faidx(str(path))

    return path


@pytest.fixture(scope='module')
def fa_dir(tmp_path_factory) -> Path:
    """Reference ("chr1") and assembly FASTA files."""
    path = tmp_path_factory.mktemp('sam_read')

    _write_fa(path / 'ref.fa', {'chr1': REF_SEQ})
    _write_fa(path / 'qry.fa', QRY)

    return path


def _record(qname: str, flag: int, pos: int, cigar: str, seq: str = '*') -> str:
    return '\t'.join([qname, str(flag), 'chr1', str(pos), '60', cigar, '*', '0', '0', seq, '*']) + '\n'


def _read(fa_dir: Path, path: Path, records: list[str], qry: dict[str, str] | None = None) -> pl.DataFrame:
    """Read records with the test reference and an assembly (`QRY` or `qry`, written next to `path`)."""
    path.write_text('@SQ\tSN:chr1\tLN:200\n' + ''.join(records))

    if qry is None:
        qry_fa, df_qry_fai = fa_dir / 'qry.fa', DF_QRY_FAI
    else:
        qry_fa = _write_fa(path.with_suffix('.qry.fa'), qry)
        df_qry_fai = pl.DataFrame({'qry_id': list(qry), 'len': [len(seq) for seq in qry.values()]})

    return sam_to_align_table(
        path, df_qry_fai=df_qry_fai, ref_fa_filename=str(fa_dir / 'ref.fa'), qry_fa_filename=str(qry_fa)
    )


def test_secondary_dropped(tmp_path: Path, fa_dir: Path) -> None:
    """Secondary alignments are dropped before alignment indexes are assigned."""
    records = [
        _record('qF', 0, 38, '10H5=1X14=15H'),
        _record('qR', 16, 38, '10H5=1X14=15H'),
        _record('qU', 4, 0, '*'),  # Unmapped records still take an index (as in PAV's own alignments)
        _record('qF', 2048, 38, '10H5=1X14=15H'),
    ]

    secondary = [
        _record('qF', 256, 100, '10H5=1X14=15H'),
        _record('qU', 256, 50, '30='),
    ]

    df = _read(fa_dir, tmp_path / 'no_secondary.sam', records)
    df_secondary = _read(
        fa_dir, tmp_path / 'secondary.sam', [records[0], secondary[0], *records[1:3], secondary[1], records[3]]
    )

    assert sorted(df['align_index'].to_list()) == [0, 1, 3]
    assert df_secondary.equals(df)


@pytest.mark.parametrize('clip_l,clip_r', [(10, 15), (10, 0), (0, 15), (0, 0)])
def test_m_ops_without_seq(tmp_path: Path, fa_dir: Path, clip_l: int, clip_r: int) -> None:
    """"M" operations without SEQ are expanded with the assembly (forward and reverse, hard-clipped on either end).

    Both records align the same bases in SAM order ("qR" is the reverse complement of "qF"), so the hard-clipping
    before the aligned sequence in query orientation is the left clip for "qF" and the right clip for "qR".
    """
    def cigar(ops: str, left: int, right: int) -> str:
        return (f'{left}H' if left else '') + ops + (f'{right}H' if right else '')

    qry = {'qF': QRY_F[10 - clip_l:30 + clip_r], 'qR': rev_compl(QRY_F[10 - clip_l:30 + clip_r])}

    def read(path: Path, ops: str) -> pl.DataFrame:
        return _read(fa_dir, path, [
            _record('qF', 0, 38, cigar(ops, clip_l, clip_r)), _record('qR', 16, 38, cigar(ops, clip_l, clip_r))
        ], qry)

    df_eqx = read(tmp_path / 'eqx.sam', '5=1X14=')
    df_m = read(tmp_path / 'm.sam', '20M')

    assert df_m.equals(df_eqx)
    assert df_m.select('qry_id', 'pos', 'end', 'qry_pos', 'qry_end').rows() == [
        ('qF', 37, 57, clip_l, clip_l + 20), ('qR', 37, 57, clip_r, clip_r + 20)
    ]


#
# Base classes for "M" operations ("=" and "X" as minimap2 --eqx gives them)
#

MM_F_EQX = 0x4000000  # minimap2 flag: "=" and "X" operations instead of "M"

# (Query base, reference base, operation minimap2 --eqx gives)
BASE_CASES = [
    ('A', 'A', op.EQ), ('a', 'A', op.EQ), ('c', 'A', op.X),
    ('N', 'A', op.X), ('A', 'N', op.X), ('N', 'N', op.EQ), ('n', 'N', op.EQ),
    ('Y', 'C', op.X), ('C', 'Y', op.X), ('Y', 'T', op.X), ('Y', 'A', op.X),
    ('Y', 'Y', op.EQ), ('R', 'Y', op.EQ), ('R', 'N', op.EQ), ('N', 'R', op.EQ), ('X', 'N', op.EQ), ('X', 'A', op.X),
    ('U', 'T', op.EQ), ('u', 'T', op.EQ), ('T', 'U', op.EQ), ('U', 'C', op.X),
]


@pytest.mark.parametrize('qry_base,ref_base,expected', BASE_CASES)
def test_align_to_seq_ops_bases(qry_base: str, ref_base: str, expected: int) -> None:
    """A, C, G, and T (U is T) match themselves in either case, and other characters are one code matching itself."""
    op_arr = align_to_seq_ops(np.array([[op.M, 3]]), f'A{qry_base}C', f'A{ref_base}C')

    if expected == op.EQ:
        assert op_arr.tolist() == [[op.EQ, 3]]
    else:
        assert op_arr.tolist() == [[op.EQ, 1], [op.X, 1], [op.EQ, 1]]


def test_align_to_seq_ops_minimap2() -> None:
    """Expanding minimap2 "M" operations gives the operations minimap2 gives with "--eqx" (N and IUPAC bases)."""
    rng = np.random.default_rng(5)

    ref = list(''.join(rng.choice(np.array(list('ACGT')), 4000)))
    qry = list(ref[1000:3000])

    for i, (qry_base, ref_base, _) in enumerate(BASE_CASES):
        qry[200 + i * 60] = qry_base
        ref[1200 + i * 60] = ref_base

    ref_seq, qry_seq = ''.join(ref), ''.join(qry)

    hit_m = next(mappy.Aligner(seq=ref_seq, preset='asm20').map(qry_seq))
    hit_eqx = next(mappy.Aligner(seq=ref_seq, preset='asm20', extra_flags=MM_F_EQX).map(qry_seq))

    assert hit_m.strand == 1 and (hit_m.q_st, hit_m.r_st) == (hit_eqx.q_st, hit_eqx.r_st)
    assert {op_code for _, op_code in hit_m.cigar} == {op.M}
    assert {op_code for _, op_code in hit_eqx.cigar} == {op.EQ, op.X}

    op_arr = align_to_seq_ops(
        np.array([[op_code, op_len] for op_len, op_code in hit_m.cigar]),
        qry_seq[hit_m.q_st:hit_m.q_en],
        ref_seq[hit_m.r_st:hit_m.r_en],
    )

    assert op_arr.tolist() == [[op_code, op_len] for op_len, op_code in hit_eqx.cigar]
