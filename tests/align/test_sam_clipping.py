"""Tests for reading SAM records with terminal clipping and indel runs (GitHub issue #17).

Each record aligns a 20 bp block from reference positions 37-57. The query has 10 bp before the block and 15 bp after
it in forward query orientation, so the expected coordinates are ref 37-57 and query 10-30 unless a case says otherwise.
Before the fix, these records crashed in ``check_record`` ("Right-most hard-clip operations must be last") or got
shifted coordinates.
"""

from pathlib import Path

from agglovar.align import op
import numpy as np
import polars as pl
import pysam
import pytest

from pav3.align.tables import sam_to_align_table

BLOCK_POS = 37
BLOCK_LEN = 20

REF_SEQ = ''.join(np.random.default_rng(17).choice(np.array(list('ACGT')), 200))
BLOCK_SEQ = REF_SEQ[BLOCK_POS:BLOCK_POS + BLOCK_LEN]


@pytest.fixture(scope='module')
def ref_fa(tmp_path_factory) -> Path:
    """Random 200 bp reference ("chr1")."""
    path = tmp_path_factory.mktemp('sam_clipping') / 'ref.fa'
    path.write_text(f'>chr1\n{REF_SEQ}\n')
    pysam.faidx(str(path))

    return path


def _seq(cigar: str) -> str:
    """SAM SEQ for a record: the reference block, with query-only bases for the S and I operations."""
    return ''.join(
        BLOCK_SEQ if op_code in op.ALIGN_SET else 'A' * op_len if op_code in (op.S, op.I) else ''
        for op_code, op_len in op.cigar_to_arr(cigar)
    )


def _read(tmp_path: Path, ref_fa: Path, cigar: str, pos: int, flag: int = 0, **kwargs):
    """Write one SAM record and read it with `sam_to_align_table`.

    The query FAI length is taken from the CIGAR (hard-clipped and query-consuming operations) unless `df_qry_fai` is
    given in `kwargs`.
    """
    op_arr = op.cigar_to_arr(cigar)
    qry_len = int(np.sum(op_arr[np.isin(op_arr[:, 0], op.ADV_QRY_ARR), 1]))

    sam_path = tmp_path / 'align.sam'
    sam_path.write_text(
        '@SQ\tSN:chr1\tLN:200\n'
        + '\t'.join(['q1', str(flag), 'chr1', str(pos + 1), '60', cigar, '*', '0', '0', _seq(cigar), '*']) + '\n'
    )

    kwargs.setdefault('df_qry_fai', pl.DataFrame({'qry_id': ['q1'], 'len': [qry_len]}))

    return sam_to_align_table(sam_path, ref_fa_filename=str(ref_fa), **kwargs)


# CIGAR, flag, 0-based SAM POS, expected (pos, end, qry_pos, qry_end), expected CIGAR
READ_CASES = [
    pytest.param('10H20M15H', 0, 37, (37, 57, 10, 30), '10H20=15H', id='control'),
    pytest.param('10H7D20M15H', 0, 30, (37, 57, 10, 30), '10H20=15H', id='issue-17-shape'),
    pytest.param('10H7D20=15H', 0, 30, (37, 57, 10, 30), '10H20=15H', id='issue-17-shape-eqx'),
    pytest.param('10H7D20M', 0, 30, (37, 57, 10, 30), '10H20=', id='leading-del-no-right-clip'),
    pytest.param('15H20M7D10H', 16, 37, (37, 57, 10, 30), '15H20=10H', id='rev-trailing-del'),
    pytest.param('15H7D20M10H', 16, 30, (37, 57, 10, 30), '15H20=10H', id='rev-leading-del'),
    pytest.param('10H7D20M7D15H', 0, 30, (37, 57, 10, 30), '10H20=15H', id='del-both'),
    pytest.param('8H2S20M15H', 0, 37, (37, 57, 10, 30), '10H20=15H', id='hard-soft-left'),
    pytest.param('10H5I20M15H', 0, 37, (37, 57, 15, 35), '15H20=15H', id='hard-ins-left'),
]


@pytest.mark.parametrize('cigar,flag,pos,expected,cigar_out', READ_CASES)
def test_read_clipped_record(
        tmp_path: Path, ref_fa: Path,
        cigar: str, flag: int, pos: int, expected: tuple[int, int, int, int], cigar_out: str
) -> None:
    """Reference and query coordinates and normalized operations are correct (`check_record` passes)."""
    row = _read(tmp_path, ref_fa, cigar, pos, flag).row(0, named=True)

    assert (row['pos'], row['end'], row['qry_pos'], row['qry_end']) == expected
    assert op.arr_to_cigar(op.row_to_arr(row)) == cigar_out


def test_collect_qry_fai_trailing_del(tmp_path: Path, ref_fa: Path) -> None:
    """A trailing deletion is not counted in the query length derived from the alignment records."""
    _, df_qry_fai, _ = _read(tmp_path, ref_fa, '10H20M7D15H', 37, df_qry_fai=None, collect_qry_fai=True)

    assert df_qry_fai.to_dicts() == [{'qry_id': 'q1', 'len': 45}]


def test_collect_qry_seq_trailing_del(tmp_path: Path, ref_fa: Path) -> None:
    """A soft-clipped primary record with a trailing deletion still supplies the full query sequence."""
    cigar = '10S20M7D15S'

    _, df_qry_fai, qry_seq = _read(
        tmp_path, ref_fa, cigar, 37, df_qry_fai=None, collect_qry_fai=True, collect_qry_seq=True
    )

    assert df_qry_fai.to_dicts() == [{'qry_id': 'q1', 'len': 45}]
    assert qry_seq == {'q1': _seq(cigar)}
