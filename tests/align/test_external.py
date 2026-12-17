"""Tests for importing alignments made outside PAV (pav3.align.external)."""
from __future__ import annotations

import gzip
import os
from pathlib import Path

import agglovar
import Bio.bgzf
import numpy as np
import polars as pl
import pysam
import pytest

from pav3.align.external import (
    _count_clause,
    _first_seq_mismatch,
    _join_clauses,
    check_align_header,
    import_alignments,
    strip_seq_qual,
)
from pav3.align.tables import sam_to_align_table
from pav3.errors import PavInputError
from pav3.seq import rev_compl

RNG = np.random.default_rng(71)


def _rand_seq(n: int) -> str:
    return ''.join(RNG.choice(np.array(list('ACGT')), n))


REF = {'chr1': _rand_seq(3000), 'chr2': _rand_seq(2000)}

CTG_F = REF['chr1'][500:1500]  # Forward on chr1:501-1500
CTG_R = rev_compl(REF['chr2'][300:1100])  # Reverse on chr2:301-1100
CTG_H = _rand_seq(100) + REF['chr1'][2000:2400]  # Supplementary, 100 bp hard-clipped, chr1:2001-2400

QRY = {'ctgF': CTG_F, 'ctgR': CTG_R, 'ctgH': CTG_H}

HEADER = (
    '@HD\tVN:1.6\tSO:unsorted\n'
    '@SQ\tSN:chr1\tLN:3000\n'
    '@SQ\tSN:chr2\tLN:2000\n'
    '@PG\tID:test\tPN:test\n'
)


def _record(qname: str, flag: int, rname: str, pos: int, cigar: str, seq: str, tags: str = '\tNM:i:0') -> str:
    """Format a SAM record (pos is 1-based)."""
    return '\t'.join([qname, str(flag), rname, str(pos), '60', cigar, '*', '0', '0', seq, '*']) + tags + '\n'


def _records(seq_f: str = CTG_F, seq_r: str | None = None, seq_h: str | None = None) -> list[str]:
    """Records for the three contigs and a secondary alignment of ctgF."""
    return [
        _record('ctgF', 0, 'chr1', 501, '1000M', seq_f),
        _record('ctgF', 256, 'chr2', 1, '1000M', '*'),
        _record('ctgR', 16, 'chr2', 301, '800M', seq_r if seq_r is not None else REF['chr2'][300:1100]),
        _record('ctgH', 2048, 'chr1', 2001, '100H400M', seq_h if seq_h is not None else REF['chr1'][2000:2400]),
    ]


def _write_fa(path: Path, seq_dict: dict[str, str]) -> Path:
    path.write_text(''.join(f'>{name}\n{seq}\n' for name, seq in seq_dict.items()))
    pysam.faidx(str(path))

    return path


@pytest.fixture(scope='module')
def data_dir(tmp_path_factory) -> Path:
    """Reference, assembly, and reference information table."""
    path = tmp_path_factory.mktemp('external')

    _write_fa(path / 'ref.fa', REF)
    _write_fa(path / 'qry.fa', QRY)
    agglovar.fa.fa_info(path / 'ref.fa').write_parquet(path / 'ref_info.parquet')

    return path


def _write_align(path: Path, sam_text: str, fmt: str, ref_fa: Path | None = None) -> Path:
    """Write SAM text in a format ("sam", "sam.gz", "bam", or "cram")."""
    if fmt == 'sam':
        path.write_text(sam_text)
        return path

    if fmt == 'sam.gz':
        with Bio.bgzf.BgzfWriter(str(path), 'wt') as out_file:
            out_file.write(sam_text)
        return path

    sam_path = path.with_name(path.name + '.tmp.sam')
    sam_path.write_text(sam_text)

    with pysam.AlignmentFile(str(sam_path)) as in_file:
        with pysam.AlignmentFile(
                str(path), 'wb' if fmt == 'bam' else 'wc', template=in_file,
                reference_filename=str(ref_fa) if fmt == 'cram' else None
        ) as out_file:
            for record in in_file:
                out_file.write(record)

    return path


@pytest.fixture(autouse=True)
def _restore_ref_path(monkeypatch) -> None:
    """Restore REF_PATH after each test (reading CRAM sets it for the process if it is not set)."""
    monkeypatch.setenv('REF_PATH', os.environ.get('REF_PATH', ''))


def _out_path(align_path: Path) -> Path:
    """Output of importing `align_path` (see `_import`)."""
    return align_path.with_name(align_path.name + '.out.sam.gz')


def _ref_md5(data_dir: Path) -> dict[str, str]:
    """Reference checksums from the reference information table."""
    return dict(pl.read_parquet(data_dir / 'ref_info.parquet', columns=['chrom', 'md5']).iter_rows())


def _import(data_dir: Path, align_path: Path, qry_fa: Path | None = None, **kwargs) -> dict:
    """Import alignments with the test reference and assembly."""
    qry_fa = qry_fa if qry_fa is not None else data_dir / 'qry.fa'

    kwargs.setdefault('ref_info', data_dir / 'ref_info.parquet')

    return import_alignments(
        align_path=align_path,
        out_sam=_out_path(align_path),
        ref_fa=data_dir / 'ref.fa',
        ref_fai=data_dir / 'ref.fa.fai',
        qry_fa=qry_fa,
        qry_fai=str(qry_fa) + '.fai',
        **kwargs
    )


def _out_lines(align_path: Path) -> list[str]:
    with gzip.open(_out_path(align_path), 'rt') as in_file:
        return in_file.readlines()


#
# Messages and SAM lines
#

def test_count_clause() -> None:
    """Singular/plural and the first three names with "..." for more."""
    assert _count_clause([], 'sequence x', 'sequences x') is None
    assert _count_clause(['a'], 'sequence x', 'sequences x') == '1 sequence x ("a")'
    assert _count_clause(['a', 'b', 'c'], 'sequence x', 'sequences x') == '3 sequences x ("a", "b", "c")'
    assert _count_clause(list('abcd'), 'sequence x', 'sequences x') == '4 sequences x ("a", "b", "c", ...)'


def test_join_clauses() -> None:
    assert _join_clauses(['A', None]) == 'A'
    assert _join_clauses([None, 'B']) == 'B'
    assert _join_clauses(['A', 'B']) == 'A and B'
    assert _join_clauses(['A', 'B', 'C']) == 'A, B, and C'


@pytest.mark.parametrize('line,expected', [
    ('q\t0\tchr1\t1\t60\t4M\t*\t0\t0\tACGT\tIIII\tNM:i:0\n', 'q\t0\tchr1\t1\t60\t4M\t*\t0\t0\t*\t*\tNM:i:0\n'),
    ('q\t0\tchr1\t1\t60\t4M\t*\t0\t0\tACGT\tIIII\n', 'q\t0\tchr1\t1\t60\t4M\t*\t0\t0\t*\t*\n'),
    ('q\t0\tchr1\t1\t60\t4M\t*\t0\t0\tACGT\tIIII', 'q\t0\tchr1\t1\t60\t4M\t*\t0\t0\t*\t*'),
    ('q\t0\tchr1\t1\t60\t4M\t*\t0\t0\tACGT\t*\tNM:i:0\tAS:i:8', 'q\t0\tchr1\t1\t60\t4M\t*\t0\t0\t*\t*\tNM:i:0\tAS:i:8'),
    ('@SQ\tSN:chr1\tLN:10\n', '@SQ\tSN:chr1\tLN:10\n'),
])
def test_strip_seq_qual(line: str, expected: str) -> None:
    """SEQ and QUAL become "*", tags and line endings are kept, and header lines are unchanged."""
    assert strip_seq_qual(line) == expected


def test_strip_seq_qual_short() -> None:
    with pytest.raises(ValueError, match='11'):
        strip_seq_qual('q\t0\tchr1\t1\t60\t4M\t*\t0\t0\tACGT\n')


#
# Import: formats and output
#

@pytest.mark.parametrize('fmt', ['sam', 'sam.gz', 'bam', 'cram'])
@pytest.mark.parametrize('check_seq', [False, True])
def test_import(tmp_path: Path, data_dir: Path, fmt: str, check_seq: bool) -> None:
    """Each format is imported with the header and records kept, SEQ and QUAL removed."""
    align_path = _write_align(tmp_path / 'aln', HEADER + ''.join(_records()), fmt, data_dir / 'ref.fa')

    stats = _import(data_dir, align_path, check_seq=check_seq)

    assert stats['format'] == fmt
    assert (stats['records'], stats['unmapped'], stats['secondary']) == (4, 0, 1)
    assert stats['seq_checked'] == (3 if check_seq else 0)
    assert (stats['sq'], stats['sq_ref']) == (2, 2)
    assert stats['md5_checked'] == (2 if fmt == 'cram' else 0)

    lines = _out_lines(align_path)
    header = [line for line in lines if line.startswith('@')]
    records = [line.split('\t') for line in lines if not line.startswith('@')]

    assert [line.split('\t')[:2] for line in header] == [line.split('\t')[:2] for line in HEADER.splitlines()]
    assert [tok[:9] for tok in records] == [line.split('\t')[:9] for line in _records()]
    assert all(tok[9] == '*' and tok[10] in {'*', '*\n'} for tok in records)


@pytest.mark.parametrize('fmt', ['sam', 'bam', 'cram'])
def test_import_utf8_header(tmp_path: Path, data_dir: Path, fmt: str) -> None:
    """Non-ASCII header text (UTF-8) is kept, and the output can be read into an alignment table."""
    header = HEADER + '@CO\tcafé 用户\n@PG\tID:mm\tPN:minimap2\tCL:minimap2 /home/josé/用户/ref.fa qry.fa\n'

    align_path = _write_align(tmp_path / 'aln', header + ''.join(_records()), fmt, data_dir / 'ref.fa')

    _import(data_dir, align_path)

    with gzip.open(_out_path(align_path), 'rt', encoding='utf-8') as in_file:
        out_header = [line for line in in_file if line.startswith('@')]

    assert out_header[-2:] == header.splitlines(keepends=True)[-2:]

    df = sam_to_align_table(
        _out_path(align_path),
        df_qry_fai=agglovar.fa.read_fai(data_dir / 'qry.fa.fai', name='qry_id'),
        ref_fa_filename=str(data_dir / 'ref.fa'),
        qry_fa_filename=str(data_dir / 'qry.fa'),
    )

    assert sorted(df['qry_id']) == ['ctgF', 'ctgH', 'ctgR']  # Secondary alignment dropped


def test_import_no_records(tmp_path: Path, data_dir: Path) -> None:
    """A file with only a header is checked and written."""
    align_path = _write_align(tmp_path / 'aln.sam', HEADER, 'sam')

    assert _import(data_dir, align_path)['records'] == 0
    assert ''.join(_out_lines(align_path)) == HEADER


#
# Header checks
#

def test_header_length_and_md5(tmp_path: Path, data_dir: Path) -> None:
    """Header lengths and checksums are compared with the reference and reported together."""
    md5 = _ref_md5(data_dir)

    header = (
        '@HD\tVN:1.6\n'
        '@SQ\tSN:chr1\tLN:3001\n'
        f'@SQ\tSN:chr2\tLN:2000\tM5:{md5["chr1"]}\n'
        '@SQ\tSN:chrUn\tLN:10\tM5:00000000000000000000000000000000\n'  # Not in the reference: not checked
    )

    align_path = _write_align(tmp_path / 'aln.sam', header + ''.join(_records()), 'sam')

    with pytest.raises(PavInputError) as exc_info:
        _import(data_dir, align_path)

    assert str(exc_info.value) == (
        'Error reading alignment header: Header has 1 sequence with a length (LN) that differs from the reference '
        '("chr1") and 1 sequence with a checksum (M5) that differs from the reference ("chr2"): '
        f'{align_path}'
    )

    assert not _out_path(align_path).exists()

    # Skipping checksums (SAM/BAM) still checks lengths
    with pytest.raises(PavInputError, match=r'length \(LN\)') as exc_info:
        _import(data_dir, align_path, check_md5=False, ref_info=None)

    assert 'checksum' not in str(exc_info.value)


def test_header_md5_match(tmp_path: Path, data_dir: Path) -> None:
    """Matching checksums (any case) pass, and sequences without M5 are not checked for SAM/BAM."""
    md5 = _ref_md5(data_dir)

    header = f'@SQ\tSN:chr1\tLN:3000\tM5:{md5["chr1"].upper()}\n@SQ\tSN:chr2\tLN:2000\n'
    align_path = _write_align(tmp_path / 'aln.sam', header + ''.join(_records()), 'sam')

    stats = _import(data_dir, align_path)

    assert stats['check_md5'] and (stats['md5_checked'], stats['md5_missing']) == (1, 1)

    stats = _import(data_dir, align_path, check_md5=False, ref_info=None)

    assert not stats['check_md5'] and (stats['md5_checked'], stats['md5_missing']) == (0, 0)


def test_header_cram_md5_required() -> None:
    """CRAM headers must have checksums for sequences in the reference."""
    header = ['@SQ\tSN:chr1\tLN:3000\n', '@SQ\tSN:chrUn\tLN:10\n']

    with pytest.raises(PavInputError, match=r'1 sequence without a checksum \(M5\), which CRAM requires \("chr1"\)'):
        check_align_header(header, {'chr1': 3000}, {'chr1': 'abc'}, require_md5=True)

    assert check_align_header(header, {'chr1': 3000}, {'chr1': 'abc'})['md5_missing'] == 1


def test_header_duplicate_sq() -> None:
    with pytest.raises(PavInputError, match='more than one @SQ'):
        check_align_header(['@SQ\tSN:chr1\tLN:3000\n'] * 2, {'chr1': 3000})


def test_cram_other_reference(tmp_path: Path, data_dir: Path) -> None:
    """CRAM aligned to another reference is rejected even when its records decode, and the skip option is ignored."""
    ref_other = dict(REF)
    ref_other['chr1'] = REF['chr1'][:10] + ('A' if REF['chr1'][10] != 'A' else 'C') + REF['chr1'][11:]

    ref_other_fa = _write_fa(tmp_path / 'ref_other.fa', ref_other)

    align_path = _write_align(tmp_path / 'aln.cram', HEADER + ''.join(_records()), 'cram', ref_other_fa)

    for check_md5 in (True, False):
        with pytest.raises(PavInputError, match=r'1 sequence with a checksum \(M5\) that differs.*"chr1"'):
            _import(data_dir, align_path, check_md5=check_md5)


def test_cram_missing_reference_sequence(tmp_path: Path, data_dir: Path, monkeypatch) -> None:
    """CRAM records on a sequence missing from the reference fail with the header sequences listed (no download)."""
    monkeypatch.setenv('REF_PATH', '')

    chr3 = _rand_seq(1000)
    ref3_fa = _write_fa(tmp_path / 'ref3.fa', REF | {'chr3': chr3})

    header = HEADER + '@SQ\tSN:chr3\tLN:1000\n'
    align_path = _write_align(
        tmp_path / 'aln.cram', header + _record('ctgF', 0, 'chr3', 1, '1000M', chr3), 'cram', ref3_fa
    )

    # The CRAM header names ref3.fa (UR), which htslib would use for chr3
    for path in tmp_path.glob('ref3.fa*'):
        path.unlink()

    with pytest.raises(PavInputError) as exc_info:
        _import(data_dir, align_path)

    assert str(align_path) in str(exc_info.value)
    assert any('1 sequence missing in the reference ("chr3")' in note for note in exc_info.value.__notes__)
    assert os.environ['REF_PATH'] == os.devnull


#
# Record checks: names and lengths (collected)
#

def test_missing_names(tmp_path: Path, data_dir: Path) -> None:
    """Missing names are collected from the whole file and reported in order of appearance."""
    records = [
        _record('ctgF', 0, 'chrA', 1, '1000M', '*'),  # First failing record
        *_records(),  # Good records after it are still scanned
        _record('ctgF', 0, 'chrB', 1, '1000M', '*'),
        _record('ctgZ', 0, 'chrC', 1, '10M', '*'),
        _record('ctgF', 0, 'chrA', 1, '1000M', '*'),
        _record('ctgF', 0, 'chrD', 1, '1000M', '*'),
        _record('ctgY', 4, '*', 0, '*', '*'),  # Unmapped: query name checked
        _record('ctgF', 4, 'chrE', 1, '1000M', '*'),  # Unmapped: reference name not checked
    ]

    align_path = _write_align(tmp_path / 'aln.sam', HEADER + ''.join(records), 'sam')

    with pytest.raises(PavInputError) as exc_info:
        _import(data_dir, align_path)

    assert str(exc_info.value) == (
        'Error reading alignments: Alignment contains 4 sequences missing in the reference ("chrA", "chrB", "chrC", '
        f'...) and 2 sequences missing in the sample assembly ("ctgZ", "ctgY"): {align_path}'
    )

    assert not _out_path(align_path).exists()


@pytest.mark.parametrize('records,expected', [
    (
        [_record('ctgF', 0, 'chrA', 1, '1000M', '*')],
        '1 sequence missing in the reference ("chrA")'
    ),
    (
        [_record('ctgZ', 0, 'chr1', 1, '10M', '*')],
        '1 sequence missing in the sample assembly ("ctgZ")'
    ),
    (
        [_record('ctgF', 0, 'chr1', 1, '999M', '*'), _record('ctgR', 0, 'chr1', 1, '10H700M', '*')],
        '2 sequences with lengths that differ from the sample assembly ("ctgF", "ctgR")'
    ),
    (
        [
            _record('ctgF', 0, 'chrA', 1, '1000M', '*'),
            _record('ctgZ', 0, 'chr1', 1, '10M', '*'),
            _record('ctgH', 0, 'chr1', 1, '400M', '*'),
        ],
        '1 sequence missing in the reference ("chrA"), 1 sequence missing in the sample assembly ("ctgZ"), and '
        '1 sequence with a length that differs from the sample assembly ("ctgH")'
    ),
])
def test_collected_messages(tmp_path: Path, data_dir: Path, records: list[str], expected: str) -> None:
    """Each kind of problem alone and together."""
    align_path = _write_align(tmp_path / 'aln.sam', HEADER + ''.join(records), 'sam')

    with pytest.raises(PavInputError) as exc_info:
        _import(data_dir, align_path)

    assert str(exc_info.value) == f'Error reading alignments: Alignment contains {expected}: {align_path}'


def test_malformed_records(tmp_path: Path, data_dir: Path) -> None:
    """Malformed records fail with the record named."""
    align_path = _write_align(tmp_path / 'aln.sam', HEADER + 'ctgF\t0\tchr1\t501\t60\t1000M\t*\t0\t0\n', 'sam')

    msg = r'Malformed alignment record 1 \(QNAME "ctgF", flag 0, chr1:501\): Expected at least 11'

    with pytest.raises(PavInputError, match=msg):
        _import(data_dir, align_path)

    align_path = _write_align(tmp_path / 'aln2.sam', HEADER + _record('ctgF', 0, '*', 0, '1000M', '*'), 'sam')

    with pytest.raises(PavInputError, match=r'Malformed alignment record 1 \(QNAME "ctgF".*RNAME "\*"'):
        _import(data_dir, align_path)


#
# Record checks: SEQ (immediate)
#

def test_seq_length(tmp_path: Path, data_dir: Path) -> None:
    """SEQ must have the length of the query-consuming CIGAR operations (always checked)."""
    align_path = _write_align(tmp_path / 'aln.sam', HEADER + ''.join(_records(seq_f=CTG_F[:-1])), 'sam')

    with pytest.raises(PavInputError) as exc_info:
        _import(data_dir, align_path)

    assert str(exc_info.value) == (
        'Error reading alignments: SEQ length of alignment record 1 (QNAME "ctgF", flag 0, chr1:501) differs from the '
        f'query length of its CIGAR operations (999 != 1,000): {align_path}'
    )


def _mutate(seq: str, pos: int) -> str:
    """Change one base."""
    return seq[:pos] + ('A' if seq[pos].upper() != 'A' else 'C') + seq[pos + 1:]


@pytest.mark.parametrize('record_n,kwargs,qry_pos', [
    (1, {'seq_f': _mutate(CTG_F, 10)}, 11),
    (3, {'seq_r': _mutate(REF['chr2'][300:1100], 10)}, 800 - 10),  # Reverse: SEQ index 10 is query position 790
    (4, {'seq_h': _mutate(REF['chr1'][2000:2400], 10)}, 100 + 11),  # After 100 bp hard-clipped
])
def test_seq_mismatch(tmp_path: Path, data_dir: Path, record_n: int, kwargs: dict, qry_pos: int) -> None:
    """A changed base fails the import naming the record and the query position (1-based)."""
    align_path = _write_align(tmp_path / 'aln.sam', HEADER + ''.join(_records(**kwargs)), 'sam')

    _import(data_dir, align_path)  # Not checked by default

    with pytest.raises(PavInputError) as exc_info:
        _import(data_dir, align_path, check_seq=True)

    msg = str(exc_info.value)

    assert msg.startswith(f'Error reading alignments: SEQ of alignment record {record_n} (QNAME "')
    assert msg.endswith(
        f'does not match the sample assembly (first mismatch at query position {qry_pos:,d}): {align_path}'
    )


@pytest.mark.parametrize('fmt', ['sam', 'bam'])
def test_seq_valid_variations(tmp_path: Path, data_dir: Path, fmt: str) -> None:
    """Valid SEQ is not rejected for case, IUPAC codes, N, "=", or characters BAM cannot store."""
    qry = dict(QRY)

    # Assembly: soft-masked, IUPAC code, N, and a character outside the IUPAC alphabet
    ctg_f = CTG_F[:100].lower() + 'R' + CTG_F[101:200] + 'N' + CTG_F[201:300] + 'X' + CTG_F[301:]
    qry['ctgF'] = ctg_f

    # SEQ: upper case, "N" for the IUPAC code, a base for N, "=" for a base, and the same non-IUPAC character
    seq_f = CTG_F[:100].upper() + 'N' + CTG_F[101:200] + 'A' + CTG_F[201:250] + '=' + CTG_F[251:300] + 'X' + CTG_F[301:]

    # Reverse record: IUPAC code complemented in SEQ
    ctg_r = CTG_R[:50] + 'K' + CTG_R[51:]
    qry['ctgR'] = ctg_r
    qry_fa = _write_fa(tmp_path / 'qry.fa', qry)

    align_path = _write_align(
        tmp_path / 'aln', HEADER + ''.join(_records(seq_f=seq_f, seq_r=rev_compl(ctg_r))), fmt
    )

    assert _import(data_dir, align_path, qry_fa=qry_fa, check_seq=True)['seq_checked'] == 3


@pytest.mark.parametrize('is_rev', [False, True])
def test_seq_windows(tmp_path: Path, data_dir: Path, is_rev: bool) -> None:
    """Comparing in windows finds the first mismatch in query order (SEQ read from the record line)."""
    with pysam.FastaFile(str(data_dir / 'qry.fa')) as qry_fasta:
        def mismatch(seq: str, qry_pos: int = 0, seq_is_rev: bool = is_rev, **kwargs) -> int | None:
            line = f'ctgF\t0\tchr1\t1\t60\t*\t*\t0\t0\t{seq}\t*\n'
            seq_start = line.index(seq)

            return _first_seq_mismatch(
                line, seq_start, seq_start + len(seq), seq_is_rev, qry_fasta, 'ctgF', qry_pos, **kwargs
            )

        assert mismatch(rev_compl(CTG_F) if is_rev else CTG_F, window=7) is None

        # Mismatches at query positions 500 and 900
        seq_bad = _mutate(_mutate(CTG_F, 900), 500)
        seq_bad = rev_compl(seq_bad) if is_rev else seq_bad

        assert mismatch(seq_bad, window=7) == 500
        assert mismatch(seq_bad) == 500

        # Offset into the assembly sequence (hard-clipped)
        assert mismatch(CTG_F[100:], qry_pos=100, seq_is_rev=False, window=64) is None
