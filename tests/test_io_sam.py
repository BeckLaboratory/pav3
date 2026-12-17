"""Tests for alignment file format detection and SamStreamer (SAM, gzip/bgzip SAM, BAM, CRAM)."""
from __future__ import annotations

import gzip
import os
from pathlib import Path

import Bio.bgzf
import numpy as np
import pysam
import pytest

from pav3.errors import PavInputError
from pav3.io import SamStreamer, detect_align_format

RNG = np.random.default_rng(31)

REF_SEQ = ''.join(RNG.choice(np.array(list('ACGT')), 2000))

HEADER = '@HD\tVN:1.6\tSO:unsorted\n@SQ\tSN:chr1\tLN:2000\n'

RECORDS = [
    f'q1\t0\tchr1\t101\t60\t50M\t*\t0\t0\t{REF_SEQ[100:150]}\t*\tNM:i:0\n',
    'q2\t4\t*\t0\t0\t*\t*\t0\t0\t*\t*\n',
]

SAM_TEXT = HEADER + ''.join(RECORDS)


@pytest.fixture(autouse=True)
def _restore_ref_path(monkeypatch) -> None:
    """Restore REF_PATH after each test (reading CRAM sets it for the process if it is not set)."""
    monkeypatch.setenv('REF_PATH', os.environ.get('REF_PATH', ''))


@pytest.fixture(scope='module')
def ref_fa(tmp_path_factory) -> Path:
    """Reference FASTA ("chr1")."""
    path = tmp_path_factory.mktemp('io_sam') / 'ref.fa'
    path.write_text(f'>chr1\n{REF_SEQ}\n')
    pysam.faidx(str(path))

    return path


def _write_formats(out_dir: Path, ref_fa: Path, sam_text: str = SAM_TEXT) -> dict[str, Path]:
    """Write SAM text as SAM, gzip SAM, bgzip SAM, BAM, and CRAM (file names without telling extensions)."""
    paths = {
        'sam': out_dir / 'aln_sam',
        'gzip': out_dir / 'aln_gzip',
        'bgzip': out_dir / 'aln_bgzip',
        'bam': out_dir / 'aln_bam',
        'cram': out_dir / 'aln_cram',
    }

    paths['sam'].write_text(sam_text)

    with gzip.open(paths['gzip'], 'wt') as out_file:
        out_file.write(sam_text)

    with Bio.bgzf.BgzfWriter(str(paths['bgzip']), 'wt') as out_file:
        out_file.write(sam_text)

    sam_path = out_dir / 'aln.sam'
    sam_path.write_text(sam_text)

    with pysam.AlignmentFile(str(sam_path)) as in_file:
        with pysam.AlignmentFile(str(paths['bam']), 'wb', template=in_file) as out_file:
            for record in in_file:
                out_file.write(record)

    with pysam.AlignmentFile(str(sam_path)) as in_file:
        with pysam.AlignmentFile(
                str(paths['cram']), 'wc', template=in_file, reference_filename=str(ref_fa)
        ) as out_file:
            for record in in_file:
                out_file.write(record)

    return paths


@pytest.fixture(scope='module')
def align_files(tmp_path_factory, ref_fa: Path) -> dict[str, Path]:
    """Alignment files in each format."""
    return _write_formats(tmp_path_factory.mktemp('io_sam_formats'), ref_fa)


@pytest.mark.parametrize('name,expected', [
    ('sam', 'sam'), ('gzip', 'sam.gz'), ('bgzip', 'sam.gz'), ('bam', 'bam'), ('cram', 'cram'),
])
def test_detect_align_format(align_files: dict[str, Path], name: str, expected: str) -> None:
    """Formats are detected from file content, not the extension."""
    assert detect_align_format(align_files[name]) == expected


def test_detect_headerless_sam(tmp_path: Path) -> None:
    """SAM without a header is recognized from the first record."""
    path = tmp_path / 'aln.txt'
    path.write_text(''.join(RECORDS))

    assert detect_align_format(path) == 'sam'


@pytest.mark.parametrize('content,gz', [
    (f'>chr1\n{REF_SEQ}\n', False),
    (f'>chr1\n{REF_SEQ}\n', True),
    ('@read1\nACGT\n+\nIIII\n', False),  # FASTQ: "@" but not a SAM header record type
    ('chrom\tpos\tend\nchr1\t1\t10\n', False),
])
def test_detect_not_alignment(tmp_path: Path, content: str, gz: bool) -> None:
    """Other files are rejected with the expected formats and the path."""
    path = tmp_path / 'not_aln'

    if gz:
        with gzip.open(path, 'wt') as out_file:
            out_file.write(content)
    else:
        path.write_text(content)

    with pytest.raises(PavInputError, match='not SAM, BAM, or CRAM') as exc_info:
        detect_align_format(path)

    assert str(path) in str(exc_info.value)


def test_detect_missing_empty(tmp_path: Path) -> None:
    """Missing and empty files are errors naming the file."""
    with pytest.raises(PavInputError, match='missing') as exc_info:
        detect_align_format(tmp_path / 'missing.bam')

    assert 'missing.bam' in str(exc_info.value)

    (tmp_path / 'empty.bam').write_text('')

    with pytest.raises(PavInputError, match='empty'):
        detect_align_format(tmp_path / 'empty.bam')


@pytest.mark.parametrize('name', ['sam', 'gzip', 'bgzip', 'bam', 'cram'])
def test_streamer_lines(align_files: dict[str, Path], ref_fa: Path, name: str) -> None:
    """Every format yields the same header lines and records.

    CRAM adds M5 and UR to @SQ lines, and htslib adds an MD tag when it decodes CRAM records.
    """
    with SamStreamer(align_files[name], ref_fa=ref_fa) as in_file:
        lines = list(in_file)

    assert all(line.endswith('\n') for line in lines)

    header = [line for line in lines if line.startswith('@')]
    records = [line for line in lines if not line.startswith('@')]

    assert [line.split('\t')[0] for line in header] == ['@HD', '@SQ']

    if name == 'cram':
        assert [line.split('\t')[:11] for line in records] == [line.split('\t')[:11] for line in RECORDS]
    else:
        assert records == RECORDS


def test_streamer_iter() -> None:
    """An iterator of lines is passed through (the file name is not stripped as a string)."""
    with SamStreamer(iter(SAM_TEXT.splitlines(keepends=True))) as in_file:
        assert ''.join(in_file) == SAM_TEXT


def test_streamer_cram_needs_reference(align_files: dict[str, Path]) -> None:
    """CRAM cannot be read without the reference."""
    with pytest.raises(ValueError, match='reference'):
        SamStreamer(align_files['cram'])


def test_streamer_early_exit(align_files: dict[str, Path], ref_fa: Path) -> None:
    """Leaving the context early closes the file."""
    streamer = SamStreamer(align_files['cram'], ref_fa=ref_fa)

    with streamer as in_file:
        next(in_file)

    assert streamer.is_closed and not streamer.is_open


def test_streamer_truncated_bam(tmp_path: Path, ref_fa: Path) -> None:
    """A truncated BAM is an error naming the file (not a silently short stream)."""
    rng = np.random.default_rng(5)

    records = []

    for i in range(400):
        pos = int(rng.integers(0, 1000))
        records.append(f'q{i}\t0\tchr1\t{pos + 1}\t60\t1000M\t*\t0\t0\t{REF_SEQ[pos:pos + 1000]}\t*\n')

    bam_path = _write_formats(tmp_path, ref_fa, HEADER + ''.join(records))['bam']

    data = bam_path.read_bytes()
    bam_path.write_bytes(data[:len(data) * 6 // 10])

    with pytest.raises(PavInputError) as exc_info:
        with SamStreamer(bam_path) as in_file:
            for _ in in_file:
                pass

    assert str(bam_path) in str(exc_info.value)


def test_cram_ref_path(align_files: dict[str, Path], ref_fa: Path, monkeypatch) -> None:
    """Reading CRAM sets REF_PATH to a local path if it is not set, and a user setting is kept."""
    monkeypatch.setenv('REF_PATH', '')

    with SamStreamer(align_files['cram'], ref_fa=ref_fa):
        assert os.environ['REF_PATH'] == os.devnull

    monkeypatch.setenv('REF_PATH', '/my/ref/cache/%2s/%2s/%s')

    with SamStreamer(align_files['cram'], ref_fa=ref_fa):
        assert os.environ['REF_PATH'] == '/my/ref/cache/%2s/%2s/%s'
