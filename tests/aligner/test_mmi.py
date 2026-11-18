"""Tests for reference minimap2 indexes (pav3.aligner.mmi)."""

import gzip
import os
from pathlib import Path

import mappy
import numpy as np
import polars as pl
import pysam
import pytest

from pav3.aligner.mmi import build_mmi, check_mmi, link_mmi, read_mmi_info


def _write_ref(path: Path, seqs: dict[str, str]) -> pl.DataFrame:
    """Write and index a FASTA file.

    :returns: FAI table ("chrom" and "len").
    """
    with open(path, 'w') as out_file:
        for name, seq in seqs.items():
            out_file.write(f'>{name} description\n{seq}\n')

    pysam.faidx(str(path))

    return pl.DataFrame({'chrom': list(seqs), 'len': [len(seq) for seq in seqs.values()]})


@pytest.fixture
def ref(tmp_path) -> tuple[Path, dict[str, str], pl.DataFrame]:
    """Reference with two random sequences."""
    rng = np.random.default_rng(1)
    seqs = {
        'chrA': ''.join(rng.choice(list('ACGT'), 20_000)),
        'chrB': ''.join(rng.choice(list('ACGT'), 12_000)),
    }

    fa = tmp_path / 'ref.fa'

    return fa, seqs, _write_ref(fa, seqs)


def test_build_and_read(tmp_path, ref):
    """A built index has the requested k and w, the reference sequences, and maps a reference segment."""
    fa, seqs, df_fai = ref
    mmi = tmp_path / 'ref.mmi'

    info = build_mmi(fa, mmi, k=15, w=5)

    assert (info.k, info.w) == (15, 5)
    assert info.seq_len == {'chrA': 20_000, 'chrB': 12_000}
    assert info.has_seq and info.has_name and not info.is_hpc
    assert read_mmi_info(mmi) == info
    assert check_mmi(mmi, df_fai) == info
    assert check_mmi(info, dict(df_fai.rows())) == info

    hits = [hit for hit in mappy.Aligner(str(mmi), preset='sr').map(seqs['chrB'][5000:5150]) if hit.is_primary]
    assert [(hit.ctg, hit.r_st, hit.r_en) for hit in hits] == [('chrB', 5000, 5150)]


def test_check_mismatch(tmp_path, ref):
    """Indexes built from another reference are rejected."""
    fa, seqs, df_fai = ref
    mmi = tmp_path / 'ref.mmi'
    build_mmi(fa, mmi, k=15, w=5)

    # Reference has a sequence missing from the index (e.g. a subset or multi-part index)
    df_more = pl.concat([df_fai, pl.DataFrame({'chrom': ['chrC'], 'len': [5000]})])
    with pytest.raises(ValueError, match='1 reference sequences not in the index .*another reference'):
        check_mmi(mmi, df_more)

    # Index has a sequence missing from the reference
    with pytest.raises(ValueError, match='1 index sequences not in the reference'):
        check_mmi(mmi, df_fai.head(1))

    # Length differs
    with pytest.raises(ValueError, match=r'chrB \(12,000 vs 12,001'):
        check_mmi(mmi, df_fai.with_columns(pl.when(pl.col('chrom') == 'chrB').then(12_001).otherwise('len')
                                           .alias('len')))


def test_not_an_index(tmp_path, ref):
    """Files that are not uncompressed minimap2 indexes are rejected."""
    fa, _, _ = ref
    mmi = tmp_path / 'ref.mmi'
    build_mmi(fa, mmi, k=15, w=5)

    with pytest.raises(ValueError, match='Not a minimap2 index'):
        read_mmi_info(fa)

    mmi_gz = tmp_path / 'ref.mmi.gz'
    with open(mmi, 'rb') as in_file, gzip.open(mmi_gz, 'wb') as out_file:
        out_file.write(in_file.read())

    with pytest.raises(ValueError, match='gzipped'):
        read_mmi_info(mmi_gz)

    truncated = tmp_path / 'truncated.mmi'
    with open(mmi, 'rb') as in_file, open(truncated, 'wb') as out_file:
        out_file.write(in_file.read(30))

    with pytest.raises(ValueError, match='Truncated'):
        read_mmi_info(truncated)


def test_no_seq_rejected(tmp_path, ref):
    """An index without sequences cannot be used for alignment."""
    fa, _, df_fai = ref
    mmi = tmp_path / 'ref.mmi'
    build_mmi(fa, mmi, k=15, w=5)

    # Set the MM_I_NO_SEQ flag in the header (magic, then w, k, b, n_seq, flag as uint32)
    data = bytearray(mmi.read_bytes())
    data[20] |= 0x2
    no_seq = tmp_path / 'no_seq.mmi'
    no_seq.write_bytes(bytes(data))

    assert not read_mmi_info(no_seq).has_seq

    with pytest.raises(ValueError, match='does not store sequences'):
        check_mmi(no_seq, df_fai)


def test_link(tmp_path, ref):
    """An existing index is checked and linked with a relative path."""
    fa, _, df_fai = ref
    src = tmp_path / 'idx' / 'hs.mmi'
    src.parent.mkdir()
    build_mmi(fa, src, k=15, w=5)

    cwd = os.getcwd()
    os.chdir(tmp_path)

    try:
        dest = Path('data/ref/ref.mmi')
        dest.parent.mkdir(parents=True)
        dest.write_text('stale')  # Replaced

        info = link_mmi('idx/hs.mmi', dest, df_fai)

        assert dest.is_symlink()
        assert not os.path.isabs(os.readlink(dest))
        assert read_mmi_info(dest) == info

        with pytest.raises(ValueError, match='does not match the reference'):
            link_mmi('idx/hs.mmi', dest, df_fai.head(1))

        with pytest.raises(FileNotFoundError):
            link_mmi('idx/missing.mmi', dest, df_fai)
    finally:
        os.chdir(cwd)


def test_build_errors(tmp_path, ref):
    """Out-of-range parameters and missing references raise errors."""
    fa, _, _ = ref

    with pytest.raises(ValueError, match='k-mer size'):
        build_mmi(fa, tmp_path / 'x.mmi', k=29)

    with pytest.raises(ValueError, match='window size'):
        build_mmi(fa, tmp_path / 'x.mmi', w=256)

    with pytest.raises(FileNotFoundError):
        build_mmi(tmp_path / 'missing.fa', tmp_path / 'x.mmi')
