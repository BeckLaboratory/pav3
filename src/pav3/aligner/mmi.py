"""minimap2 reference index (.mmi) files.

PAV maps query segments (e.g. unaligned segments of complex variants and inserted sequence) to the reference with
mappy, the minimap2 Python binding. A whole-genome index is built once per run (:func:`build_mmi`) or linked from an
existing index (:func:`link_mmi`). Indexes are checked against the reference (:func:`check_mmi`) by reading the index
header (:func:`read_mmi_info`), which does not load the index.

mappy loads only the first part of a multi-part index (minimap2 splits an index into parts when the reference is
larger than its "-I" option), and it builds single-part indexes.
"""

__all__ = [
    'DEFAULT_MMI_K',
    'DEFAULT_MMI_W',
    'MmiInfo',
    'read_mmi_info',
    'check_mmi',
    'build_mmi',
    'link_mmi',
]

import os
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Optional

import polars as pl

from .. import const

DEFAULT_MMI_K: int = const.DEFAULT_REF_MMI_K
"""Default k-mer size for building a reference index."""

DEFAULT_MMI_W: int = const.DEFAULT_REF_MMI_W
"""Default minimizer window size for building a reference index."""

_MMI_MAGIC = b'MMI\x02'
_GZIP_MAGIC = b'\x1f\x8b'

_MM_I_HPC = 0x1
_MM_I_NO_SEQ = 0x2
_MM_I_NO_NAME = 0x4


@dataclass(frozen=True)
class MmiInfo:
    """Header information of a minimap2 index (first part).

    :ivar k: k-mer size.
    :ivar w: Minimizer window size.
    :ivar bucket_bits: Number of bits for hash table buckets.
    :ivar flag: Index flags.
    :ivar seq_len: Sequence lengths keyed by sequence name, in index order.
    """

    k: int
    w: int
    bucket_bits: int
    flag: int
    seq_len: dict[str, int]

    @property
    def is_hpc(self) -> bool:
        """True if the index uses homopolymer-compressed k-mers."""
        return bool(self.flag & _MM_I_HPC)

    @property
    def has_seq(self) -> bool:
        """True if the index stores the reference sequence (needed for base-level alignment)."""
        return not self.flag & _MM_I_NO_SEQ

    @property
    def has_name(self) -> bool:
        """True if the index stores sequence names."""
        return not self.flag & _MM_I_NO_NAME

    def __str__(self) -> str:
        """Get a short description of the index."""
        return (
            f'k={self.k}, w={self.w}{", hpc" if self.is_hpc else ""}, n_seq={len(self.seq_len):,d}, '
            f'bp={sum(self.seq_len.values()):,d}'
        )


def read_mmi_info(mmi_filename: str | Path) -> MmiInfo:
    """Read the header of a minimap2 index.

    Only the first part of a multi-part index is read.

    :param mmi_filename: Index filename.

    :returns: Index header information.

    :raises ValueError: If the file is not a minimap2 index or the header is truncated.
    """
    with open(mmi_filename, 'rb') as in_file:
        magic = in_file.read(4)

        if magic != _MMI_MAGIC:
            if magic[:2] == _GZIP_MAGIC:
                raise ValueError(f'minimap2 index is gzipped (minimap2 and mappy read uncompressed indexes only): '
                                 f'{mmi_filename}')

            raise ValueError(f'Not a minimap2 index (no "MMI" header): {mmi_filename}')

        w, k, bucket_bits, n_seq, flag = _unpack(in_file, '<5I', mmi_filename)

        seq_len = dict()

        for i in range(n_seq):
            (name_len,) = _unpack(in_file, '<B', mmi_filename)
            name = in_file.read(name_len).decode() if name_len > 0 else f'#{i}'
            (length,) = _unpack(in_file, '<I', mmi_filename)

            if name in seq_len:
                raise ValueError(f'Duplicate sequence name in minimap2 index: {name}: {mmi_filename}')

            seq_len[name] = length

    return MmiInfo(k=k, w=w, bucket_bits=bucket_bits, flag=flag, seq_len=seq_len)


def check_mmi(
        mmi_info: MmiInfo | str | Path,
        ref_len: Mapping[str, int] | pl.DataFrame,
) -> MmiInfo:
    """Check that a minimap2 index matches the reference and can be used for alignment.

    The index must have the same sequence names and lengths as the reference, store sequence names and sequences,
    and be one part (all sequences in the first part).

    :param mmi_info: Index header information or an index filename.
    :param ref_len: Reference sequence lengths keyed by name, or a reference FAI table with "chrom" and "len" columns.

    :returns: Index header information.

    :raises ValueError: If the index does not match the reference or cannot be used.
    """
    mmi_name = None

    if not isinstance(mmi_info, MmiInfo):
        mmi_name = str(mmi_info)
        mmi_info = read_mmi_info(mmi_info)

    if isinstance(ref_len, pl.DataFrame):
        ref_len = dict(ref_len.select('chrom', 'len').rows())

    err_head = 'minimap2 index' + (f' {mmi_name}' if mmi_name is not None else '')

    if not mmi_info.has_name:
        raise ValueError(f'{err_head} does not store sequence names (built with "--idx-no-name")')

    if not mmi_info.has_seq:
        raise ValueError(f'{err_head} does not store sequences (built with "--idx-no-seq")')

    missing = [name for name in ref_len if name not in mmi_info.seq_len]
    extra = [name for name in mmi_info.seq_len if name not in ref_len]
    diff_len = [
        f'{name} ({mmi_info.seq_len[name]:,d} vs {ref_len[name]:,d} in the reference)'
        for name in ref_len if name in mmi_info.seq_len and mmi_info.seq_len[name] != ref_len[name]
    ]

    if missing or extra or diff_len:
        msg = [f'{err_head} does not match the reference:']

        if missing:
            msg.append(
                f'{len(missing):,d} reference sequences not in the index ({_head(missing)})'
                + (
                    '; the index was built from another reference or has more than one part (minimap2 "-I" smaller '
                    'than the reference), which mappy cannot use'
                    if not extra and not diff_len else ''
                )
            )

        if extra:
            msg.append(f'{len(extra):,d} index sequences not in the reference ({_head(extra)})')

        if diff_len:
            msg.append(f'{len(diff_len):,d} sequences differ in length ({_head(diff_len)})')

        raise ValueError(' '.join(msg))

    return mmi_info


def build_mmi(
        ref_fa_filename: str | Path,
        mmi_filename: str | Path,
        k: int = DEFAULT_MMI_K,
        w: int = DEFAULT_MMI_W,
        n_threads: int = 3,
) -> MmiInfo:
    """Build a minimap2 index of a reference with mappy.

    The index is one part regardless of the reference size.

    :param ref_fa_filename: Reference FASTA filename (may be gzipped).
    :param mmi_filename: Output index filename.
    :param k: k-mer size.
    :param w: Minimizer window size.
    :param n_threads: Number of threads (minimap2 uses at most 3 for indexing).

    :returns: Index header information.

    :raises ValueError: If parameters are out of range.
    :raises RuntimeError: If the index could not be built.
    """
    import mappy

    if not 1 <= k <= 28:
        raise ValueError(f'Index k-mer size must be between 1 and 28: {k}')

    if not 1 <= w <= 255:
        raise ValueError(f'Index window size must be between 1 and 255: {w}')

    if not os.path.isfile(ref_fa_filename):
        raise FileNotFoundError(f'Reference FASTA file is missing or not a regular file: {ref_fa_filename}')

    aligner = mappy.Aligner(
        str(ref_fa_filename), k=k, w=w, fn_idx_out=str(mmi_filename), n_threads=max(1, n_threads)
    )

    if not aligner:
        raise RuntimeError(f'Failed to build minimap2 index: {ref_fa_filename} -> {mmi_filename}')

    del aligner

    return read_mmi_info(mmi_filename)


def link_mmi(
        source_filename: str | Path,
        dest_filename: str | Path,
        ref_len: Optional[Mapping[str, int] | pl.DataFrame] = None,
) -> MmiInfo:
    """Link an existing minimap2 index after checking it.

    :param source_filename: Existing index.
    :param dest_filename: Link to create (replaced if it exists).
    :param ref_len: Reference sequence lengths keyed by name or a reference FAI table. If not None, the index is
        checked against the reference (:func:`check_mmi`).

    :returns: Index header information.

    :raises FileNotFoundError: If the index is missing or not a regular file.
    :raises ValueError: If the index does not match the reference or cannot be used.
    """
    from ..pipeline import resolve_relative

    source_filename = str(source_filename).strip()

    if not os.path.isfile(source_filename):
        raise FileNotFoundError(f'minimap2 index is missing or not a regular file: {source_filename}')

    mmi_info = check_mmi(source_filename, ref_len) if ref_len is not None else read_mmi_info(source_filename)

    dest_path = Path(dest_filename)
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    dest_path.unlink(missing_ok=True)
    dest_path.symlink_to(resolve_relative(source_filename, dest_path))

    return mmi_info


def _unpack(in_file, fmt: str, filename: str | Path) -> tuple:
    """Read and unpack a structure from a binary file.

    :param in_file: Binary input file.
    :param fmt: Struct format.
    :param filename: Filename for error messages.

    :returns: Unpacked values.

    :raises ValueError: If the file ends before the structure.
    """
    size = struct.calcsize(fmt)
    buf = in_file.read(size)

    if len(buf) != size:
        raise ValueError(f'Truncated minimap2 index header: {filename}')

    return struct.unpack(fmt, buf)


def _head(items: list[str], n: int = 3) -> str:
    """Get a comma-separated list of the first items.

    :param items: Items.
    :param n: Number of items to show.

    :returns: String.
    """
    return ', '.join(items[:n]) + (', ...' if len(items) > n else '')
