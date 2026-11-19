"""minimap2 reference index (.mmi) files.

PAV maps query segments (e.g. unaligned segments of complex variants and inserted sequence) to the reference with
mappy, the minimap2 Python binding. A whole-genome index is built once per run (:func:`build_mmi`) or linked from an
existing index (:func:`link_mmi`). Indexes are checked against the reference (:func:`check_mmi`) by reading the index
header (:func:`read_mmi_info`), which does not load the index.

mappy loads only the first part of a multi-part index (minimap2 splits an index into parts when the reference is
larger than its "-I" option), and it builds single-part indexes.

Index layout (minimap2 ``mm_idx_dump()``, first part): magic ``MMI\2``; w, k, b (bucket bits), n_seq, and flag as
uint32; for each sequence, a name length (uint8), name, and length (uint32); then for each of the ``2^b`` buckets, the
number of positions of multi-occurrence minimizers (uint32), those positions (uint64 each), the number of hash
entries (uint32), and the hash entries as (key, value) uint64 pairs. A minimizer with hash ``h`` is in bucket
``h & (2^b - 1)`` with key ``(h >> b) << 1``, and the low bit of the key is set if it occurs once. For a single
occurrence, the value is the position (``rid << 32 | last_base << 1 | strand``); otherwise, it is ``offset << 32 |
count`` into the bucket's position array. The index includes every minimizer regardless of how many times it occurs
(minimap2 skips high-occurrence minimizers when mapping, not when indexing). :func:`iter_mmi_buckets` reads the
buckets.
"""

__all__ = [
    'DEFAULT_MMI_K',
    'DEFAULT_MMI_W',
    'MmiInfo',
    'read_mmi_info',
    'check_mmi',
    'build_mmi',
    'link_mmi',
    'iter_mmi_buckets',
    'read_mmi_minimizers',
]

import os
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO, Iterator, Mapping, Optional

import numpy as np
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
        return _read_header(in_file, mmi_filename)


def iter_mmi_buckets(
        mmi_filename: str | Path,
        positions: bool = False,
) -> Iterator[tuple[int, np.ndarray, np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]]:
    """Iterate over the hash table buckets of a minimap2 index (first part).

    Reads one bucket at a time. Without positions, the position arrays are skipped (not read).

    :param mmi_filename: Index filename.
    :param positions: If True, also return minimizer positions.

    :returns: An iterator of tuples with one element per bucket: bucket index, minimizer hashes (uint64), occurrence
        counts (uint32), and if ``positions`` is True, an offset array (int64, length n + 1) into a position array
        (uint64, ``rid << 32 | last_base << 1 | strand``) for each minimizer, sorted by position (otherwise, both are
        None). Hashes are in hash table order (not sorted).

    :raises ValueError: If the file is not a minimap2 index or is truncated.
    """
    with open(mmi_filename, 'rb') as in_file:
        mmi_info = _read_header(in_file, mmi_filename)

        for bucket in range(1 << mmi_info.bucket_bits):
            (n_pos,) = _unpack(in_file, '<I', mmi_filename)

            if positions:
                pos_arr = _read_array(in_file, '<u8', n_pos, mmi_filename)
            else:
                pos_arr = None
                in_file.seek(8 * n_pos, os.SEEK_CUR)

            (size,) = _unpack(in_file, '<I', mmi_filename)

            kv = _read_array(in_file, '<u8', 2 * size, mmi_filename).reshape(-1, 2)
            key = kv[:, 0]
            val = kv[:, 1]

            is_single = (key & np.uint64(1)).astype(bool)
            count = np.where(is_single, np.uint64(1), val & np.uint64(0xffffffff)).astype(np.uint32)
            hashes = ((key >> np.uint64(1)) << np.uint64(mmi_info.bucket_bits)) | np.uint64(bucket)

            if not positions:
                yield bucket, hashes, count, None, None
                continue

            offset = np.zeros(size + 1, dtype=np.int64)
            offset[1:] = np.cumsum(count)
            pos = np.empty(int(offset[-1]), dtype=np.uint64)

            for i in range(size):
                if is_single[i]:
                    pos[offset[i]] = val[i]
                else:
                    start = int(val[i] >> np.uint64(32))
                    pos[offset[i]:offset[i + 1]] = pos_arr[start:start + int(count[i])]

            yield bucket, hashes, count, offset, pos


def read_mmi_minimizers(mmi_filename: str | Path) -> pl.DataFrame:
    """Read every minimizer occurrence in a minimap2 index.

    Intended for small indexes (tests and debugging); the table has one row per minimizer occurrence.

    :param mmi_filename: Index filename.

    :returns: A table with columns "hash" (minimizer hash), "chrom", "pos" (position of the first base of the k-mer),
        and "is_rev" (k-mer is the reverse complement of the canonical k-mer), sorted by "chrom", "pos", and "hash".
    """
    mmi_info = read_mmi_info(mmi_filename)
    names = list(mmi_info.seq_len.keys())

    hash_list = []
    pos_list = []

    for _, hashes, count, _, pos in iter_mmi_buckets(mmi_filename, positions=True):
        hash_list.append(np.repeat(hashes, count))
        pos_list.append(pos)

    hashes = np.concatenate(hash_list) if hash_list else np.zeros(0, dtype=np.uint64)
    pos = np.concatenate(pos_list) if pos_list else np.zeros(0, dtype=np.uint64)

    rid = (pos >> np.uint64(32)).astype(np.int64)
    last_base = ((pos >> np.uint64(1)) & np.uint64(0x7fffffff)).astype(np.int64)

    return (
        pl.DataFrame({
            'hash': hashes,
            'chrom': pl.Series([names[i] for i in rid], dtype=pl.String),
            'pos': last_base - mmi_info.k + 1,
            'is_rev': (pos & np.uint64(1)).astype(bool),
        })
        .sort('chrom', 'pos', 'hash')
    )


def _read_header(in_file: BinaryIO, filename: str | Path) -> MmiInfo:
    """Read an index header and leave the file at the first bucket.

    :param in_file: Binary input file at the start of the index.
    :param filename: Filename for error messages.

    :returns: Index header information.

    :raises ValueError: If the file is not a minimap2 index or the header is truncated.
    """
    magic = in_file.read(4)

    if magic != _MMI_MAGIC:
        if magic[:2] == _GZIP_MAGIC:
            raise ValueError(f'minimap2 index is gzipped (minimap2 and mappy read uncompressed indexes only): '
                             f'{filename}')

        raise ValueError(f'Not a minimap2 index (no "MMI" header): {filename}')

    w, k, bucket_bits, n_seq, flag = _unpack(in_file, '<5I', filename)

    seq_len = dict()

    for i in range(n_seq):
        (name_len,) = _unpack(in_file, '<B', filename)
        name = in_file.read(name_len).decode() if name_len > 0 else f'#{i}'
        (length,) = _unpack(in_file, '<I', filename)

        if name in seq_len:
            raise ValueError(f'Duplicate sequence name in minimap2 index: {name}: {filename}')

        seq_len[name] = length

    return MmiInfo(k=k, w=w, bucket_bits=bucket_bits, flag=flag, seq_len=seq_len)


def _read_array(in_file: BinaryIO, dtype: str, count: int, filename: str | Path) -> np.ndarray:
    """Read a numeric array from a binary file.

    :param in_file: Binary input file.
    :param dtype: Numpy data type.
    :param count: Number of elements.
    :param filename: Filename for error messages.

    :returns: Array.

    :raises ValueError: If the file ends before the array.
    """
    if count == 0:
        return np.zeros(0, dtype=dtype)

    arr = np.fromfile(in_file, dtype=dtype, count=count)

    if arr.shape[0] != count:
        raise ValueError(f'Truncated minimap2 index: {filename}')

    return arr


def check_mmi(
        mmi_info: MmiInfo | str | Path,
        ref_len: Mapping[str, int] | pl.DataFrame,
) -> MmiInfo:
    """Check that a minimap2 index matches the reference and can be used for alignment.

    The index must have the same sequence names and lengths as the reference, store sequence names and sequences,
    not use homopolymer-compressed k-mers, and be one part (all sequences in the first part).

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

    if mmi_info.is_hpc:
        raise ValueError(f'{err_head} uses homopolymer-compressed k-mers (built with "-H" or a PacBio CLR preset)')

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
