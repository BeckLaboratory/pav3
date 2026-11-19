"""Numba kernels for minimizer seeds.

The minimizer sketch reproduces minimap2's ``mm_sketch()`` (sketch.c) for non-homopolymer-compressed k-mers, including
the hash function, symmetric k-mer skipping, and robust winnowing (ties in a window are all kept), so minimizer hashes
match the keys in a minimap2 index built with the same k and w.
"""

__all__ = [
    'NT4',
    'U64_MAX',
    'encode_seq',
    'hash64',
    'sketch',
    'exact_ref_kmer',
]

import numpy as np
from numba import njit

U64_MAX = np.uint64(0xffffffffffffffff)
"""Maximum unsigned 64-bit integer (empty minimizer slot)."""

NT4 = np.full(256, 4, dtype=np.uint8)
"""Base to 2-bit code (A=0, C=1, G=2, T/U=3, anything else 4), case-insensitive (minimap2 ``seq_nt4_table``)."""

for _i, _base in enumerate('ACGT'):
    NT4[ord(_base)] = _i
    NT4[ord(_base.lower())] = _i

NT4[ord('U')] = 3
NT4[ord('u')] = 3


def encode_seq(seq: str | bytes) -> np.ndarray:
    """Encode a sequence as 2-bit base codes.

    :param seq: Sequence.

    :returns: Base codes (uint8; 4 for bases other than A, C, G, T, and U).
    """
    if isinstance(seq, str):
        seq = seq.encode()

    return NT4[np.frombuffer(seq, dtype=np.uint8)]


@njit(cache=True, nogil=True)
def hash64(key: np.uint64, mask: np.uint64) -> np.uint64:
    """Invertible integer hash (minimap2 ``hash64()``).

    :param key: k-mer.
    :param mask: Mask of the k-mer bits (``2^(2k) - 1``).

    :returns: Hash.
    """
    key = (~key + (key << np.uint64(21))) & mask
    key = key ^ (key >> np.uint64(24))
    key = ((key + (key << np.uint64(3))) + (key << np.uint64(8))) & mask
    key = key ^ (key >> np.uint64(14))
    key = ((key + (key << np.uint64(2))) + (key << np.uint64(4))) & mask
    key = key ^ (key >> np.uint64(28))
    key = (key + (key << np.uint64(31))) & mask
    return key


@njit(cache=True, nogil=True)
def _push(
        out_x: np.ndarray, out_y: np.ndarray, n_out: int, x: np.uint64, y: np.uint64
) -> tuple[np.ndarray, np.ndarray, int]:
    """Append a minimizer, growing the output arrays as needed."""
    if n_out == out_x.shape[0]:
        new_x = np.empty(out_x.shape[0] * 2, dtype=np.uint64)
        new_y = np.empty(out_y.shape[0] * 2, dtype=np.uint64)
        new_x[:n_out] = out_x[:n_out]
        new_y[:n_out] = out_y[:n_out]
        out_x, out_y = new_x, new_y

    out_x[n_out] = x
    out_y[n_out] = y

    return out_x, out_y, n_out + 1


@njit(cache=True, nogil=True)
def sketch(codes: np.ndarray, w: int, k: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Find (w, k)-minimizers of a sequence (minimap2 ``mm_sketch()`` without homopolymer compression).

    :param codes: Base codes (:func:`encode_seq`).
    :param w: Window size (1 to 255).
    :param k: k-mer size (1 to 28).

    :returns: A tuple of minimizer hashes (uint64), the position of the last base of each minimizer k-mer (int64),
        and the strand of each minimizer (uint8; 1 if the sequence has the reverse complement of the canonical
        k-mer). Minimizers are in the order minimap2 reports them (by position).
    """
    n = codes.shape[0]

    out_x = np.empty(max(16, 2 * n // max(w, 1) + 16), dtype=np.uint64)
    out_y = np.empty(out_x.shape[0], dtype=np.uint64)
    n_out = 0

    shift1 = np.uint64(2 * (k - 1))
    mask = (np.uint64(1) << np.uint64(2 * k)) - np.uint64(1)
    span = np.uint64(k)

    kmer0 = np.uint64(0)
    kmer1 = np.uint64(0)

    buf_x = np.full(w, U64_MAX, dtype=np.uint64)
    buf_y = np.full(w, U64_MAX, dtype=np.uint64)

    min_x = U64_MAX
    min_y = U64_MAX

    l = 0  # noqa: E741 (minimap2 name)
    buf_pos = 0
    min_pos = 0

    for i in range(n):
        c = codes[i]
        info_x = U64_MAX
        info_y = U64_MAX

        if c < 4:
            cu = np.uint64(c)
            kmer0 = ((kmer0 << np.uint64(2)) | cu) & mask
            kmer1 = (kmer1 >> np.uint64(2)) | ((np.uint64(3) ^ cu) << shift1)

            if kmer0 == kmer1:
                continue  # Symmetric k-mer, strand unknown (buffer is not advanced, as in minimap2)

            z = 0 if kmer0 < kmer1 else 1
            l += 1  # noqa: E741

            if l >= k:
                info_x = (hash64(kmer0 if z == 0 else kmer1, mask) << np.uint64(8)) | span
                info_y = (np.uint64(i) << np.uint64(1)) | np.uint64(z)
        else:
            l = 0  # noqa: E741

        buf_x[buf_pos] = info_x
        buf_y[buf_pos] = info_y

        if l == w + k - 1 and min_x != U64_MAX:  # First window: identical k-mers were not stored yet
            for j in range(buf_pos + 1, w):
                if min_x == buf_x[j] and buf_y[j] != min_y:
                    out_x, out_y, n_out = _push(out_x, out_y, n_out, buf_x[j], buf_y[j])

            for j in range(buf_pos):
                if min_x == buf_x[j] and buf_y[j] != min_y:
                    out_x, out_y, n_out = _push(out_x, out_y, n_out, buf_x[j], buf_y[j])

        if info_x <= min_x:  # New minimum, write the old one
            if l >= w + k and min_x != U64_MAX:
                out_x, out_y, n_out = _push(out_x, out_y, n_out, min_x, min_y)

            min_x = info_x
            min_y = info_y
            min_pos = buf_pos

        elif buf_pos == min_pos:  # Old minimum moved out of the window
            if l >= w + k - 1 and min_x != U64_MAX:
                out_x, out_y, n_out = _push(out_x, out_y, n_out, min_x, min_y)

            min_x = U64_MAX

            for j in range(buf_pos + 1, w):  # ">=" keeps the closest k-mer among identical ones
                if min_x >= buf_x[j]:
                    min_x = buf_x[j]
                    min_y = buf_y[j]
                    min_pos = j

            for j in range(buf_pos + 1):
                if min_x >= buf_x[j]:
                    min_x = buf_x[j]
                    min_y = buf_y[j]
                    min_pos = j

            if l >= w + k - 1 and min_x != U64_MAX:  # Write identical k-mers
                for j in range(buf_pos + 1, w):
                    if min_x == buf_x[j] and min_y != buf_y[j]:
                        out_x, out_y, n_out = _push(out_x, out_y, n_out, buf_x[j], buf_y[j])

                for j in range(buf_pos + 1):
                    if min_x == buf_x[j] and min_y != buf_y[j]:
                        out_x, out_y, n_out = _push(out_x, out_y, n_out, buf_x[j], buf_y[j])

        buf_pos += 1

        if buf_pos == w:
            buf_pos = 0

    if min_x != U64_MAX:
        out_x, out_y, n_out = _push(out_x, out_y, n_out, min_x, min_y)

    hashes = np.empty(n_out, dtype=np.uint64)
    last_base = np.empty(n_out, dtype=np.int64)
    strand = np.empty(n_out, dtype=np.uint8)

    for i in range(n_out):
        hashes[i] = out_x[i] >> np.uint64(8)
        last_base[i] = np.int64((out_y[i] >> np.uint64(1)) & np.uint64(0xffffffff))
        strand[i] = np.uint8(out_y[i] & np.uint64(1))

    return hashes, last_base, strand


@njit(cache=True, nogil=True)
def exact_ref_kmer(
        op_code: np.ndarray, op_len: np.ndarray, ref_pos: int, ref_end: int, kmer_pos: np.ndarray, k: int, op_eq: int,
) -> np.ndarray:
    """Determine which reference k-mers an alignment matches exactly (one "=" operation covers the k-mer).

    :param op_code: Alignment operation codes (reference order; no clipping).
    :param op_len: Alignment operation lengths.
    :param ref_pos: Reference start of the alignment.
    :param ref_end: Reference end of the alignment.
    :param kmer_pos: Reference start positions of the k-mers.
    :param k: k-mer size.
    :param op_eq: Operation code for "=".

    :returns: A boolean array, True for k-mers covered by a single "=" operation.
    """
    n = ref_end - ref_pos
    run = np.full(max(n, 0), -1, dtype=np.int32)
    r = 0

    for i in range(op_code.shape[0]):
        code = op_code[i]
        length = op_len[i]

        if code == op_eq or code == 8 or code == 2 or code == 0:  # =, X, D, M consume the reference
            if code == op_eq:
                for j in range(r, min(r + length, n)):
                    run[j] = i

            r += length

    out = np.zeros(kmer_pos.shape[0], dtype=np.bool_)

    for i in range(kmer_pos.shape[0]):
        start = kmer_pos[i] - ref_pos
        end = start + k - 1

        if start >= 0 and end < n and run[start] >= 0 and run[start] == run[end]:
            out[i] = True

    return out
