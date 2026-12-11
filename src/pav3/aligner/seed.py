"""Seed query sequences against the reference with a minimap2 index.

Maps query segments (e.g. unaligned segments of complex variants and inserted sequence) to the reference and measures
how repetitive they are genome-wide. :class:`AlignSeed` combines two sources of information from one minimap2 index
(:mod:`pav3.aligner.mmi`):

* **Minimizer occurrence** (:class:`MinimizerOcc`): the number of times each query minimizer occurs in the reference,
  read from the index. Query minimizers are computed exactly as minimap2 computes them, so a query minimizer is in the
  index if the reference has the same k-mer as a minimizer. Occurrence is independent of mapping: minimap2 skips
  high-occurrence minimizers when it maps, so mapping alone cannot show that a query is a high-copy repeat (it may
  return a few arbitrary placements or none).
* **Hits** (mappy): alignments of the query to the whole genome (:meth:`AlignSeed.map`) or to a reference window
  (:meth:`AlignSeed.map_local`, e.g. near the breakpoints of a complex variant). Each hit is scored with the PAV
  alignment score model and annotated with its seed support: the query minimizers in the aligned query interval, how
  many are repetitive, and how many unique anchors it has. An anchor is a reference minimizer in the hit that occurs
  once in the reference (so this is its only occurrence) and that the hit matches exactly.

Anchors are defined on the reference side because minimizer selection depends on the bases around a k-mer (the
window). A query k-mer can be a minimizer in the query but in no reference copy (e.g. a mutation in the query changes
which k-mer is smallest in a window), so it is absent from the index although the k-mer is in every copy of a repeat.
A reference minimizer at the hit location is certainly in the index, and if it occurs once, the hit is its only
location.

A hit with unique anchors is supported by sequence that occurs only at that location. A hit without anchors, in a
query made of repetitive minimizers, is one of many possible placements of a repeat (e.g. a mobile element) even if it
is near the breakpoints.

Interpreting results (thresholds from hs1 with k=19 and w=10; see :const:`DEFAULT_ANCHOR_FRAC` and
:const:`DEFAULT_MIN_ANCHOR`):

* A hit is anchored if at least a quarter of its reference minimizers are unique anchors and it has at least three.
  Unique sequence (1% divergence, 50 bp to 1 kbp) has a median anchor fraction near 0.77 (1st percentile 0.25);
  hits of mobile element insertions to reference copies have a median of 0 (99th percentile 0.02 for Alu, 0.17 or
  less for reference L1HS and SVA copies).
* A query is repetitive if most of its minimizers occur at least :attr:`AlignSeed.rep_occ` times (median fraction
  0.96 for Alu and L1 insertions, 0.74 for SVA, 0 for unique sequence).
* Anchored hits covering part of a repetitive query are expected for L1 and SVA insertions with transduced sequence
  (unique sequence copied from the source element's flank).
* A local hit should also be compared with the best genome-wide hit: a better hit elsewhere means the local copy is
  not the source.
"""

__all__ = [
    'DEFAULT_MIN_OCC',
    'DEFAULT_MID_OCC_FRAC',
    'DEFAULT_MAP_PRESET',
    'DEFAULT_LOCAL_K',
    'DEFAULT_LOCAL_W',
    'DEFAULT_ANCHOR_FRAC',
    'DEFAULT_MIN_ANCHOR',
    'SEED_SCHEMA',
    'SEED_SUMMARY_SCHEMA',
    'SEED_HIT_SCHEMA',
    'REF_SEED_SCHEMA',
    'MinimizerOcc',
    'AlignSeed',
]

import json
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional

from agglovar.align import op
from agglovar.align.score import ScoreModel
import numpy as np
import polars as pl
import pysam

from .. import schema
from ..params import get_score_model
from . import _seed_kernel as _kernel
from .mmi import MmiInfo, iter_mmi_buckets, read_mmi_info

DEFAULT_MIN_OCC: int = 2
"""Store minimizers occurring at least this many times in the occurrence table (1 stores every minimizer, about
eight times larger for a human reference)."""

DEFAULT_MID_OCC_FRAC: float = 2e-4
"""Fraction of the most frequent distinct minimizers that are repetitive (minimap2 "-f" default). Sets
:attr:`MinimizerOcc.mid_occ`, the default repeat threshold."""

DEFAULT_MAP_PRESET: str = 'sr'
"""mappy preset for mapping options. The short-read preset maps segments down to about 50 bp, where long-read and
assembly presets miss most of them. Index options (k and w) come from the index."""

DEFAULT_LOCAL_K: int = 15
"""k-mer size for local window indexes (:meth:`AlignSeed.map_local`)."""

DEFAULT_LOCAL_W: int = 5
"""Minimizer window size for local window indexes (:meth:`AlignSeed.map_local`)."""

DEFAULT_ANCHOR_FRAC: float = 0.25
"""Minimum fraction of a hit's reference minimizers that are unique anchors for the hit to be anchored (recommended
threshold for callers; not applied by :class:`AlignSeed`)."""

DEFAULT_MIN_ANCHOR: int = 3
"""Minimum number of unique anchors for a hit to be anchored (recommended threshold for callers; short hits with one
or two anchors are not informative)."""

_MM_F_EQX = 0x4000000  # minimap2 flag: "=" and "X" operations instead of "M"

_OCC_FORMAT_VERSION = 1

SEED_SCHEMA: dict[str, pl.DataType] = {
    'qry_id': pl.String,
    'qry_pos': pl.Int64,
    'qry_end': pl.Int64,
    'is_rev': pl.Boolean,
    'hash': pl.UInt64,
    'occ': pl.UInt32,
}
"""Query minimizer (seed) table. One record per minimizer.

* qry_id: Query ID.
* qry_pos, qry_end: Query coordinates of the minimizer k-mer.
* is_rev: True if the query has the reverse complement of the canonical k-mer.
* hash: Minimizer hash (minimap2).
* occ: Number of reference occurrences of the minimizer, or 0 if it occurs fewer than
  :attr:`MinimizerOcc.min_occ` times (0 or 1 times with the default table).
"""

SEED_SUMMARY_SCHEMA: dict[str, pl.DataType] = {
    'qry_id': pl.String,
    'qry_len': pl.Int64,
    'n_seed': pl.Int32,
    'n_seed_multi': pl.Int32,
    'n_seed_rep': pl.Int32,
    'occ_med': pl.Float64,
    'qry_bp_rep': pl.Int64,
}
"""Query seed summary. One record per query.

* qry_id: Query ID.
* qry_len: Query length.
* n_seed: Number of minimizers.
* n_seed_multi: Minimizers occurring more than once in the reference.
* n_seed_rep: Repetitive minimizers (occurrence at least the repeat threshold, :attr:`AlignSeed.rep_occ`).
* occ_med: Median occurrence of the query minimizers (0.0 for queries without minimizers).
* qry_bp_rep: Query bases covered by repetitive minimizer k-mers.
"""

SEED_HIT_SCHEMA: dict[str, pl.DataType] = {
    'qry_id': pl.String,
    'chrom': schema.ALIGN['chrom'],
    'pos': schema.ALIGN['pos'],
    'end': schema.ALIGN['end'],
    'qry_pos': schema.ALIGN['qry_pos'],
    'qry_end': schema.ALIGN['qry_end'],
    'is_rev': schema.ALIGN['is_rev'],
    'is_primary': pl.Boolean,
    'mapq': schema.ALIGN['mapq'],
    'score': pl.Float32,
    'identity': pl.Float32,
    'match_bp': pl.Int64,
    'block_bp': pl.Int64,
    'n_seed': pl.Int32,
    'n_seed_rep': pl.Int32,
    'n_ref_seed': pl.Int32,
    'n_anchor': pl.Int32,
    'align_ops': schema.ALIGN['align_ops'],
}
"""Query hit table. One record per alignment of a query to the reference.

* qry_id: Query ID.
* chrom, pos, end: Reference coordinates.
* qry_pos, qry_end: Query coordinates (forward query orientation).
* is_rev: True if the query aligns to the reverse strand.
* is_primary: True for primary alignments (False for secondary alignments).
* mapq: Mapping quality (0 for secondary alignments). Local hits (:meth:`AlignSeed.map_local`) are relative to the
  window, not the genome.
* score: Alignment score (PAV score model).
* identity: Matching bases over alignment columns (``match_bp / block_bp``).
* match_bp: Matching bases.
* block_bp: Alignment columns (matches, mismatches, and gaps).
* n_seed: Query minimizers in the aligned query interval.
* n_seed_rep: Repetitive query minimizers in the aligned query interval.
* n_ref_seed: Reference minimizers in the aligned reference interval.
* n_anchor: Unique anchors: reference minimizers in the hit that occur once in the reference and that the hit
  matches exactly (one "=" operation covers the k-mer). The hit is the only reference location of these minimizers.
  Use the anchor fraction (``n_anchor / n_ref_seed``) rather than the count: a k-mer in many copies of a repeat can
  be a minimizer in only one copy (copies differ in the bases around it), so hits to repeat copies have a few
  anchors, while hits to unique sequence have anchors for most reference minimizers.
* align_ops: Alignment operations ("=", "X", "I", and "D"; reference order).
"""

REF_SEED_SCHEMA: dict[str, pl.DataType] = {
    'chrom': pl.String,
    'pos': pl.Int64,
    'end': pl.Int64,
    'is_rev': pl.Boolean,
    'hash': pl.UInt64,
    'occ': pl.UInt32,
    'is_exact': pl.Boolean,
    'is_anchor': pl.Boolean,
}
"""Reference minimizer table (:meth:`AlignSeed.ref_seeds`). One record per minimizer with its k-mer inside the
reference interval.

* chrom, pos, end: Reference coordinates of the minimizer k-mer.
* is_rev: True if the reference has the reverse complement of the canonical k-mer.
* hash: Minimizer hash (minimap2).
* occ: Number of reference occurrences of the minimizer (at least 1; the minimizer occurs at this location).
* is_exact: True if the alignment matches the k-mer exactly (one "=" operation covers it), null without an
  alignment.
* is_anchor: Unique anchor: occurs once in the reference and matched exactly (null without an alignment).
"""


@dataclass(frozen=True, repr=False)
class MinimizerOcc:
    """Reference occurrence counts of minimizers in a minimap2 index.

    Built from the index hash tables (:meth:`from_mmi`) and optionally saved (:meth:`save`) and loaded
    (:meth:`load`). Only minimizers occurring at least :attr:`min_occ` times are stored; with the default (2), the
    table holds repeated minimizers only (about 8% of distinct minimizers and 380 MB for a human reference), and
    :meth:`lookup` returns 0 for minimizers occurring once or not at all.

    :ivar k: k-mer size of the index.
    :ivar w: Minimizer window size of the index.
    :ivar min_occ: Minimum occurrence of stored minimizers (1 or 2).
    :ivar mid_occ: Repeat threshold: one more than the occurrence of the minimizer at the ``1 - mid_occ_frac``
        quantile of distinct minimizers (minimap2 ``mid_occ`` before its preset-specific bounds).
    :ivar n_minimizer: Number of distinct minimizers in the index.
    :ivar n_occ: Number of minimizer occurrences in the index.
    :ivar n_seq: Number of reference sequences in the index.
    :ivar seq_bp: Total length of reference sequences in the index.
    :ivar hash: Minimizer hashes (sorted).
    :ivar count: Occurrence counts.
    """

    k: int
    w: int
    min_occ: int
    mid_occ: int
    n_minimizer: int
    n_occ: int
    n_seq: int
    seq_bp: int
    hash: np.ndarray = field(compare=False)
    count: np.ndarray = field(compare=False)

    @classmethod
    def from_mmi(
            cls,
            mmi_filename: str | Path,
            min_occ: int = DEFAULT_MIN_OCC,
            mid_occ_frac: float = DEFAULT_MID_OCC_FRAC,
    ) -> 'MinimizerOcc':
        """Build an occurrence table from a minimap2 index.

        Reads the hash tables of the index (not the positions or sequences); about 5 seconds for a human reference
        index with cached file pages.

        :param mmi_filename: Index filename.
        :param min_occ: Minimum occurrence of stored minimizers (1 or 2).
        :param mid_occ_frac: Fraction of the most frequent distinct minimizers that are repetitive (sets
            :attr:`mid_occ`).

        :returns: Occurrence table.

        :raises ValueError: If ``min_occ`` is not 1 or 2, or the index cannot be read.
        """
        if min_occ not in {1, 2}:
            raise ValueError(f'min_occ must be 1 or 2: {min_occ}')

        if not 0.0 <= mid_occ_frac < 1.0:
            raise ValueError(f'mid_occ_frac must be in [0, 1): {mid_occ_frac}')

        mmi_info = read_mmi_info(mmi_filename)
        _check_index(mmi_info, mmi_filename)

        hash_list = []
        count_list = []
        multi_count_list = []  # Counts of minimizers occurring more than once (for mid_occ)
        n_minimizer = 0
        n_occ = 0

        for _, hashes, count, _, _ in iter_mmi_buckets(mmi_filename):
            n_minimizer += count.shape[0]
            n_occ += int(count.sum(dtype=np.uint64))

            is_multi = count > 1
            multi_count_list.append(count[is_multi])

            keep = count >= min_occ
            hash_list.append(hashes[keep])
            count_list.append(count[keep])

        hashes = np.concatenate(hash_list) if hash_list else np.zeros(0, dtype=np.uint64)
        count = np.concatenate(count_list) if count_list else np.zeros(0, dtype=np.uint32)

        order = np.argsort(hashes, kind='stable')
        hashes = hashes[order]
        count = count[order]

        multi_count = np.sort(np.concatenate(multi_count_list)) if multi_count_list else np.zeros(0, np.uint32)

        return cls(
            k=mmi_info.k,
            w=mmi_info.w,
            min_occ=min_occ,
            mid_occ=_mid_occ(multi_count, n_minimizer, mid_occ_frac),
            n_minimizer=n_minimizer,
            n_occ=n_occ,
            n_seq=len(mmi_info.seq_len),
            seq_bp=sum(mmi_info.seq_len.values()),
            hash=hashes,
            count=count,
        )

    @classmethod
    def load(cls, filename: str | Path) -> 'MinimizerOcc':
        """Load an occurrence table saved by :meth:`save`.

        :param filename: Filename (".npz").

        :returns: Occurrence table.

        :raises ValueError: If the file is not an occurrence table or has an unknown format version.
        """
        with np.load(filename, allow_pickle=False) as npz:
            if 'meta' not in npz or 'hash' not in npz or 'count' not in npz:
                raise ValueError(f'Not a minimizer occurrence table: {filename}')

            meta = json.loads(str(npz['meta']))

            if meta.get('format_version') != _OCC_FORMAT_VERSION:
                raise ValueError(
                    f'Unknown minimizer occurrence table format version: {meta.get("format_version")} '
                    f'(expected {_OCC_FORMAT_VERSION}): {filename}'
                )

            return cls(
                **{key: int(meta[key]) for key in (
                    'k', 'w', 'min_occ', 'mid_occ', 'n_minimizer', 'n_occ', 'n_seq', 'seq_bp'
                )},
                hash=npz['hash'],
                count=npz['count'],
            )

    def save(self, filename: str | Path) -> None:
        """Save the occurrence table (uncompressed ".npz").

        :param filename: Filename.
        """
        meta = {
            'format_version': _OCC_FORMAT_VERSION,
            'k': self.k, 'w': self.w, 'min_occ': self.min_occ, 'mid_occ': self.mid_occ,
            'n_minimizer': self.n_minimizer, 'n_occ': self.n_occ, 'n_seq': self.n_seq, 'seq_bp': self.seq_bp,
        }

        with open(filename, 'wb') as out_file:
            np.savez(out_file, hash=self.hash, count=self.count, meta=np.array(json.dumps(meta)))

    def lookup(self, hashes: np.ndarray) -> np.ndarray:
        """Get reference occurrence counts of minimizers.

        :param hashes: Minimizer hashes (uint64).

        :returns: Occurrence counts (uint32), 0 for minimizers occurring fewer than :attr:`min_occ` times.
        """
        hashes = np.asarray(hashes, dtype=np.uint64)
        out = np.zeros(hashes.shape[0], dtype=np.uint32)

        if self.hash.shape[0] == 0 or hashes.shape[0] == 0:
            return out

        index = np.searchsorted(self.hash, hashes)
        index_clip = np.minimum(index, self.hash.shape[0] - 1)
        found = self.hash[index_clip] == hashes

        out[found] = self.count[index_clip[found]]

        return out

    def check_index(self, mmi_info: MmiInfo) -> None:
        """Check that the table was built from an index with the same parameters and reference.

        :param mmi_info: Index header information.

        :raises ValueError: If k, w, the number of sequences, or the total sequence length differ.
        """
        table = (self.k, self.w, self.n_seq, self.seq_bp)
        index = (mmi_info.k, mmi_info.w, len(mmi_info.seq_len), sum(mmi_info.seq_len.values()))

        if table != index:
            raise ValueError(
                f'Minimizer occurrence table does not match the index (k, w, n_seq, bp): table={table}, '
                f'index={index}'
            )

    def __repr__(self) -> str:
        """Get a short description."""
        return (
            f'MinimizerOcc(k={self.k}, w={self.w}, min_occ={self.min_occ}, mid_occ={self.mid_occ}, '
            f'n_stored={self.hash.shape[0]:,d}, n_minimizer={self.n_minimizer:,d}, n_occ={self.n_occ:,d})'
        )


class AlignSeed:
    """Seed and map query sequences to the reference with a minimap2 index.

    The minimizer occurrence table is loaded (or built from the index) when the object is created. The mappy index is
    loaded when it is first needed (:meth:`map` or :meth:`map_local`), so seed and repeat summaries
    (:meth:`seeds`, :meth:`summary`) do not need memory for the full index (about 10 GB for a human reference).

    Queries are mapped in parallel threads (:attr:`n_threads`); mappy releases the Python global interpreter lock while
    it maps.

    :param mmi_filename: minimap2 index of the reference (one part, with sequences, not homopolymer-compressed).
    :param occ: Minimizer occurrence table (:class:`MinimizerOcc`), a filename of a saved table, or None to build one
        from the index.
    :param rep_occ: Repeat threshold: minimizers occurring at least this many times are repetitive. If None, use the
        index's :attr:`MinimizerOcc.mid_occ`.
    :param score_model: Alignment score model for hit scores (PAV default if None).
    :param preset: mappy preset for mapping options (index options come from the index).
    :param map_opt: Additional mappy options (``mappy.Aligner`` keyword arguments, e.g. ``best_n``,
        ``min_chain_score``, ``min_dp_score``). Applied to genome-wide and local mapping.
    :param local_k: k-mer size of local window indexes.
    :param local_w: Minimizer window size of local window indexes.
    :param ref_fa_filename: Reference FASTA (indexed) for local windows and anchors. If None, reference sequence is
        read from the minimap2 index, which loads the index.
    :param n_threads: Threads for loading the mappy index and for mapping (:meth:`map` and :meth:`map_local`).
    """

    def __init__(
            self,
            mmi_filename: str | Path,
            occ: Optional[MinimizerOcc | str | Path] = None,
            rep_occ: Optional[int] = None,
            score_model: Optional[ScoreModel | str] = None,
            preset: Optional[str] = DEFAULT_MAP_PRESET,
            map_opt: Optional[Mapping[str, Any]] = None,
            local_k: int = DEFAULT_LOCAL_K,
            local_w: int = DEFAULT_LOCAL_W,
            ref_fa_filename: Optional[str | Path] = None,
            n_threads: int = 3,
    ) -> None:
        """Create a seed object."""
        self.mmi_filename = str(mmi_filename)
        self.mmi_info = read_mmi_info(self.mmi_filename)

        _check_index(self.mmi_info, self.mmi_filename)

        if occ is None:
            occ = MinimizerOcc.from_mmi(self.mmi_filename)
        elif not isinstance(occ, MinimizerOcc):
            occ = MinimizerOcc.load(occ)

        occ.check_index(self.mmi_info)

        if rep_occ is None:
            rep_occ = occ.mid_occ

        if rep_occ < 2:
            raise ValueError(f'Repeat threshold (rep_occ) must be at least 2: {rep_occ}')

        if not 1 <= local_k <= 28 or not 1 <= local_w <= 255:
            raise ValueError(f'Local index k must be in [1, 28] and w in [1, 255]: k={local_k}, w={local_w}')

        self.occ: MinimizerOcc = occ
        self.rep_occ: int = int(rep_occ)
        self.score_model: ScoreModel = get_score_model(score_model)
        self.preset: Optional[str] = preset
        self.map_opt: dict[str, Any] = dict(map_opt) if map_opt is not None else dict()
        self.local_k: int = local_k
        self.local_w: int = local_w
        self.ref_fa_filename: Optional[str] = str(ref_fa_filename) if ref_fa_filename is not None else None
        self.n_threads: int = max(1, n_threads)

        self._aligner = None
        self._ref_fa = None
        self._ref_fa_lock = threading.Lock()  # pysam handles are not thread-safe

    @property
    def k(self) -> int:
        """k-mer size of the index."""
        return self.mmi_info.k

    @property
    def w(self) -> int:
        """Minimizer window size of the index."""
        return self.mmi_info.w

    @property
    def aligner(self):
        """mappy aligner for the genome-wide index (loaded on first use)."""
        if self._aligner is None:
            import mappy

            aligner = mappy.Aligner(
                self.mmi_filename, preset=self.preset, n_threads=self.n_threads,
                extra_flags=_MM_F_EQX, **self.map_opt
            )

            if not aligner:
                raise RuntimeError(f'Failed to load minimap2 index: {self.mmi_filename}')

            self._aligner = aligner

        return self._aligner

    def seeds(self, seq: str, qry_id: Optional[str] = None) -> pl.DataFrame:
        """Get the minimizers of a query with their reference occurrence.

        :param seq: Query sequence.
        :param qry_id: Query ID for the "qry_id" column.

        :returns: Seed table (:const:`SEED_SCHEMA`), ordered by query position.
        """
        qry_pos, is_rev, hashes, occ = self._seed_arrays(seq)

        return pl.DataFrame(
            {
                'qry_id': pl.Series([qry_id] * qry_pos.shape[0], dtype=pl.String),
                'qry_pos': qry_pos,
                'qry_end': qry_pos + self.k,
                'is_rev': is_rev,
                'hash': hashes,
                'occ': occ,
            },
            schema=SEED_SCHEMA
        )

    def summary(self, seqs: Iterable[tuple[str, str]] | Mapping[str, str] | pl.DataFrame) -> pl.DataFrame:
        """Summarize the reference occurrence of query minimizers.

        :param seqs: Queries as (qry_id, seq) pairs, a mapping of qry_id to seq, or a table with "qry_id" and "seq"
            columns.

        :returns: Seed summary table (:const:`SEED_SUMMARY_SCHEMA`), one record per query.
        """
        rows = []

        for qry_id, seq in _iter_seqs(seqs):
            qry_pos, _, _, occ = self._seed_arrays(seq)
            is_rep = occ >= self.rep_occ

            rows.append({
                'qry_id': qry_id,
                'qry_len': len(seq),
                'n_seed': int(occ.shape[0]),
                'n_seed_multi': int(np.sum(occ >= 2)),
                'n_seed_rep': int(np.sum(is_rep)),
                'occ_med': float(np.median(occ)) if occ.shape[0] > 0 else 0.0,
                'qry_bp_rep': _covered_bp(qry_pos[is_rep], self.k, len(seq)),
            })

        return pl.DataFrame(rows, schema=SEED_SUMMARY_SCHEMA, orient='row')

    def map(
            self,
            seqs: Iterable[tuple[str, str]] | Mapping[str, str] | pl.DataFrame | str,
            seed_stats: bool = True,
    ) -> pl.DataFrame:
        """Map queries to the whole reference.

        Secondary alignments are reported (up to the mappy ``best_n`` option, 20 for the "sr" preset, and only
        alignments scoring at least a fraction of the primary alignment set by the preset), so the number of hits for a
        query is a lower bound on its copy number. Minimizers occurring more than the mapping preset's threshold (1,000
        for the "sr" preset) are mostly not used to seed hits: minimap2 keeps a few of them, up to 4,095 occurrences,
        spaced along the query, and never uses minimizers occurring more often. A repetitive query may therefore have a
        few arbitrary hits or none; use :meth:`summary` or the hit "n_seed_rep" column to identify repetitive queries.

        :param seqs: Queries as (qry_id, seq) pairs, a mapping of qry_id to seq, a table with "qry_id" and "seq"
            columns, or one sequence (qry_id is None).
        :param seed_stats: Count query minimizers ("n_seed", "n_seed_rep") and reference anchors ("n_ref_seed",
            "n_anchor") for each hit. If False, these columns are null, and queries are not sketched and hit reference
            sequence is not read.

        :returns: Hit table (:const:`SEED_HIT_SCHEMA`), hits in query order.
        """
        return self._map_queries(self.aligner, seqs, seed_stats, None, 0)

    def map_local(
            self,
            seqs: Iterable[tuple[str, str]] | Mapping[str, str] | pl.DataFrame | str,
            chrom: str,
            pos: int,
            end: int,
    ) -> pl.DataFrame:
        """Map queries to a reference window.

        Builds an index of the window (:attr:`local_k`, :attr:`local_w`) that keeps high-occurrence minimizers, so
        copies of a repeat in the window are found. Seed support ("n_seed_rep" and "n_anchor") uses genome-wide
        occurrence: a local hit without unique anchors in a repetitive query is not evidence that the query came from
        this window.

        :param seqs: Queries as (qry_id, seq) pairs, a mapping of qry_id to seq, a table with "qry_id" and "seq"
            columns, or one sequence (qry_id is None).
        :param chrom: Reference sequence.
        :param pos: Window start (0-based).
        :param end: Window end.

        :returns: Hit table (:const:`SEED_HIT_SCHEMA`) in reference coordinates. MAPQ is relative to the window.

        :raises ValueError: If the window is empty or outside the reference sequence.
        """
        import mappy

        if chrom not in self.mmi_info.seq_len:
            raise ValueError(f'Unknown reference sequence: {chrom}')

        chrom_len = self.mmi_info.seq_len[chrom]
        pos = max(0, int(pos))
        end = min(chrom_len, int(end))

        if end <= pos:
            raise ValueError(f'Empty reference window: {chrom}:{pos}-{end}')

        window_seq = self._fetch(chrom, pos, end)

        local_aligner = mappy.Aligner(
            seq=window_seq, preset=self.preset, k=self.local_k, w=self.local_w, extra_flags=_MM_F_EQX,
            **self.map_opt
        )

        if not local_aligner:
            raise RuntimeError(f'Failed to index reference window: {chrom}:{pos}-{end}')

        return self._map_queries(local_aligner, seqs, True, chrom, pos)

    def _map_queries(
            self,
            aligner,
            seqs: Iterable[tuple[str, str]] | Mapping[str, str] | pl.DataFrame | str,
            seed_stats: bool,
            chrom: Optional[str],
            ref_offset: int,
    ) -> pl.DataFrame:
        """Map queries with :attr:`n_threads` threads.

        :param aligner: mappy aligner (loaded).
        :param seqs: Queries (see :meth:`map`).
        :param seed_stats: Count query minimizers and reference anchors for each hit.
        :param chrom: Reference sequence of all hits (local window), or None for the reference sequence of each hit.
        :param ref_offset: Offset added to reference coordinates (local window start).

        :returns: Hit table (:const:`SEED_HIT_SCHEMA`), hits in query order.
        """
        def map_one(qry: tuple[Optional[str], str]) -> list[dict[str, Any]]:
            qry_id, seq = qry
            qry_pos, _, _, occ = self._seed_arrays(seq) if seed_stats else (None, None, None, None)

            return [
                self._hit_row(hit, qry_id, len(seq), qry_pos, occ, hit.ctg if chrom is None else chrom, ref_offset)
                for hit in aligner.map(seq)
            ]

        if self.n_threads > 1:
            with ThreadPoolExecutor(self.n_threads) as executor:
                hit_lists = list(executor.map(map_one, _iter_seqs(seqs)))
        else:
            hit_lists = [map_one(qry) for qry in _iter_seqs(seqs)]

        return _hit_table([row for hit_list in hit_lists for row in hit_list])

    def ref_seeds(
            self,
            chrom: str,
            pos: int,
            end: int,
            align_ops: Optional[Mapping[str, list[int]] | np.ndarray] = None,
    ) -> pl.DataFrame:
        """Get the reference minimizers in an interval with their genome-wide occurrence.

        These are the minimizers :meth:`map` and :meth:`map_local` count for a hit ("n_ref_seed" and "n_anchor"). With
        a hit's alignment (``align_ops`` of a hit table record over the same interval), each minimizer is marked as
        matched exactly by the alignment or not, and as a unique anchor or not.

        :param chrom: Reference sequence.
        :param pos: Interval start (0-based).
        :param end: Interval end.
        :param align_ops: Alignment operations over the interval (reference order; a dict with "op_code" and
            "op_len" lists, e.g. the "align_ops" column of a hit, or an (n, 2) array of op codes and lengths).

        :returns: Reference minimizer table (:const:`REF_SEED_SCHEMA`), ordered by position.

        :raises ValueError: If the interval is empty or outside the reference sequence.
        """
        if chrom not in self.mmi_info.seq_len:
            raise ValueError(f'Unknown reference sequence: {chrom}')

        pos = int(pos)
        end = int(end)

        if not 0 <= pos < end <= self.mmi_info.seq_len[chrom]:
            raise ValueError(f'Reference interval is empty or outside the reference sequence: {chrom}:{pos}-{end}')

        kmer_pos, is_rev, hashes = self._ref_seed_arrays(chrom, pos, end)
        occ = np.maximum(self.occ.lookup(hashes), 1).astype(np.uint32)

        if align_ops is not None:
            op_arr = op.row_to_arr(align_ops) if isinstance(align_ops, Mapping) else np.asarray(align_ops)

            is_exact = pl.Series(
                _kernel.exact_ref_kmer(op_arr[:, 0], op_arr[:, 1], pos, end, kmer_pos, self.k),
                dtype=pl.Boolean
            )
            is_anchor = is_exact & pl.Series(occ == 1)
        else:
            is_exact = pl.Series([None] * kmer_pos.shape[0], dtype=pl.Boolean)
            is_anchor = is_exact

        return pl.DataFrame(
            {
                'chrom': pl.Series([chrom] * kmer_pos.shape[0], dtype=pl.String),
                'pos': kmer_pos,
                'end': kmer_pos + self.k,
                'is_rev': is_rev,
                'hash': hashes,
                'occ': occ,
                'is_exact': is_exact,
                'is_anchor': is_anchor,
            },
            schema=REF_SEED_SCHEMA
        )

    def _ref_seed_arrays(self, chrom: str, pos: int, end: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Get the reference minimizers with k-mers inside an interval.

        Minimizers depend on bases up to a window away, so the sequence is sketched with flanks and minimizers with
        k-mers inside the interval are kept (the same minimizers as in the index).

        :param chrom: Reference sequence.
        :param pos: Interval start.
        :param end: Interval end.

        :returns: A tuple of k-mer start positions (int64, reference coordinates), strands (bool), and hashes (uint64).
        """
        pad = self.w + self.k
        ref_pos = max(0, pos - pad)
        ref_end = min(self.mmi_info.seq_len[chrom], end + pad)

        hashes, last_base, strand = _kernel.sketch(
            _kernel.encode_seq(self._fetch(chrom, ref_pos, ref_end)), self.w, self.k
        )

        kmer_pos = last_base - self.k + 1 + ref_pos
        keep = (kmer_pos >= pos) & (kmer_pos + self.k <= end)

        return kmer_pos[keep], strand[keep].astype(bool), hashes[keep]

    def _seed_arrays(self, seq: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Get query minimizers and their reference occurrence.

        :param seq: Query sequence.

        :returns: A tuple of k-mer start positions (int64), strands (bool), hashes (uint64), and occurrence counts
            (uint32).
        """
        if len(seq) < self.k:
            return (
                np.zeros(0, dtype=np.int64), np.zeros(0, dtype=bool), np.zeros(0, dtype=np.uint64),
                np.zeros(0, dtype=np.uint32)
            )

        hashes, last_base, strand = _kernel.sketch(_kernel.encode_seq(seq), self.w, self.k)

        return last_base - self.k + 1, strand.astype(bool), hashes, self.occ.lookup(hashes)

    def _hit_row(
            self, hit, qry_id: Optional[str], qry_len: int, qry_pos: Optional[np.ndarray], occ: Optional[np.ndarray],
            chrom: str, ref_offset: int,
    ) -> dict[str, Any]:
        """Get a hit table record for a mappy alignment.

        :param hit: mappy alignment.
        :param qry_id: Query ID.
        :param qry_len: Query length.
        :param qry_pos: Query minimizer k-mer start positions, or None to leave seed and anchor counts null.
        :param occ: Query minimizer occurrence counts.
        :param chrom: Reference sequence of the hit.
        :param ref_offset: Offset added to reference coordinates (local window start).

        :returns: Hit record.
        """
        op_arr = np.array([[op_code, op_len] for op_len, op_code in hit.cigar], dtype=np.int64).reshape(-1, 2)
        is_rev = hit.strand < 0

        pos = hit.r_st + ref_offset
        end = hit.r_en + ref_offset

        if qry_pos is not None:
            in_hit = (qry_pos >= hit.q_st) & (qry_pos + self.k <= hit.q_en)

            seed_cols = {
                'n_seed': int(np.sum(in_hit)),
                'n_seed_rep': int(np.sum(in_hit & (occ >= self.rep_occ))),
                **self._count_anchors(op_arr, chrom, pos, end),
            }
        else:
            seed_cols = dict.fromkeys(('n_seed', 'n_seed_rep', 'n_ref_seed', 'n_anchor'))

        return {
            'qry_id': qry_id,
            'chrom': chrom,
            'pos': pos,
            'end': end,
            'qry_pos': hit.q_st,
            'qry_end': hit.q_en,
            'is_rev': is_rev,
            'is_primary': hit.is_primary,
            'mapq': hit.mapq,
            'score': self.score_model.score_op_arr(op_arr),
            'identity': hit.mlen / hit.blen if hit.blen > 0 else 0.0,
            'match_bp': hit.mlen,
            'block_bp': hit.blen,
            **seed_cols,
            'align_ops': op.arr_to_row(op_arr),
        }

    def _count_anchors(self, op_arr: np.ndarray, chrom: str, pos: int, end: int) -> dict[str, int]:
        """Count reference minimizers and unique anchors of a hit.

        :param op_arr: Hit alignment operations.
        :param chrom: Reference sequence.
        :param pos: Reference start.
        :param end: Reference end.

        :returns: A dict with "n_ref_seed" (reference minimizers in the hit) and "n_anchor" (reference minimizers in
            the hit occurring once in the reference and matched exactly).
        """
        kmer_pos, _, hashes = self._ref_seed_arrays(chrom, pos, end)

        # Reference minimizers at this location occur at least once, so fewer than 2 is exactly once
        is_single = self.occ.lookup(hashes) < 2

        is_exact = _kernel.exact_ref_kmer(
            op_arr[:, 0], op_arr[:, 1], pos, end, kmer_pos[is_single], self.k
        )

        return {'n_ref_seed': int(kmer_pos.shape[0]), 'n_anchor': int(np.sum(is_exact))}

    def _fetch(self, chrom: str, pos: int, end: int) -> str:
        """Get a reference sequence from the FASTA file if set, or from the minimap2 index.

        :param chrom: Reference sequence.
        :param pos: Start.
        :param end: End.

        :returns: Sequence.

        :raises RuntimeError: If the sequence could not be read.
        """
        if self.ref_fa_filename is not None:
            with self._ref_fa_lock:
                if self._ref_fa is None:
                    self._ref_fa = pysam.FastaFile(self.ref_fa_filename)

                seq = self._ref_fa.fetch(chrom, pos, end)
        else:
            seq = self.aligner.seq(chrom, pos, end)

        if seq is None or len(seq) != end - pos:
            raise RuntimeError(f'Failed to read reference sequence: {chrom}:{pos}-{end}')

        return seq

    def __repr__(self) -> str:
        """Get a short description."""
        return f'AlignSeed({self.mmi_filename}, k={self.k}, w={self.w}, rep_occ={self.rep_occ}, occ={self.occ!r})'


def _check_index(mmi_info: MmiInfo, mmi_filename: str | Path) -> None:
    """Check that an index can be used for seeding.

    :param mmi_info: Index header information.
    :param mmi_filename: Index filename for error messages.

    :raises ValueError: If the index uses homopolymer-compressed k-mers or does not store sequences.
    """
    if mmi_info.is_hpc:
        raise ValueError(f'minimap2 index uses homopolymer-compressed k-mers (not supported): {mmi_filename}')

    if not mmi_info.has_seq:
        raise ValueError(f'minimap2 index does not store sequences (built with "--idx-no-seq"): {mmi_filename}')


def _mid_occ(multi_count: np.ndarray, n_minimizer: int, frac: float) -> int:
    """Get the minimap2 repeat threshold from occurrence counts.

    minimap2 sets the threshold to one more than the count at index ``(1 - frac) * n`` of the sorted counts of all
    distinct minimizers.

    :param multi_count: Sorted counts of minimizers occurring more than once.
    :param n_minimizer: Number of distinct minimizers.
    :param frac: Fraction of the most frequent minimizers that are repetitive.

    :returns: Threshold (at least 2).
    """
    if n_minimizer == 0 or frac <= 0.0:
        return int(np.iinfo(np.int32).max)

    index = int((1.0 - frac) * n_minimizer)
    n_single = n_minimizer - multi_count.shape[0]

    value = 1 if index < n_single else int(multi_count[min(index - n_single, multi_count.shape[0] - 1)])

    return max(value + 1, 2)


def _covered_bp(kmer_pos: np.ndarray, k: int, seq_len: int) -> int:
    """Get the number of bases covered by k-mers.

    :param kmer_pos: k-mer start positions.
    :param k: k-mer size.
    :param seq_len: Sequence length.

    :returns: Number of covered bases.
    """
    if kmer_pos.shape[0] == 0:
        return 0

    covered = np.zeros(seq_len + 1, dtype=np.int32)
    np.add.at(covered, kmer_pos, 1)
    np.add.at(covered, np.minimum(kmer_pos + k, seq_len), -1)

    return int(np.sum(np.cumsum(covered[:seq_len]) > 0))


def _iter_seqs(
        seqs: Iterable[tuple[str, str]] | Mapping[str, str] | pl.DataFrame | str,
) -> Iterable[tuple[Optional[str], str]]:
    """Iterate over queries.

    :param seqs: Queries as (qry_id, seq) pairs, a mapping of qry_id to seq, a table with "qry_id" and "seq" columns,
        or one sequence.

    :returns: An iterator of (qry_id, seq) pairs.
    """
    if isinstance(seqs, str):
        return [(None, seqs)]

    if isinstance(seqs, pl.DataFrame):
        return seqs.select('qry_id', 'seq').iter_rows()

    if isinstance(seqs, Mapping):
        return seqs.items()

    return seqs


def _hit_table(rows: list[dict[str, Any]]) -> pl.DataFrame:
    """Build a hit table.

    :param rows: Hit records.

    :returns: Hit table (:const:`SEED_HIT_SCHEMA`).
    """
    return pl.DataFrame(rows, schema=SEED_HIT_SCHEMA, orient='row')
