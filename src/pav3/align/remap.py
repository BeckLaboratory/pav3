"""Map unaligned query sequence and inserted sequence to the reference.

Two kinds of query sequence are mapped to the whole reference with :class:`pav3.aligner.AlignSeed` (a minimap2 index
through mappy):

* Unaligned query sequence between alignment records that are adjacent on the query (:func:`map_unaligned`). The
  alignments are added to the alignment tables as records with "alignment_source"
  :const:`pav3.const.ALIGNMENT_SOURCE_UNALIGNED` and are used like any other alignment record.
* Inserted sequence of intra-alignment insertions (:func:`map_insertions`). The alignments are records with
  "alignment_source" :const:`pav3.const.ALIGNMENT_SOURCE_INS` in a separate table, each linked to its insertion
  (:const:`INS_LINK_SCHEMA`).

Sequence is mapped in query orientation, as it is in the query sequence (never reverse-complemented to match the
orientation of an alignment record), so an alignment to the reverse strand of the reference is a reverse-complemented
record. Only the unaligned or inserted bases are mapped, not aligned bases around them.

Sequence that is unlikely to have a good alignment is not mapped (:func:`map_seqs`):

* No minimizers: N runs or sequence shorter than the index k-mer size.
* Repetitive: at least a proportion of the minimizers occur at least the repeat threshold times in the reference
  (:attr:`pav3.aligner.AlignSeed.rep_occ`). Mapping repeats is slow (most minimizers must be skipped and the rest have
  many candidate locations), and placements are arbitrary copies of the repeat (e.g. mobile elements and satellites).
* Longer than a maximum length.

Mapping uses the minimap2 "asm20" preset with lower chaining and alignment score thresholds
(:const:`REMAP_PRESET`, :const:`REMAP_MAP_OPT`). The "asm20" scoring keeps alignments of long sequences together
(short-read presets fragment them into many short, low-identity hits), and the lower thresholds map short sequence
(the "asm20" minimum alignment score of 200 misses sequences shorter than about 200 bp). On hs1 with a k=19, w=10
index, unique 50 bp segments with 1% SNVs map to the correct location 93% of the time (72% with MAPQ 20 or more), and
segments of 100 bp or longer 100%.

Each primary or supplementary alignment becomes an alignment record (secondary alignments are discarded), and the
low-confidence alignment model is applied, as for aligner records. Alignments of unaligned segments below the minimum
MAPQ are not added to the alignment tables; remapped insertion records below it get the "MAPQ" filter. Records of
unaligned segments are added to the untrimmed table and query-trimmed with it. Remapped insertion records from the same
insertion that overlap on the query are query-trimmed against each other.
"""

__all__ = [
    'REMAP_PRESET',
    'REMAP_MAP_OPT',
    'UNALIGNED_SEGMENT_SCHEMA',
    'REMAP_STATUS_SCHEMA',
    'INS_LINK_SCHEMA',
    'get_remap_seed',
    'get_unaligned_segments',
    'map_seqs',
    'map_unaligned',
    'map_insertions',
]

from pathlib import Path
from typing import Iterable, Optional

import numpy as np
import polars as pl
import pysam

from .. import const, schema
from ..aligner.seed import AlignSeed, MinimizerOcc
from . import op
from .features import FeatureGenerator
from .lcmodel import LCAlignModel
from .records import check_record
from .score import ScoreModel, get_score_model
from .tables import ALIGN_TABLE_SORT_ORDER, check_table, qry_order_expr
from .trim import trim_alignments_qry

REMAP_PRESET: str = 'asm20'
"""mappy preset for mapping unaligned and inserted sequence (index options come from the index)."""

REMAP_MAP_OPT: dict[str, int] = {'min_dp_score': 40, 'min_chain_score': 20, 'min_cnt': 2}
"""mappy options added to :const:`REMAP_PRESET` so sequences down to about 50 bp map ("asm20" requires an alignment
score of 200, a chain score of 40, and 3 minimizers in a chain)."""

UNALIGNED_SEGMENT_SCHEMA: dict[str, pl.DataType] = {
    'qry_id': schema.ALIGN['qry_id'],
    'qry_pos': schema.ALIGN['qry_pos'],
    'qry_end': schema.ALIGN['qry_end'],
    'flank_align_index': pl.Struct({'up': schema.ALIGN['align_index'], 'dn': schema.ALIGN['align_index']}),
}
"""Unaligned query segments between alignment records (:func:`get_unaligned_segments`).

* qry_id, qry_pos, qry_end: Unaligned query bases (forward query orientation).
* flank_align_index: Alignment indexes of the records before ("up", lower query coordinates) and after ("dn") the
  segment on the query.
"""

REMAP_STATUS_SCHEMA: dict[str, pl.DataType] = {
    'seq_index': pl.Int64,
    'qry_len': pl.Int64,
    'n_seed': pl.Int32,
    'n_seed_rep': pl.Int32,
    'status': pl.String,
    'n_record': pl.Int32,
}
"""Mapping status of each sequence (:func:`map_seqs`).

* seq_index: Index of the sequence in the input.
* qry_len: Sequence length.
* n_seed: Number of minimizers.
* n_seed_rep: Repetitive minimizers.
* status: "MAPPED" (at least one primary alignment), "NO_HIT" (mapped without a primary alignment), "SKIP_SEED"
  (no minimizers), "SKIP_REP" (repetitive), "SKIP_LEN" (too long), or "LOW_MAPQ" (unaligned segments only: all
  primary alignments below the minimum MAPQ, see :func:`map_unaligned`).
* n_record: Primary and supplementary alignments (records added for unaligned segments).
"""

INS_LINK_SCHEMA: dict[str, pl.DataType] = {
    'var_id': schema.VARIANT['id'],
    'var_align_index': schema.ALIGN['align_index'],
    'var_qry_pos': schema.VARIANT['qry_pos'],
    'var_qry_end': schema.VARIANT['qry_end'],
}
"""Columns linking remapped insertion records to the insertion (:func:`map_insertions`).

An intra-alignment variant is identified by the alignment record it was called on and its query coordinates
("var_align_index", "var_qry_pos", "var_qry_end"). "var_id" is the variant ID before integration, which may be
versioned when variant calls are integrated.

* var_id: Variant ID (unversioned).
* var_align_index: Alignment index of the record the insertion was called on.
* var_qry_pos, var_qry_end: Query coordinates of the inserted bases (forward query orientation).
"""

_STATUS_MAPPED = 'MAPPED'
_STATUS_NO_HIT = 'NO_HIT'
_STATUS_SKIP_SEED = 'SKIP_SEED'
_STATUS_SKIP_REP = 'SKIP_REP'
_STATUS_SKIP_LEN = 'SKIP_LEN'
_STATUS_LOW_MAPQ = 'LOW_MAPQ'

_FLAG_REV = 0x10
_FLAG_SUPPL = 0x800


def get_remap_seed(
        mmi_filename: str | Path,
        occ: Optional[MinimizerOcc | str | Path],
        ref_fa_filename: Optional[str | Path] = None,
        score_model: Optional[ScoreModel | str] = None,
        n_threads: int = 1,
) -> AlignSeed:
    """Get a seed object for mapping unaligned and inserted sequence.

    :param mmi_filename: Reference minimap2 index.
    :param occ: Minimizer occurrence table or its filename, or None to build it from the index.
    :param ref_fa_filename: Reference FASTA (avoids loading the index to read reference sequence).
    :param score_model: Alignment score model.
    :param n_threads: Threads for loading the index.

    :returns: Seed object with the remapping preset and options.
    """
    return AlignSeed(
        mmi_filename,
        occ=occ,
        score_model=score_model,
        preset=REMAP_PRESET,
        map_opt=REMAP_MAP_OPT,
        ref_fa_filename=ref_fa_filename,
        n_threads=n_threads,
    )


def get_unaligned_segments(
        df_align: pl.DataFrame | pl.LazyFrame,
        min_len: int = const.DEFAULT_REMAP_MIN_LEN,
) -> pl.DataFrame:
    """Get unaligned query segments between alignment records adjacent on the query.

    Segments are query bases outside every record, including filtered records. Only segments between two records are
    reported (not the ends of query sequences). Records may overlap on the query (untrimmed tables): a segment starts at
    the furthest query end of the records before it, and its upstream flank is the record reaching that end.

    :param df_align: Alignment table.
    :param min_len: Minimum segment length.

    :returns: Unaligned segments (:const:`UNALIGNED_SEGMENT_SCHEMA`), ordered by query ID and position.
    """
    return (
        df_align.lazy()
        .select('qry_id', 'qry_pos', 'qry_end', 'align_index')
        .sort('qry_id', 'qry_pos', 'qry_end', 'align_index')
        .with_columns(
            pl.col('qry_end').cum_max().over('qry_id').alias('_end_max'),
        )
        .with_columns(
            # Record reaching the furthest query end so far
            pl.when(pl.col('qry_end') == pl.col('_end_max'))
            .then(pl.col('align_index'))
            .otherwise(None)
            .forward_fill()
            .over('qry_id')
            .alias('_index_up'),
            pl.col('qry_pos').shift(-1).over('qry_id').alias('_pos_dn'),
            pl.col('align_index').shift(-1).over('qry_id').alias('_index_dn'),
        )
        .filter(
            pl.col('_pos_dn').is_not_null(),
            (pl.col('_pos_dn') - pl.col('_end_max')) >= min_len,
        )
        .select(
            pl.col('qry_id'),
            pl.col('_end_max').alias('qry_pos'),
            pl.col('_pos_dn').alias('qry_end'),
            pl.struct(
                pl.col('_index_up').alias('up'),
                pl.col('_index_dn').alias('dn'),
            ).alias('flank_align_index'),
        )
        .collect()
        .cast(UNALIGNED_SEGMENT_SCHEMA)
    )


def map_seqs(
        seqs: Iterable[str],
        align_seed: AlignSeed,
        max_len: int = const.DEFAULT_REMAP_MAX_LEN,
        max_rep_prop: float = const.DEFAULT_REMAP_MAX_REP_PROP,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Map sequences that are likely to have a good alignment.

    :param seqs: Sequences to map. The returned tables identify sequences by their index in this iterable.
    :param align_seed: Seed object (see :func:`get_remap_seed`).
    :param max_len: Do not map sequences longer than this.
    :param max_rep_prop: Do not map sequences if this proportion of minimizers or more is repetitive.

    :returns: A tuple of the primary and supplementary alignments (:const:`pav3.aligner.seed.SEED_HIT_SCHEMA` with
        "qry_id" replaced by "seq_index") and the mapping status of each sequence (:const:`REMAP_STATUS_SCHEMA`).
    """
    seqs = list(seqs)

    df_sum = align_seed.summary((str(seq_index), seq) for seq_index, seq in enumerate(seqs))

    df_status = (
        df_sum
        .select(
            pl.col('qry_id').cast(pl.Int64).alias('seq_index'),
            'qry_len', 'n_seed', 'n_seed_rep',
            (
                pl.when(pl.col('qry_len') > max_len).then(pl.lit(_STATUS_SKIP_LEN))
                .when(pl.col('n_seed') == 0).then(pl.lit(_STATUS_SKIP_SEED))
                .when(pl.col('n_seed_rep') >= max_rep_prop * pl.col('n_seed')).then(pl.lit(_STATUS_SKIP_REP))
                .otherwise(None)
                .alias('status')
            ),
        )
    )

    map_index = df_status.filter(pl.col('status').is_null())['seq_index'].to_list()

    df_hit = (
        align_seed.map([(str(seq_index), seqs[seq_index]) for seq_index in map_index])
        .filter('is_primary')
        .with_columns(pl.col('qry_id').cast(pl.Int64).alias('seq_index'))
        .select('seq_index', pl.exclude('qry_id', 'seq_index'))
    )

    df_status = (
        df_status
        .join(df_hit.group_by('seq_index').agg(pl.len().cast(pl.Int32).alias('n_record')), on='seq_index', how='left')
        .with_columns(pl.col('n_record').fill_null(0))
        .with_columns(
            pl.when(pl.col('status').is_not_null()).then(pl.col('status'))
            .when(pl.col('n_record') > 0).then(pl.lit(_STATUS_MAPPED))
            .otherwise(pl.lit(_STATUS_NO_HIT))
            .alias('status')
        )
        .sort('seq_index')
        .select(REMAP_STATUS_SCHEMA.keys())
        .cast(REMAP_STATUS_SCHEMA)
    )

    return df_hit, df_status


def map_unaligned(
        df_none: pl.DataFrame,
        qry_fa_filename: str | Path,
        df_qry_fai: pl.DataFrame,
        align_seed: AlignSeed,
        score_model: Optional[ScoreModel | str] = None,
        lc_model: Optional[LCAlignModel] = None,
        min_mapq: int = const.DEFAULT_MIN_MAPQ,
        min_len: int = const.DEFAULT_REMAP_MIN_LEN,
        max_len: int = const.DEFAULT_REMAP_MAX_LEN,
        max_rep_prop: float = const.DEFAULT_REMAP_MAX_REP_PROP,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Map unaligned query sequence between alignment records and add the alignments to the untrimmed table.

    Unaligned segments are query bases outside every record of the untrimmed table (:func:`get_unaligned_segments`).
    New records are added untrimmed. They cannot overlap records already in the table or records from other segments on
    the query, so query-trimming the table afterward trims them only against records from the same segment and does not
    change how other records are trimmed.

    Query trimming does not normally leave bases unaligned, so segments are the same as segments between query-trimmed
    records. The exceptions are not mapped: trimming a record end that is an insertion removes the inserted bases, and a
    filtered record is removed in favor of a record it contains on the query.

    Alignments below the minimum MAPQ are not added. Sequence that maps equally well to several locations gets an
    arbitrary placement, and the large variant caller would use it as an anchor or a segment of a variant (e.g. turning
    an inversion into a complex variant with pieces on other chromosomes).

    New records have "alignment_source" :const:`pav3.const.ALIGNMENT_SOURCE_UNALIGNED` and alignment indexes numbered
    after the highest index in the untrimmed table.

    :param df_none: Untrimmed alignment table.
    :param qry_fa_filename: Query FASTA (indexed).
    :param df_qry_fai: Query sequence lengths ("qry_id" and "len").
    :param align_seed: Seed object (see :func:`get_remap_seed`).
    :param score_model: Alignment score model for record features.
    :param lc_model: Low-confidence alignment model, or None to skip it.
    :param min_mapq: Alignments below this MAPQ are not added.
    :param min_len: Minimum length of unaligned segments.
    :param max_len: Do not map segments longer than this.
    :param max_rep_prop: Do not map segments if this proportion of minimizers or more is repetitive.

    :returns: A tuple of the untrimmed table with the new records and a table of segments
        (:const:`UNALIGNED_SEGMENT_SCHEMA` and the :const:`REMAP_STATUS_SCHEMA` columns except "seq_index").
    """
    score_model = get_score_model(score_model)
    df_qry_fai = _fai(df_qry_fai)

    df_seg = get_unaligned_segments(df_none, min_len=min_len)

    # Map
    with pysam.FastaFile(str(qry_fa_filename)) as qry_fa:
        df_hit, df_status = map_seqs(
            (qry_fa.fetch(qry_id, qry_pos, qry_end) for qry_id, qry_pos, qry_end in (
                df_seg.select('qry_id', 'qry_pos', 'qry_end').iter_rows()
            )),
            align_seed,
            max_len=max_len,
            max_rep_prop=max_rep_prop,
        )

    # Alignments below the minimum MAPQ are not added. They are arbitrary placements of sequence mapping equally well to
    # several locations, and large variant calling would use them as anchors and segments.
    df_hit = df_hit.filter(pl.col('mapq') >= min_mapq)

    df_seg = df_seg.hstack(
        df_status
        .join(df_hit.group_by('seq_index').agg(pl.len().cast(pl.Int32).alias('_n_pass')), on='seq_index', how='left')
        .sort('seq_index')
        .with_columns(
            pl.when(pl.col('status') == _STATUS_MAPPED, pl.col('_n_pass').is_null())
            .then(pl.lit(_STATUS_LOW_MAPQ))
            .otherwise(pl.col('status'))
            .alias('status'),
            pl.col('_n_pass').fill_null(0).alias('n_record'),
        )
        .select(pl.exclude('_n_pass', 'seq_index'))
    )

    df_new = _hits_to_records(
        df_hit=df_hit,
        df_src=df_seg.select('qry_id', 'qry_pos').with_row_index('seq_index').cast({'seq_index': pl.Int64}),
        df_qry_fai=df_qry_fai,
        df_table=df_none,
        score_model=score_model,
        lc_model=lc_model,
        min_mapq=min_mapq,
        alignment_source=const.ALIGNMENT_SOURCE_UNALIGNED,
        start_index=int(df_none['align_index'].max()) + 1 if df_none.height > 0 else 0,
    )

    if df_new.height == 0:
        return df_none, df_seg

    return _add_records(df_none, df_new.drop('seq_index')), df_seg


def map_insertions(
        df_ins: pl.DataFrame | pl.LazyFrame,
        df_qry_fai: pl.DataFrame,
        align_seed: AlignSeed,
        start_index: int,
        df_table: Optional[pl.DataFrame] = None,
        score_model: Optional[ScoreModel | str] = None,
        lc_model: Optional[LCAlignModel] = None,
        min_mapq: int = const.DEFAULT_MIN_MAPQ,
        min_len: int = const.DEFAULT_REMAP_MIN_LEN,
        max_len: int = const.DEFAULT_REMAP_MAX_LEN,
        max_rep_prop: float = const.DEFAULT_REMAP_MAX_REP_PROP,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Map the inserted sequence of intra-alignment insertions.

    Inserted sequence is mapped in query orientation: the reverse complement of the variant sequence ("seq", reference
    orientation) for insertions called on reverse-complemented alignment records ("qry_rev"). Records from the same
    insertion are query-trimmed against each other, never against records from other insertions (insertions called on
    redundant alignment records may share query bases).

    Records have "alignment_source" :const:`pav3.const.ALIGNMENT_SOURCE_INS`, alignment indexes numbered from
    `start_index`, and columns linking them to the insertion (:const:`INS_LINK_SCHEMA`).

    :param df_ins: Intra-alignment variant table with insertions (other variant types and insertions shorter than
        `min_len` are ignored). Requires columns "id", "vartype", "varlen", "qry_id", "qry_pos", "qry_end", "qry_rev",
        "align_source", and "seq".
    :param df_qry_fai: Query sequence lengths ("qry_id" and "len").
    :param align_seed: Seed object (see :func:`get_remap_seed`).
    :param start_index: First alignment index for records (one more than the highest index in the alignment tables).
    :param df_table: Alignment table whose columns and types the records take (feature columns are computed for the
        columns in this table). If None, records have the :const:`pav3.schema.ALIGN` columns and default features.
    :param score_model: Alignment score model for record features.
    :param lc_model: Low-confidence alignment model, or None to skip it.
    :param min_mapq: Records below this MAPQ get the "MAPQ" filter.
    :param min_len: Minimum insertion length.
    :param max_len: Do not map insertions longer than this.
    :param max_rep_prop: Do not map insertions if this proportion of minimizers or more is repetitive.

    :returns: A tuple of remapped insertion records (alignment table columns followed by :const:`INS_LINK_SCHEMA`),
        ordered by query ID and position, and a table of insertions (:const:`INS_LINK_SCHEMA` and the
        :const:`REMAP_STATUS_SCHEMA` columns except "seq_index").
    """
    score_model = get_score_model(score_model)
    df_qry_fai = _fai(df_qry_fai)

    df_ins = (
        df_ins.lazy()
        .filter(
            pl.col('vartype') == 'INS',
            pl.col('varlen') >= min_len,
        )
        .select(
            pl.col('id').alias('var_id'),
            pl.col('align_source').list.first().alias('var_align_index'),
            pl.col('qry_id'),
            pl.col('qry_pos').alias('var_qry_pos'),
            pl.col('qry_end').alias('var_qry_end'),
            'qry_rev',
            'seq',
        )
        .sort('qry_id', 'var_qry_pos', 'var_align_index')
        .collect()
    )

    df_hit, df_status = map_seqs(
        (
            _rev_compl(seq) if qry_rev else seq
            for seq, qry_rev in df_ins.select('seq', 'qry_rev').iter_rows()
        ),
        align_seed,
        max_len=max_len,
        max_rep_prop=max_rep_prop,
    )

    df_link = df_ins.select(*INS_LINK_SCHEMA.keys()).cast(INS_LINK_SCHEMA)

    df_ins_status = df_link.hstack(df_status.drop('seq_index'))

    df_src = (
        df_ins
        .select('qry_id', pl.col('var_qry_pos').alias('qry_pos'))
        .with_row_index('seq_index')
        .cast({'seq_index': pl.Int64})
    )

    df_rec = _hits_to_records(
        df_hit=df_hit,
        df_src=df_src,
        df_qry_fai=df_qry_fai,
        df_table=df_table,
        score_model=score_model,
        lc_model=lc_model,
        min_mapq=min_mapq,
        alignment_source=const.ALIGNMENT_SOURCE_INS,
        start_index=start_index,
    )

    rec_cols = [col for col in df_rec.columns if col != 'seq_index']

    if df_rec.height > 0:
        # Query-trim per insertion: a temporary query ID per insertion keeps records from different insertions apart
        df_rec = df_rec.with_columns(
            (pl.col('qry_id') + pl.lit('\t') + pl.col('seq_index').cast(pl.String)).alias('_qry_id_ins'),
        )

        df_fai_ins = (
            df_rec
            .select('_qry_id_ins', 'qry_id').unique()
            .join(df_qry_fai, on='qry_id', how='left')
            .select(pl.col('_qry_id_ins').alias('qry_id'), 'len')
        )

        df_trim = _trim_overlapping(
            df_rec.select(
                pl.exclude('qry_id', '_qry_id_ins'), pl.col('_qry_id_ins').alias('qry_id')
            ),
            df_fai_ins,
            score_model
        )

        df_rec = (
            df_trim
            .with_columns(pl.col('qry_id').str.split('\t').list.first().alias('qry_id'))
            .join(df_link.with_row_index('seq_index').cast({'seq_index': pl.Int64}), on='seq_index', how='left')
            .with_columns(qry_order_expr())
            .sort('qry_id', 'qry_pos', 'qry_end', 'align_index')
            .select(*rec_cols, *INS_LINK_SCHEMA.keys())
        )

    else:
        df_rec = df_rec.select(rec_cols).with_columns(
            pl.lit(None, dtype=dtype).alias(col) for col, dtype in INS_LINK_SCHEMA.items()
        )

    return df_rec, df_ins_status


def _hits_to_records(
        df_hit: pl.DataFrame,
        df_src: pl.DataFrame,
        df_qry_fai: pl.DataFrame,
        df_table: Optional[pl.DataFrame],
        score_model: ScoreModel,
        lc_model: Optional[LCAlignModel],
        min_mapq: int,
        alignment_source: int,
        start_index: int,
) -> pl.DataFrame:
    """Get alignment records for mapped sequences.

    Hit query coordinates are relative to the mapped sequence (forward orientation), which starts at "qry_pos" of the
    sequence's row in `df_src`.

    :param df_hit: Primary and supplementary alignments (from :func:`map_seqs`).
    :param df_src: Mapped sequences ("seq_index", "qry_id", and "qry_pos").
    :param df_qry_fai: Query sequence lengths.
    :param df_table: Alignment table whose columns and types records take, or None for :const:`pav3.schema.ALIGN` and
        default features.
    :param score_model: Alignment score model.
    :param lc_model: Low-confidence alignment model, or None.
    :param min_mapq: Minimum MAPQ.
    :param alignment_source: Value of the "alignment_source" column.
    :param start_index: First alignment index.

    :returns: Alignment records with a "seq_index" column, ordered by query position, with alignment indexes in that
        order.
    """
    qry_len = dict(df_qry_fai.select('qry_id', 'len').iter_rows())
    src = {seq_index: (qry_id, qry_pos) for seq_index, qry_id, qry_pos in df_src.select(
        'seq_index', 'qry_id', 'qry_pos'
    ).iter_rows()}

    rows = []
    seen = set()

    for hit in df_hit.iter_rows(named=True):
        seq_index = hit['seq_index']
        qry_id, seg_pos = src[seq_index]
        contig_len = qry_len[qry_id]

        op_arr = op.row_to_arr(hit['align_ops'])

        qry_pos = seg_pos + hit['qry_pos']
        qry_end = seg_pos + hit['qry_end']

        is_rev = hit['is_rev']
        clip_l, clip_r = (contig_len - qry_end, qry_pos) if is_rev else (qry_pos, contig_len - qry_end)

        op_list = [op_arr]

        if clip_l > 0:
            op_list.insert(0, np.array([[op.H, clip_l]], dtype=op_arr.dtype))

        if clip_r > 0:
            op_list.append(np.array([[op.H, clip_r]], dtype=op_arr.dtype))

        flags = (_FLAG_REV if is_rev else 0) | (_FLAG_SUPPL if seq_index in seen else 0)
        seen.add(seq_index)

        rows.append({
            'chrom': hit['chrom'],
            'pos': hit['pos'],
            'end': hit['end'],
            'align_index': None,
            'filter': ['MAPQ'] if hit['mapq'] < min_mapq else [],
            'qry_id': qry_id,
            'qry_pos': qry_pos,
            'qry_end': qry_end,
            'qry_order': None,
            'rg': None,
            'mapq': hit['mapq'],
            'is_rev': is_rev,
            'flags': flags,
            'align_ops': op.arr_to_row(np.concatenate(op_list)),
            'alignment_source': alignment_source,
            'seq_index': seq_index,
        })

    df = pl.DataFrame(rows, schema=schema.ALIGN | {'seq_index': pl.Int64}, orient='row')

    # Columns and features of the target table
    if df_table is not None:
        cols = list(df_table.columns)
        table_schema = {col: dtype for col, dtype in df_table.schema.items() if col in cols}
    else:
        cols = list(schema.ALIGN.keys()) + list(FeatureGenerator.get_feature_list(None))
        table_schema = {}

    if 'alignment_source' not in cols:
        cols.insert(cols.index('align_ops') + 1 if 'align_ops' in cols else len(cols), 'alignment_source')

    feature_cols = [col for col in cols if col not in schema.ALIGN]

    df = FeatureGenerator(features=feature_cols or None, score_model=score_model, force_all=True)(
        df, df_qry_fai=df_qry_fai
    )

    if lc_model is not None and df.height > 0:
        filter_loc = lc_model(df, existing_score_model=score_model, df_qry_fai=df_qry_fai)

        df = df.with_columns(
            pl.when(pl.Series(filter_loc))
            .then(pl.col('filter').list.concat(pl.Series(['LCALIGN'])))
            .otherwise(pl.col('filter'))
            .alias('filter')
        )

    df = (
        df
        .sort('qry_id', 'qry_pos', 'qry_end', 'seq_index')
        .with_columns(
            (pl.int_range(pl.len(), dtype=pl.Int64) + start_index).cast(schema.ALIGN['align_index'])
            .alias('align_index'),
        )
        .with_columns(qry_order_expr())
        .select(*cols, 'seq_index')
        .cast(table_schema)
    )

    for row in df.iter_rows(named=True):
        check_record(row, df_qry_fai)

    return df


def _trim_overlapping(
        df: pl.DataFrame,
        df_qry_fai: pl.DataFrame,
        score_model: ScoreModel,
) -> pl.DataFrame:
    """Query-trim records that overlap other records on the same query sequence.

    Records that do not overlap another record are returned as they are, and only query sequences with overlapping
    records are trimmed.

    :param df: Alignment records.
    :param df_qry_fai: Query sequence lengths.
    :param score_model: Alignment score model.

    :returns: Query-trimmed records with the same columns, in the order of `df` (records removed by trimming are
        dropped).
    """
    qry_overlap = (
        df
        .sort('qry_id', 'qry_pos', 'qry_end')
        .filter(
            (pl.col('qry_pos') < pl.col('qry_end').cum_max().shift(1).over('qry_id'))
        )
        .select('qry_id').unique()
    )

    if qry_overlap.height == 0:
        return df

    is_overlap = pl.col('qry_id').is_in(qry_overlap['qry_id'].implode())

    df_trim = trim_alignments_qry(
        df=df.filter(is_overlap),
        df_qry_fai=df_qry_fai.filter(is_overlap),
        score_model=score_model,
    )

    return (
        pl.concat([df.filter(~is_overlap), df_trim.select(df.columns).cast(df.schema)])
        .join(df.select('align_index').with_row_index('_order'), on='align_index', how='left')
        .sort('_order')
        .drop('_order')
    )


def _add_records(df: pl.DataFrame, df_new: pl.DataFrame) -> pl.DataFrame:
    """Add records to an alignment table, update query order, and sort.

    :param df: Alignment table.
    :param df_new: Records to add.

    :returns: Alignment table with the new records.
    """
    df = (
        pl.concat([df, df_new.select(df.columns).cast(df.schema)])
        .with_columns(qry_order_expr())
        .sort(ALIGN_TABLE_SORT_ORDER)
    )

    check_table(df)

    return df


def _fai(df_qry_fai: pl.DataFrame) -> pl.DataFrame:
    """Get a query FAI table with "qry_id" and "len" columns.

    :param df_qry_fai: Query FAI table ("qry_id" or "chrom", and "len").

    :returns: Query FAI table.
    """
    if 'chrom' in df_qry_fai.columns and 'qry_id' not in df_qry_fai.columns:
        df_qry_fai = df_qry_fai.rename({'chrom': 'qry_id'})

    return df_qry_fai.select('qry_id', 'len')


_COMP = str.maketrans('ACGTNacgtn', 'TGCANtgcan')


def _rev_compl(seq: str) -> str:
    """Reverse complement a sequence.

    :param seq: Sequence.

    :returns: Reverse complement.
    """
    return seq.translate(_COMP)[::-1]
