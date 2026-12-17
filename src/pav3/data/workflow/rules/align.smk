"""Align query sequences and create tables of alignment records.

Query sequences are aligned to the reference (rule "align_map"), or existing alignments are imported (alignment
importing, rule "align_import", "align_{hap}" columns of the assembly table). Both write the same bgzipped SAM file
(SEQ and QUAL removed), which "align_tables" reads.

Query sequences are aligned to the reference and pulled into a table of alignment records with schema
`pav3.schema.ALIGN`. Alignment trimming is applied to resolve redundantly-aligned query sequences (i.e. same bases
of a query sequence in more than one alignment record), then trimmed again to eliminate reference redundancy (i.e.
multiple alignment records covering the same reference bases). Variant discovery will use all three alignment tables
(no trimming, query trimmed, query & reference trimmed) to make calls.
"""


import gzip
import os

import agglovar
import pav3
import polars as pl

global PAV_CONFIG
global expand
global shell
global temp
global get_config
global get_override_config
global ASM_TABLE
global PIPELINE_DIR
global POLARS_MAX_THREADS
global REF_FA
global REF_FAI


#
# Definitions
#

def align_index_files(
        wildcards: dict[str, str]
):
    """
    Get a list of reference index files needed by an aligner.

    Args:
        wildcards: Rule wildcards.

    Returns:
        Alignment index file list.
    """

    aligner = pav3.params.PavParams(wildcards['asm_name'], PAV_CONFIG, ASM_TABLE).aligner

    # Known aligners
    if aligner == 'minimap2':
        return []

    # New aligners: Fill in indices and create rules to generate the indices.

    # Default to no index files
    return []


def align_remap_files(
        wildcards: dict[str, str]
) -> dict[str, str]:
    """
    Get reference minimap2 index files for mapping unaligned query sequence between alignment records.

    Args:
        wildcards: Rule wildcards.

    Returns:
        A dict of input files (empty if "align_remap" is disabled).
    """
    if not pav3.params.PavParams(wildcards['asm_name'], PAV_CONFIG, ASM_TABLE).align_remap:
        return {}

    return {
        'ref_mmi': 'data/ref/ref.mmi',
        'ref_mmi_occ': 'data/ref/ref.mmi.occ.npz',
    }


def align_tables_sam(
        wildcards: dict[str, str]
) -> str:
    """
    Get the alignment file read by "align_tables": imported alignments ("align_import") or alignments made by PAV
    ("align_map").

    Args:
        wildcards: Rule wildcards.

    Returns:
        Alignment file (bgzipped SAM).
    """
    if pav3.pipeline.get_align_import_path(wildcards.asm_name, wildcards.hap, ASM_TABLE, PAV_CONFIG) is not None:
        return 'temp/{asm_name}/align/align_import_{hap}.sam.gz'

    return 'temp/{asm_name}/align/align_map_{hap}.sam.gz'


def align_import_input(
        wildcards: dict[str, str]
) -> dict[str, str]:
    """
    Get input files for importing alignments.

    The alignment file is an input, so a changed alignment file re-runs the import and the rules after it. The
    reference information table (checksums) is needed unless checksums are skipped for SAM or BAM
    ("align_import_skip_checksum"; CRAM is always checked).

    Args:
        wildcards: Rule wildcards.

    Returns:
        A dict of input files.
    """
    align_path = pav3.pipeline.get_align_import_path(wildcards.asm_name, wildcards.hap, ASM_TABLE, PAV_CONFIG)

    if align_path is None:
        raise ValueError(
            f'No alignment file to import for {wildcards.asm_name} haplotype {wildcards.hap} ("align_{wildcards.hap}" '
            f'column of the assembly table, see "align_import")'
        )

    input_dict = {'align': align_path}

    skip_checksum = pav3.params.PavParams(wildcards.asm_name, PAV_CONFIG, ASM_TABLE).align_import_skip_checksum

    if not skip_checksum or pav3.io.detect_align_format(align_path) == 'cram':
        input_dict['ref_info'] = 'data/ref/ref_info.parquet'

    return input_dict


#
# Rules
#

# Run all alignments
localrules: align

rule align:
    input:
        align=lambda wildcards: pav3.pipeline.expand_pattern(
            'results/{asm_name}/align/{hap}/align_trim-qryref.parquet', ASM_TABLE, PAV_CONFIG
        )


# Create a depth BED file for alignments.
rule align_depth:
    input:
        pq='results/{asm_name}/align/{hap}/align_trim-{trim}.parquet',
        ref_fofn='data/ref/ref.fofn'
    output:
        pq='results/{asm_name}/align/depth/depth_{side}_{hap}_trim-{trim}_filt-{filt}.parquet'
    wildcard_constraints:
        side=r'qry|ref',
        filt=r'retain|drop'
    threads: POLARS_MAX_THREADS
    run:
        pav3.align.tables.align_depth_table(
            df=pl.read_parquet(input.pq),
            df_fai=agglovar.fa.read_fai(pav3.pipeline.expand_fofn(input.ref_fofn)[1]),
            coord_cols=wildcards.side,
            retain_filtered=wildcards.filt == 'retain'
        ).write_parquet(output.pq)

# Get alignment BED for one part (one aligned cell or split BAM) in one assembly.
rule align_tables:
    input:
        unpack(align_remap_files),
        sam=align_tables_sam,
        ref_fofn='data/ref/ref.fofn',
        qry_fofn='data/query/{asm_name}/query_{hap}.fofn'
    output:
        pq_premerge='results/{asm_name}/align/{hap}/align_premerge.parquet',
        pq_none='results/{asm_name}/align/{hap}/align_trim-none.parquet',
        pq_qry='results/{asm_name}/align/{hap}/align_trim-qry.parquet',
        pq_qryref='results/{asm_name}/align/{hap}/align_trim-qryref.parquet',
        pq_merge='results/{asm_name}/align/{hap}/align_merge.parquet',
        pq_filled='results/{asm_name}/align/{hap}/align_merge_filled_loci.parquet',
        align_head='results/{asm_name}/align/{hap}/align_headers.gz'
    threads: 1
    run:
        with pav3.workflow.perf.perf_log(rule, wildcards, PAV_CONFIG, ASM_TABLE):
            # Get parameters
            pav_params = pav3.params.PavParams(wildcards.asm_name, PAV_CONFIG, ASM_TABLE)

            qry_fa_filename, qry_fai_filename = pav3.pipeline.expand_fofn(input.qry_fofn)[:2]
            qry_fa_filename = str(qry_fa_filename)
            ref_fa_filename = str(pav3.pipeline.expand_fofn(input.ref_fofn)[0])

            df_qry_fai = agglovar.fa.read_fai(qry_fai_filename, name='qry_id')

            # Get score and LC models
            score_model = pav3.params.get_score_model(pav_params.align_score_model)
            lc_model = pav3.align.lcmodel.get_model(pav_params.lc_model)

            def check_bases(df, what, expr=None):
                """Check matched bases of alignment records (rows matching `expr` if given) in debug mode."""
                if pav_params.debug:
                    try:
                        pav3.align.records.check_matched_bases(
                            df if expr is None else df.filter(expr), ref_fa_filename, qry_fa_filename
                        )
                    except Exception as e:
                        raise ValueError(f'Failed to check matched bases {what}: {wildcards.asm_name}-{wildcards.hap}: {e}') from e

            # Trim-none: Read alignments as a BED file.
            df_none = pav3.align.tables.sam_to_align_table(
                sam_path=Path(input.sam),
                df_qry_fai=df_qry_fai,
                min_mapq=pav_params.min_mapq,
                score_model=score_model,
                lc_model=lc_model,
                ref_fa_filename=ref_fa_filename,
                qry_fa_filename=qry_fa_filename,
            )

            check_bases(df_none, 'before trimming')

            # Apply depth filter
            if pav_params.align_trim_max_depth > 0:
                df_none = pav3.align.tables.align_depth_filter(
                    df_none,
                    df_depth=None,
                    max_depth=pav_params.align_trim_max_depth,
                    max_overlap=pav_params.align_trim_max_depth_prop
                )

            # Untrimmed alignments before alignment finishing. Alignment indexes of merged and extended records are
            # numbered after the highest index in this table.
            df_none.write_parquet(output.pq_premerge)

            # Alignment finishing (trim-none is the finished table). First pass: merge fragmented alignment records.
            # Second pass: map unaligned sequence, extend records into the unaligned sequence that remains, and merge
            # mapped and extended records. Merging and extension use the same parameters.
            finish_kwargs = dict(
                ref_fa_filename=ref_fa_filename,
                qry_fa_filename=qry_fa_filename,
                df_qry_fai=df_qry_fai,
                score_model=score_model,
                lc_model=lc_model,
                flank=pav_params.align_merge_flank,
                zdrop=pav_params.align_merge_zdrop,
                zdrop_score_model=pav_params.align_merge_zdrop_model,
                n_threads=threads,
            )

            merge_kwargs = dict(finish_kwargs, max_gap=pav_params.align_merge_max_gap)

            if pav_params.align_merge:
                df_none, df_merge = pav3.align.merge.merge_alignments(
                    df_none=df_none,
                    df_qry=pav3.align.trim.trim_alignments_qry(
                        df=df_none,
                        df_qry_fai=df_qry_fai,
                        score_model=score_model,
                    ),
                    **merge_kwargs,
                )

                print(
                    f'Alignment finishing (pass 1), records merged ({wildcards.asm_name}-{wildcards.hap}): '
                    f'{(df_merge["status"] == "MERGED").sum():,d} of {df_merge.height:,d} junctions',
                    flush=True
                )

                check_bases(
                    df_none, 'in merged alignment records',
                    pl.col('align_index').is_in(df_merge['align_index'].drop_nulls().implode())
                )
            else:
                df_merge = pl.DataFrame([], schema=pav3.align.merge.MERGE_TABLE_SCHEMA)

            # Second finishing pass: map unaligned query sequence between alignment records, extend records into the
            # unaligned sequence that remains, and repeat both on sequence the extensions changed. New records are added to
            # trim-none and query-trimmed with it.
            if pav_params.align_remap or pav_params.align_extend:
                align_seed = pav3.align.remap.get_remap_seed(
                    input.ref_mmi, input.ref_mmi_occ,
                    score_model=score_model,
                    n_threads=threads,
                ) if pav_params.align_remap else None

                qry_bp = (df_none['qry_end'] - df_none['qry_pos']).sum()

                df_none, df_merge, df_remap_seg = pav3.align.merge.map_and_extend(
                    df_none=df_none,
                    df_merge=df_merge,
                    align_seed=align_seed,
                    extend=pav_params.align_extend,
                    min_len=pav_params.remap_min_len,
                    min_mapq=pav_params.min_mapq,
                    max_len=pav_params.remap_max_len,
                    max_rep_prop=pav_params.remap_max_rep_prop,
                    **finish_kwargs,
                )

                del align_seed  # Release the minimap2 index

                for (round_n,), df_round in df_remap_seg.group_by('round', maintain_order=True):
                    print(
                        f'Alignment finishing (pass 2), unaligned query sequence mapped '
                        f'({wildcards.asm_name}-{wildcards.hap}, round {round_n}): '
                        + pav3.align.remap.status_summary(df_round),
                        flush=True
                    )

                df_ext = df_merge.filter(pav3.align.merge.is_extension_expr())

                print(
                    f'Alignment finishing (pass 2), records extended ({wildcards.asm_name}-{wildcards.hap}): '
                    f'{(df_ext["status"] == "EXTENDED").sum():,d} of {df_ext.height:,d} record ends',
                    flush=True
                )

                print(
                    f'Alignment finishing (pass 2), aligned query bases added by mapping and extension '
                    f'({wildcards.asm_name}-{wildcards.hap}): '
                    f'{(df_none["qry_end"] - df_none["qry_pos"]).sum() - qry_bp:,d}',
                    flush=True
                )

                check_bases(
                    df_none, 'in mapped and extended records',
                    pl.col('alignment_source').is_in([
                        pav3.const.ALIGNMENT_SOURCE_UNALIGNED, pav3.const.ALIGNMENT_SOURCE_EXTEND
                    ])
                )

                # Merge mapped and extended records into colinear neighboring records. A gap the first pass could not
                # fill is filled on either side of a mapped record or between extended records.
                if pav_params.align_merge:
                    df_none, df_merge = pav3.align.merge.merge_remapped(
                        df_none=df_none,
                        df_merge=df_merge,
                        **merge_kwargs,
                    )

                    df_merge_2 = df_merge.filter(
                        pl.col('merge_pass') == 2, ~pav3.align.merge.is_extension_expr()
                    )

                    print(
                        f'Alignment finishing (pass 2), extended and mapped records merged '
                        f'({wildcards.asm_name}-{wildcards.hap}): '
                        f'{(df_merge_2["status"] == "MERGED").sum():,d} of {df_merge_2.height:,d} junctions',
                        flush=True
                    )

                    check_bases(
                        df_none, 'in merged extended and mapped records',
                        pl.col('align_index').is_in(df_merge_2['align_index'].drop_nulls().implode())
                    )

            df_merge.write_parquet(output.pq_merge)

            pav3.align.merge.get_filled_loci(df_merge).write_parquet(output.pq_filled)

            df_none.write_parquet(output.pq_none)

            # Trim-qry
            df_qry = pav3.align.trim.trim_alignments_qry(
                df=df_none,
                df_qry_fai=df_qry_fai,
                score_model=score_model,
            )

            try:
                for row in df_qry.iter_rows(named=True):
                    pav3.align.records.check_record(row, df_qry_fai)
            except Exception as e:
                raise ValueError(f'Failed to check alignment records (qry trimmed): {wildcards.asm_name}-{wildcards.hap}: {e}') from e

            check_bases(df_qry, 'post trimming (qry trimmed)')

            df_qry.write_parquet(output.pq_qry)

            # Trim-ref
            df_qryref = pav3.align.trim.trim_alignments_ref(
                df=df_qry,
                df_qry_fai=df_qry_fai,
                score_model=score_model,
                on_qry=pav_params.redundant_callset
            )

            try:
                for row in df_qryref.iter_rows(named=True):
                    pav3.align.records.check_record(row, df_qry_fai)
            except Exception as e:
                raise ValueError(f'Failed to check alignment records (qry & ref trimmed): {wildcards.asm_name}-{wildcards.hap}: {e}') from e

            check_bases(df_qryref, 'post trimming (qry & ref trimmed)')

            df_qryref.write_parquet(output.pq_qryref)

            # Write SAM headers (header lines before the first record, blank lines skipped)
            with gzip.open(input.sam, 'rt', encoding='utf-8') as in_file:
                with gzip.open(output.align_head, 'wt', encoding='utf-8') as out_file:
                    for line in in_file:
                        if not line.strip():
                            continue

                        if not line.startswith('@'):
                            break

                        out_file.write(line)



# Import existing alignments (alignment importing). Alignments are checked against the reference and the assembly
# (pav3.align.external) and written in the same form as "align_map" output.
rule align_import:
    input:
        unpack(align_import_input),
        ref_fofn='data/ref/ref.fofn',
        qry_fofn='data/query/{asm_name}/query_{hap}.fofn'
    output:
        sam=temp('temp/{asm_name}/align/align_import_{hap}.sam.gz')
    threads: 1
    run:
        with pav3.workflow.perf.perf_log(rule, wildcards, PAV_CONFIG, ASM_TABLE):
            pav_params = pav3.params.PavParams(wildcards.asm_name, PAV_CONFIG, ASM_TABLE)

            ref_fa, ref_fai = [str(path) for path in pav3.pipeline.expand_fofn(input.ref_fofn)[:2]]
            qry_fa, qry_fai = [str(path) for path in pav3.pipeline.expand_fofn(input.qry_fofn)[:2]]

            print(f'Importing alignments ({wildcards.asm_name}-{wildcards.hap}): {input.align}', flush=True)

            stats = pav3.align.external.import_alignments(
                align_path=input.align,
                out_sam=output.sam,
                ref_fa=ref_fa,
                ref_fai=ref_fai,
                qry_fa=qry_fa,
                qry_fai=qry_fai,
                ref_info=input.get('ref_info', None),
                check_md5=not pav_params.align_import_skip_checksum,
                check_seq=pav_params.align_import_check_seq,
                threads=threads,
            )

            if stats['check_md5']:
                md5_msg = (
                    f'{stats["md5_checked"]:,d} of {stats["sq_ref"]:,d} header sequences in the reference checked '
                    f'({stats["md5_missing"]:,d} without a checksum)'
                )
            else:
                md5_msg = 'skipped ("align_import_skip_checksum")'

            print(
                f'Imported alignments ({wildcards.asm_name}-{wildcards.hap}): {stats["format"].upper()}, '
                f'{stats["records"]:,d} records ({stats["unmapped"]:,d} unmapped, {stats["secondary"]:,d} secondary), '
                f'reference checksums: {md5_msg}, '
                f'SEQ compared to the assembly: '
                + (f'{stats["seq_checked"]:,d} records' if pav_params.align_import_check_seq else 'no'),
                flush=True
            )


# Map query to reference
rule align_map:
    input:
        ref_fofn='data/ref/ref.fofn',
        qry_fofn='data/query/{asm_name}/query_{hap}.fofn',
        align_index=align_index_files
    output:
        sam=temp('temp/{asm_name}/align/align_map_{hap}.sam.gz')
    threads: 4
    run:
        with pav3.workflow.perf.perf_log(rule, wildcards, PAV_CONFIG, ASM_TABLE):
            pav_params = pav3.params.PavParams(wildcards.asm_name, PAV_CONFIG, ASM_TABLE)

            aligner = pav_params.aligner

            ref_fa = str(pav3.pipeline.expand_fofn(input.ref_fofn)[0])
            qry_fa = str(pav3.pipeline.expand_fofn(input.qry_fofn)[0])

            if os.stat(qry_fa).st_size == 0:
                raise RuntimeError(f'Query file is empty: {qry_fa}')

            # Get alignment command
            if aligner == 'minimap2':
                align_cmd = (
                    f"""minimap2 """
                        f"""--secondary=no -a -t {threads} --eqx """
                        f"""{pav_params.align_params} """
                        f"""{ref_fa} {qry_fa}"""
                )

            else:
                raise RuntimeError(f'Unknown alignment program (aligner parameter): {wildcards.asm_name}-{wildcards.hap}: {pav_params.aligner}')

            # Run alignment
            if pav_params.verbose:
                print(f'Aligning {wildcards.asm_name}-{wildcards.hap}: {align_cmd}', flush=True)

            # Temporary file read once (UTF-8 text)
            with pav3.io.BGZFWriterIO(output.sam, compresslevel=1) as out_file:
                for line in shell(align_cmd, iterable=True):
                    out_file.write(pav3.align.external.strip_seq_qual(line))
                    out_file.write('\n')


#
# Export alignments (optional feature)
#

def _align_export_all(wildcards):

    if 'trim' in config:
        trim_set = set(config['trim'].strip().split(','))
    else:
        trim_set = {'qryref'}

    if 'export_fmt' in config:
        ext_set = set(config['export_fmt'].strip().split(','))
    else:
        ext_set = {'cram'}

    ext_set = set([ext if ext != 'sam' else 'sam.gz' for ext in ext_set])

    if 'asm_name' in config:
        asm_set = set(config['asm_name'].strip().split(','))
    else:
        asm_set = None

    if 'hap' in config:
        hap_set = set(config['hap'].strip().split(','))
    else:
        hap_set = None

    return pav3.pipeline.expand_pattern(
        'results/{asm_name}/align/export/pav_align_trim-{trim}_{hap}.{ext}',
        ASM_TABLE, config,
        asm_name=asm_set, hap=hap_set, trim=trim_set, ext=ext_set
    )

# # Export alignments
# localrules: align_export_all
#
# rule align_export_all:
#     input:
#         cram=_align_export_all


# # Reconstruct CRAM from alignment BED files after trimming redundantly mapped bases (post-cut).
# rule align_export:
#     input:
#         bed='results/{asm_name}/align/trim-{trim}/align_qry_{hap}.bed.gz',
#         fa='data/query/{asm_name}/query_{hap}.fa.gz',
#         align_head='results/{asm_name}/align/trim-none/align_qry_{hap}.headers.gz',
#         ref_fa='data/ref/ref.fa.gz'
#     output:
#         align='results/{asm_name}/align/export/pav_align_trim-{trim}_{hap}.{ext}'
#     run:
#
#         raise NotImplementedError('Update for PAV3')
#
#         SAM_TAG = fr'@PG\tID:PAV-{wildcards.trim}\tPN:PAV\tVN:{pav3.__version__}\tDS:PAV Alignment trimming {pav3.align.trim.TRIM_DESC[wildcards.trim]}'
#
#         if wildcards.ext == 'cram':
#             out_fmt = 'CRAM'
#             do_bgzip = False
#             do_index = True
#             do_tabix = False
#
#         elif wildcards.ext == 'bam':
#             out_fmt = 'BAM'
#             do_bgzip = False
#             do_index = True
#             do_tabix = False
#
#         elif wildcards.ext == 'sam.gz':
#             out_fmt = 'SAM'
#             do_bgzip = True
#             do_index = False
#             do_tabix = True
#
#         else:
#             raise RuntimeError(f'Unknown output format extension: {wildcards.ext}: (Allowed: "cram", "bam", "sam.gz")')
#
#         # Export
#
#         if not do_bgzip:
#             shell(
#                 """python {PIPELINE_DIR}/scripts/reconstruct_sam.py """
#                     """--bed {input.bed} --fasta {input.fa} --headers {input.align_head} --tag "{SAM_TAG}" | """
#                 """samtools view -T {input.ref_fa} -O {out_fmt} -o {output.align}"""
#             )
#         else:
#             shell(
#                 """python3 {PIPELINE_DIR}/scripts/reconstruct_sam.py """
#                     """--bed {input.bed} --fasta {input.fa} --headers {input.align_head} --tag "{SAM_TAG}" | """
#                 """samtools view -T {input.ref_fa} -O {out_fmt} | """
#                 """bgzip > {output.align}"""
#             )
#
#         # Index
#         if do_index:
#             shell(
#                 """samtools index {output.align}"""
#             )
#
#         if do_tabix:
#             shell(
#                 """tabix {output.align}"""
#             )
