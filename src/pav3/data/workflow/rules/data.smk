"""
Data files including reference and data tables for the reference.
"""

import os
from pathlib import Path

import agglovar
import pysam

import pav3

global ASM_TABLE
global PAV_CONFIG
global POLARS_MAX_THREADS
global shell


#
# Rules
#

# Generate all pre-target runs
localrules: data_init

rule data_init:
    input:
        ref_fofn='data/ref/ref.fofn',
        ref_info='data/ref/ref_info.parquet',
        ref_mmi='data/ref/ref.mmi',
        ref_mmi_occ='data/ref/ref.mmi.occ.npz'


# Get FASTA files.
rule data_qry_fa:
    input:
        fa=lambda wildcards: pav3.pipeline.get_rule_input_list(
            wildcards.asm_name, wildcards.hap, ASM_TABLE
        )
    output:
        fofn='data/query/{asm_name}/query_{hap}.fofn'
    run:
        with pav3.workflow.perf.perf_log(rule, wildcards, PAV_CONFIG, ASM_TABLE):
            pav_params = pav3.params.PavParams(wildcards.asm_name, PAV_CONFIG, ASM_TABLE)

            input_tuples = pav3.pipeline.expand_input(
                pav3.pipeline.get_asm_input_list(wildcards.asm_name, wildcards.hap, ASM_TABLE)
            )[0]

            if len(input_tuples) == 0:
                raise ValueError(f'No input sources: {wildcards.asm_name} {wildcards.hap}')

            # Report input sources
            if pav_params.verbose:
                if input_tuples is not None:
                    for file_name, file_format in input_tuples:
                        print(f'Input: {wildcards.asm_name} {wildcards.hap}: {file_name} ({file_format})')

            # Link or generate a single FASTA
            out_filename = f'data/query/{wildcards.asm_name}/query_{wildcards.hap}.fa'  # ".gz" is appended as needed

            if len(input_tuples) == 1 and input_tuples[0][1] == 'fasta':
                fa_path_list = pav3.pipeline.link_fasta(Path(input_tuples[0][0]), out_filename)

            else:
                # Merge/write FASTA from multiple sources and/or GFA files
                out_filename += '.gz'
                pav3.pipeline.input_tuples_to_fasta(input_tuples, out_filename)

                pysam.faidx(out_filename)

                fa_path_list = [
                    Path(out_filename),
                    Path(out_filename + '.fai'),
                    Path(out_filename + '.gzi')
                ]

            # Write FOFN
            fa_path_list = [str(fa_path) for fa_path in fa_path_list]

            with open(output.fofn, 'w') as f:
                f.write('\n'.join(fa_path_list) + '\n')


# Reference info table
rule data_ref_info:
    input:
        fofn='data/ref/ref.fofn'
    output:
        pq='data/ref/ref_info.parquet'
    threads: POLARS_MAX_THREADS
    run:
        with pav3.workflow.perf.perf_log(rule, wildcards, PAV_CONFIG, ASM_TABLE):
            ref_fa = pav3.pipeline.expand_fofn(input.fofn)[0]

            agglovar.fa.fa_info(
                ref_fa
            ).write_parquet(
                output.pq
            )


# Reference minimap2 index (.mmi) for mapping query segments to the reference with mappy.
#
# If "ref_mmi" is set in the PAV configuration, the existing index is checked against the reference (sequence names
# and lengths, one part, sequences stored) and linked. Otherwise, the index is built from the reference FASTA with
# "ref_mmi_k" and "ref_mmi_w".
rule data_ref_mmi:
    input:
        fofn='data/ref/ref.fofn'
    output:
        mmi='data/ref/ref.mmi'
    threads: 3
    run:
        with pav3.workflow.perf.perf_log(rule, wildcards, PAV_CONFIG, ASM_TABLE):
            pav_params = pav3.params.PavParams(None, PAV_CONFIG, ASM_TABLE)

            ref_fa, ref_fai = pav3.pipeline.expand_fofn(input.fofn)[:2]
            df_ref_fai = agglovar.fa.read_fai(ref_fai)

            if pav_params.ref_mmi is not None:
                mmi_info = pav3.aligner.mmi.link_mmi(pav_params.ref_mmi, output.mmi, df_ref_fai)
                action = f'Linked {pav_params.ref_mmi}'

            else:
                mmi_info = pav3.aligner.mmi.check_mmi(
                    pav3.aligner.mmi.build_mmi(
                        ref_fa, output.mmi, k=pav_params.ref_mmi_k, w=pav_params.ref_mmi_w, n_threads=threads
                    ),
                    df_ref_fai
                )
                action = 'Built'

            print(f'Reference minimap2 index: {action}: {output.mmi} ({mmi_info})', flush=True)


# Minimizer occurrence table for the reference minimap2 index.
#
# Genome-wide occurrence of each minimizer in the index (minimizers occurring at least twice), used by
# pav3.aligner.AlignSeed to find repetitive query segments and unique anchors. Saved so jobs using the index do not
# re-read its hash tables.
rule data_ref_mmi_occ:
    input:
        mmi='data/ref/ref.mmi'
    output:
        npz='data/ref/ref.mmi.occ.npz'
    run:
        with pav3.workflow.perf.perf_log(rule, wildcards, PAV_CONFIG, ASM_TABLE):
            occ = pav3.aligner.seed.MinimizerOcc.from_mmi(input.mmi)
            occ.save(output.npz)

            print(f'Minimizer occurrence table: {output.npz} ({occ!r})', flush=True)


# Prepare reference FASTA.
#
# Creates an FOFN file with two entries, the first is always the path to the reference FASTA file, and the second is
# A path to its index file. If the reference FASTA was missing the index, it is linked to "data/ref/ref.fa" (or with
# ".gz" appended if gzipped) and indexed from there. Otherwise, the FOFN file contains paths to the reference FASTA
# files specified in the PAV config.
rule data_ref_fofn:
    output:
        fofn='data/ref/ref.fofn'
    run:
        with pav3.workflow.perf.perf_log(rule, wildcards, PAV_CONFIG, ASM_TABLE):
            # Check reference
            ref_fa = PAV_CONFIG.get('reference', None)

            if ref_fa is None:
                raise ValueError('Missing reference FASTA file in config (')

            ref_fa = str(ref_fa).strip()

            if not os.path.isfile(ref_fa):
                raise FileNotFoundError(f'Reference FASTA file is missing or not a regular file: {ref_fa}')

            if os.stat(ref_fa).st_size == 0:
                raise FileNotFoundError(f'Empty reference FASTA file: {ref_fa}')

            # Link FASTA files
            fa_path_list = pav3.pipeline.link_fasta(ref_fa, 'data/ref/ref.fa')

            # Write FOFN
            fofn_list = [str(fa_path) for fa_path in fa_path_list]

            with open(output.fofn, 'w') as f:
                f.write('\n'.join(fofn_list) + '\n')
