"""PAV-generated tracks"""

import pav3
from pathlib import Path

import agglovar

global ASM_TABLE
global PAV_CONFIG


#
# Track definitions
#

TRACKS_VAR_PATTERNS = (
    'tracks/call_hap/tracks_call_hap_{asm_name}_{hap}_sv_insdel.bb',
    'tracks/call_hap/tracks_call_hap_{asm_name}_{hap}_indel_insdel.bb',
    'tracks/call_hap/tracks_call_hap_{asm_name}_{hap}_snv_snv.bb',
    'tracks/call_hap/tracks_call_hap_{asm_name}_{hap}_sv_invdup.bb',
    'tracks/call_hap/tracks_call_hap_{asm_name}_{hap}_sv_cpx.bb',
    'tracks/call_hap/tracks_call_hap_{asm_name}_{hap}_sv_cpxstructpass.bb',
    'tracks/call_hap/tracks_call_hap_{asm_name}_{hap}_sv_cpxstructfail.bb',
)
"""Variant tracks for each haplotype."""

TRACKS_ALIGN_PATTERNS = (
    'tracks/align/trim_qryref/tracks_align_{asm_name}_trim-qryref.bb',
    'tracks/align/tracks_align_fill_{asm_name}.bb',
)
"""Alignment tracks for each assembly."""

TRACKS_ALIGN_INSREMAP_PATTERN = 'tracks/align/tracks_align_insremap_{asm_name}.bb'
"""Remapped insertion track for each assembly with remapped insertions ("ins_remap")."""


def tracks_expand(
        pattern: str,
        **kwargs
) -> list[str]:
    """Expand a pattern for all assemblies and haplotypes with duplicates removed.

    Args:
        pattern: Pattern with wildcards (see `pav3.pipeline.expand_pattern`).
        kwargs: Wildcard values.

    Returns:
        List of expanded patterns in order.
    """
    return list(dict.fromkeys(pav3.pipeline.expand_pattern(pattern, ASM_TABLE, PAV_CONFIG, **kwargs)))


def tracks_hap_list(
        asm_name: str
) -> list[str]:
    """Get haplotypes of an assembly in track order.

    Honors the "hap" config filter, matching the haplotypes of rule inputs expanded with `tracks_expand`.

    Args:
        asm_name: Assembly name.

    Returns:
        List of haplotypes.
    """
    return tracks_expand('{hap}', asm_name=asm_name)


def tracks_align_files() -> list[str]:
    """Get alignment tracks for all assemblies.

    Returns:
        List of alignment track files.
    """
    file_list = [
        file_name for pattern in TRACKS_ALIGN_PATTERNS for file_name in tracks_expand(pattern)
    ]

    for asm_name in tracks_expand('{asm_name}'):
        if pav3.params.PavParams(asm_name, PAV_CONFIG, ASM_TABLE).ins_remap:
            file_list.append(TRACKS_ALIGN_INSREMAP_PATTERN.format(asm_name=asm_name))

    return file_list


def tracks_var_files() -> list[str]:
    """Get variant tracks for all assemblies and haplotypes.

    Returns:
        List of variant track files.
    """
    return [
        file_name for pattern in TRACKS_VAR_PATTERNS for file_name in tracks_expand(pattern)
    ]


def tracks_write_bigbed(
        chunk_iter,
        as_lines: list[str],
        ref_fai: str | Path,
        out_bb: str,
        prefix: str,
) -> None:
    """Write a track to a BigBed file.

    Args:
        chunk_iter: Track chunks in output order (see `pav3.fig.tracks.write_track_bed`).
        as_lines: AutoSQL file lines.
        ref_fai: Reference FASTA index.
        out_bb: Output BigBed file.
        prefix: Prefix of the temporary directory.
    """
    with pav3.io.TempDirContainer(prefix=prefix) as temp_container:
        temp_bed = temp_container.next(suffix='.bed')
        temp_as = temp_container.next(suffix='.as')

        with open(temp_as, 'wt') as out_file:
            out_file.write('\n'.join(as_lines))

        pav3.fig.tracks.write_track_bed(chunk_iter, temp_bed)

        shell(
            """bedToBigBed -tab -as={temp_as} -type=bed9+ {temp_bed} {ref_fai} {out_bb}"""
        )


#
# All tracks
#

localrules: tracks

rule tracks:
    input:
        align=lambda wildcards: tracks_align_files(),
        var=lambda wildcards: tracks_var_files(),


#
# Variant tracks
#

localrules: tracks_var

rule tracks_var:
    input:
        var=lambda wildcards: tracks_var_files(),


rule tracks_var_invdup:
    input:
        pq_inv='results/{asm_name}/call_hap/call_inv_{hap}.parquet',
        pq_dup='results/{asm_name}/call_hap/call_dup_{hap}.parquet',
        ref_fofn='data/ref/ref.fofn',
    output:
        bb='tracks/call_hap/tracks_call_hap_{asm_name}_{hap}_sv_invdup.bb',
    run:
        ref_fai = pav3.pipeline.expand_fofn(input.ref_fofn)[1]

        chunk_iter, as_lines = pav3.fig.tracks.call_hap_invdup(
            {
                'asm_name': wildcards.asm_name,
                'hap': wildcards.hap,
                'callset_path_inv': Path(input.pq_inv),
                'callset_path_dup': Path(input.pq_dup),
                'varclass': 'sv',
                'vartype': 'invdup',
            },
        )

        tracks_write_bigbed(
            chunk_iter, as_lines, ref_fai, output.bb, f'pav_track_invdup_{wildcards.asm_name}_'
        )


rule tracks_var_cpx:
    input:
        pq_cpx='results/{asm_name}/call_hap/call_cpx_{hap}.parquet',
        pq_segment='results/{asm_name}/call_hap/inter/inter_segment_{hap}.parquet',
        ref_fofn='data/ref/ref.fofn',
    output:
        bb='tracks/call_hap/tracks_call_hap_{asm_name}_{hap}_sv_cpx.bb',
    run:
        ref_fai = pav3.pipeline.expand_fofn(input.ref_fofn)[1]
        df_fai = agglovar.fa.read_fai(ref_fai)

        chunk_iter, as_lines = pav3.fig.tracks.call_hap_cpx(
            {
                'asm_name': wildcards.asm_name,
                'hap': wildcards.hap,
                'callset_path_cpx': Path(input.pq_cpx),
                'callset_path_segment': Path(input.pq_segment),
                'varclass': 'sv',
                'vartype': 'cpx',
            },
            df_fai=df_fai,
        )

        tracks_write_bigbed(
            chunk_iter, as_lines, ref_fai, output.bb, f'pav_track_cpx_{wildcards.asm_name}_'
        )


rule tracks_var_cpxstruct:
    input:
        pq_cpx='results/{asm_name}/call_hap/call_cpx_{hap}.parquet',
        pq_ref_trace='results/{asm_name}/call_hap/inter/inter_reftrace_cpx_{hap}.parquet',
        ref_fofn='data/ref/ref.fofn',
    output:
        bb_pass='tracks/call_hap/tracks_call_hap_{asm_name}_{hap}_sv_cpxstructpass.bb',
        bb_fail='tracks/call_hap/tracks_call_hap_{asm_name}_{hap}_sv_cpxstructfail.bb',
    run:
        ref_fai = pav3.pipeline.expand_fofn(input.ref_fofn)[1]

        for is_pass, out_bb in ((True, output.bb_pass), (False, output.bb_fail)):
            chunk_iter, as_lines = pav3.fig.tracks.call_hap_cpx_struct(
                {
                    'asm_name': wildcards.asm_name,
                    'hap': wildcards.hap,
                    'callset_path_cpx': Path(input.pq_cpx),
                    'callset_path_ref_trace': Path(input.pq_ref_trace),
                    'varclass': 'sv',
                },
                is_pass=is_pass,
            )

            tracks_write_bigbed(
                chunk_iter, as_lines, ref_fai, out_bb, f'pav_track_cpxstruct_{wildcards.asm_name}_'
            )


rule tracks_var_insdel_snv:
    input:
        pq='results/{asm_name}/call_hap/call_{vartype}_{hap}.parquet',
        ref_fofn='data/ref/ref.fofn',
    output:
        bb='tracks/call_hap/tracks_call_hap_{asm_name}_{hap}_{varclass}_{vartype}.bb',
    wildcard_constraints:
        varclass='sv|indel|svindel|snv',
        vartype='insdel|snv',
    run:
        ref_fai = pav3.pipeline.expand_fofn(input.ref_fofn)[1]
        df_fai = agglovar.fa.read_fai(ref_fai)

        if (wildcards.varclass == 'snv') ^ (wildcards.vartype == 'snv'):
            raise ValueError(f'Variant class ({wildcards.varclass}) and variant type ({wildcards.vartype}) most both be "snv" for SNV variants')

        chunk_iter, as_lines = pav3.fig.tracks.call_hap_insdelsnv(
            {
                'asm_name': wildcards.asm_name,
                'hap': wildcards.hap,
                'callset_path': Path(input.pq),
                'varclass': wildcards.varclass,
                'vartype': wildcards.vartype,
            },
            df_fai=df_fai,
        )

        tracks_write_bigbed(
            chunk_iter, as_lines, ref_fai, output.bb, f'pav_track_insdel_snv_{wildcards.asm_name}_'
        )


#
# Alignment tracks
#

localrules: tracks_align

rule tracks_align:
    input:
        bb=lambda wildcards: tracks_align_files(),

rule tracks_align_trim:
    input:
        pq=lambda wildcards: tracks_expand(
            'results/{asm_name}/align/{hap}/align_trim-{trim}.parquet',
            asm_name=wildcards.asm_name,
            trim=('none', 'qry', 'qryref'),
        ),
        ref_fofn='data/ref/ref.fofn',
    output:
        bb_none='tracks/align/trim_none/tracks_align_{asm_name}_trim-none.bb',
        bb_qry='tracks/align/trim_qry/tracks_align_{asm_name}_trim-qry.bb',
        bb_qryref='tracks/align/trim_qryref/tracks_align_{asm_name}_trim-qryref.bb',
    run:
        ref_fai = pav3.pipeline.expand_fofn(input.ref_fofn)[1]

        for trim in ('none', 'qry', 'qryref'):
            df, as_lines = pav3.fig.tracks.align(
                [
                    {
                        'asm_name': wildcards.asm_name,
                        'hap': hap,
                        'align_path': Path(f'results/{wildcards.asm_name}/align/{hap}/align_trim-{trim}.parquet'),
                        'trim': trim,
                    }
                    for hap in tracks_hap_list(wildcards.asm_name)
                ]
            )

            tracks_write_bigbed(
                [df], as_lines, ref_fai, output[f'bb_{trim}'], f'pav_track_align_{wildcards.asm_name}_'
            )


rule tracks_align_fill:
    input:
        pq=lambda wildcards: tracks_expand(
            'results/{asm_name}/align/{hap}/align_{table}.parquet',
            asm_name=wildcards.asm_name,
            table=('merge_filled_loci', 'trim-none', 'trim-qry', 'trim-qryref'),
        ),
        ref_fofn='data/ref/ref.fofn',
    output:
        bb='tracks/align/tracks_align_fill_{asm_name}.bb',
    run:
        ref_fai = pav3.pipeline.expand_fofn(input.ref_fofn)[1]

        align_defs = []

        for hap in tracks_hap_list(wildcards.asm_name):
            align_dir = Path(f'results/{wildcards.asm_name}/align/{hap}')

            align_defs.append({
                'asm_name': wildcards.asm_name,
                'hap': hap,
                'filled_path': align_dir / 'align_merge_filled_loci.parquet',
                **{
                    f'align_path_{trim}': align_dir / f'align_trim-{trim}.parquet'
                    for trim in ('none', 'qry', 'qryref')
                },
            })

        df, as_lines = pav3.fig.tracks.align_filled(align_defs)

        tracks_write_bigbed(
            [df], as_lines, ref_fai, output.bb, f'pav_track_align_fill_{wildcards.asm_name}_'
        )


rule tracks_align_insremap:
    input:
        pq=lambda wildcards: [
            file_name
            for pattern in (
                'results/{asm_name}/align/{hap}/ins_remapped.parquet',
                'results/{asm_name}/call_hap/call_insdel_{hap}.parquet',
                'results/{asm_name}/call_hap/call_inv_{hap}.parquet',
                'results/{asm_name}/call_hap/call_cpx_{hap}.parquet',
                'results/{asm_name}/call_hap/inter/inter_remap_ins_{hap}.parquet',
            )
            for file_name in tracks_expand(pattern, asm_name=wildcards.asm_name)
        ],
        ref_fofn='data/ref/ref.fofn',
    output:
        bb='tracks/align/tracks_align_insremap_{asm_name}.bb',
    run:
        ref_fai = pav3.pipeline.expand_fofn(input.ref_fofn)[1]

        if not pav3.params.PavParams(wildcards.asm_name, PAV_CONFIG, ASM_TABLE).ins_remap:
            raise ValueError(f'Insertions are not remapped for assembly {wildcards.asm_name} ("ins_remap" is off)')

        align_defs = []

        for hap in tracks_hap_list(wildcards.asm_name):
            call_dir = Path(f'results/{wildcards.asm_name}/call_hap')

            align_defs.append({
                'asm_name': wildcards.asm_name,
                'hap': hap,
                'align_path': Path(f'results/{wildcards.asm_name}/align/{hap}/ins_remapped.parquet'),
                **{
                    f'callset_path_{vartype}': call_dir / f'call_{vartype}_{hap}.parquet'
                    for vartype in ('insdel', 'inv', 'cpx')
                },
                'remap_action_path': call_dir / 'inter' / f'inter_remap_ins_{hap}.parquet',
            })

        df, as_lines = pav3.fig.tracks.align_ins_remap(align_defs)

        tracks_write_bigbed(
            [df], as_lines, ref_fai, output.bb, f'pav_track_align_insremap_{wildcards.asm_name}_'
        )
