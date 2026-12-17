# Changelog

<!--
Style guide:
https://common-changelog.org/
-->

<!-- TEMPLATE
## [x.y.z] - YYYY-MM-DD

### Changed
- 

### Added
- 

### Removed
-

### Fixed
-

-->

## 3.1.0 - 2026-12-17

### Changed
- Updated to agglovar release 1.1.0.
- Alignment match ("M") operations are expanded to "=" and "X" by comparing bases as minimap2 `--eqx` does
  (`pav3.seq.NT4`, moved from `pav3.aligner._seed_kernel`): A, C, G, and T (U is T) match themselves in either case,
  and all other characters (N and IUPAC codes) are one class that matches itself. Before, different non-ACGT characters
  (e.g. R and N) were mismatches, and U did not match T.
- The alignment file `align_map` writes for `align_tables` is renamed from
  `temp/{asm_name}/align/trim-none/align_qry_{hap}.sam.gz` to `temp/{asm_name}/align/align_map_{hap}.sam.gz` (imported
  alignments are `temp/{asm_name}/align/align_import_{hap}.sam.gz`). `trim-none` now names the alignment table after
  alignment finishing, not the aligner output. Run directories with finished alignment tables are not affected.
- Secondary alignments (flag 0x100) are dropped when alignment tables are read, before alignment indexes are assigned
  (`sam_to_align_table`, new argument `drop_secondary`), so alignments with secondary records give the same tables as
  PAV's own alignments (minimap2 `--secondary=no`). `pav3 lift -a` keeps them, as before.
- Alignment files are read by content, not by file extension: SAM (uncompressed, gzip, or bgzip), BAM, or CRAM
  (`pav3.io.detect_align_format`). BAM and CRAM are read with pysam instead of `samtools view`, so `samtools` is no
  longer needed (e.g. `pav3 lift -a` with BAM or CRAM).
- An off-target feature over 50 bp makes a large variant complex (CPX) whether or not the inserted sequence aligns
  elsewhere in the reference. A complex variant pays a template switch for each aligned segment, which an insertion
  or deletion does not, so an INS or DEL with aligned inserted sequence stayed INS or DEL to a larger feature: 125 bp
  for a deletion at an insertion aligned elsewhere, a deletion with an aligned inserted piece, or unaligned sequence
  next to an aligned piece, and 199 bp for a second aligned piece. When a complex variant is compared with an
  insertion or deletion, the insertion or deletion now carries those template switches (`var_score_cmp_csv`), so each
  becomes CPX at 51 bp, as with unaligned sequence. Variant scores (`var_score`), the anchor test, and the choice
  among INS, DEL, and INV are unchanged. More remapped insertions are replaced by a complex variant.
- **Breaking:** The inversion, duplication, and complex variant track (`sv_invdupcpx`) is split into an inversion and
  duplication track (`sv_invdup`) and a complex variant track (`sv_cpx`), so a duplication derived from a complex
  variant and the complex variant's segment are not two records in one track. The inversion and duplication track
  shows every inversion and duplication, including those derived from complex variants (faded as filtered, with the
  complex variant in `derived`). Rules `tracks_var_invdup` and `tracks_var_cpx` replace `tracks_var_invdupcpx`.
- Complex variant tracks draw inserted sequence (`CPX_INS`) like an insertion call: a 1 bp thick line at the
  breakpoint and thin lines adding up to the inserted length. Aligned segments failing alignment filters in a complex
  variant whose anchors pass are drawn as inserted sequence, matching the variant structure (`trace_qry`), with the
  aligned location and alignment filters in `cpxInfo`. Segments are numbered from 1 to the number of segments between
  the anchors and report their own length (`varLen`).
- Unaligned query sequence between alignment records (at least 50 bp outside every untrimmed record, after merging)
  is mapped to the reference with the reference minimap2 index and added to the untrimmed alignment table before
  query trimming (new parameter `align_remap`, on by default). The new records are query- and reference-trimmed with
  the other records and are used like other alignment records, including for large variant calls. Repetitive sequence (at least half
  of its minimizers above the minimap2 repeat threshold), sequence without minimizers, and sequence longer than 1 Mbp
  are not mapped, and alignments below `min_mapq` are not added (arbitrary placements would become anchors and
  segments of large variants). `align_tables` now loads the minimap2 index (about 10 GB for a human reference).
  Segments are mapped with the rule's threads (4 in the default profile).
- Alignment tables have a new `alignment_source` column: 0 for aligner records, 1 for merged records, 2 for mapped
  unaligned sequence, 3 for remapped insertions, and 4 for extended records.
- Colinear alignment records fragmented by the aligner are merged into one record before trimming (new parameter
  `align_merge`, on by default). The gap between adjacent records is re-aligned with the alignment score model, and
  records are merged unless the gap alignment fails a minimap2-style Z-drop test (unrelated or inverted sequence),
  which leaves the gap to the large variant caller. Variants in merged gaps are called within the merged record. With
  minimap2 `-x asm5` alignments, false complex variants (CPX) drop to about the number seen with `-x asm20`
  alignments. `align_trim-none.parquet` holds the merged records, and the alignments before merging are
  written to `results/{asm_name}/align/{hap}/align_premerge.parquet`. Merged records are re-scored and get new
  alignment indexes numbered after the highest pre-merge index. Each candidate junction is reported in
  `align_merge.parquet`, and `align_merge_filled_loci.parquet` gives the reference and query regions of merged records
  aligned by merging with the pre-merge records flanking each one, so variants called in them can be identified. The
  upstream flanking record is the record before the fill on the query (`flank_up` in `align_merge.parquet`), which is
  an earlier record of the chain when a retried fill cuts back past a short record into the previous fill.
  Tuning parameters (advanced): `align_merge_max_gap`, `align_merge_flank`, `align_merge_zdrop`, and
  `align_merge_zdrop_model`. Gaps are aligned in parallel with the rule's threads (4 in the default profile); the
  result does not depend on the number of threads.
- With `align_remap`, records mapped from unaligned query sequence are merged into colinear neighboring records in a
  second merge pass. A gap the first pass did not fill (e.g. rejected by the Z-drop test over a long, divergent gap)
  whose sequence maps back between its two records is filled on either side of the mapped record, so the variants in
  it are called within one alignment record instead of the large variant caller calling an insertion, deletion, or
  complex variant at each end of the mapped record. `align_merge.parquet` and `align_merge_filled_loci.parquet` have a
  new `merge_pass` column (1 or 2). Second-pass junctions are between records after the first pass and mapping
  (merged or mapped records, which may not be in `align_premerge.parquet`). First-pass merged records merged again
  point to the record they are now part of (`align_index`), and so do first-pass junctions the second pass joined
  through a mapped record (keeping their first-pass status, e.g. `ZDROP`).
- Alignment finishing: the alignment merging passes (`align_merge`, and with `align_remap`, mapping unaligned
  sequence and merging mapped records) are now called alignment finishing (first and second pass) in documentation,
  parameter descriptions, and log messages. Parameters, output files, and columns keep their names.
- Alignment finishing extends records into adjacent unaligned query sequence that does not map (new parameter
  `align_extend`, on by default). Aligners may stop a record short of a high-copy repeat (e.g. a mobile element) at its
  edge, which then stays unaligned: mapping skips repetitive sequence or drops arbitrary placements. Unaligned sequence
  is mapped first (`align_remap`), so sequence with a confident placement elsewhere is not aligned to a paralog next to
  a record. Each unfiltered record bordering unaligned sequence of at least `remap_min_len` bases, including mapped
  records, is then cut back by `align_merge_flank` bases and aligned from the cut into the unaligned sequence and the
  adjacent reference by a banded extension alignment (new `AlignMode.EXTEND` in `pav3.aligner`, which ends at its
  highest score and stops early by an X-drop). Extensions stop before unknown bases (`N`) in the query or reference. The
  extension is truncated where the Z-drop test fails (`align_merge_zdrop`) or before an adjacent insertion and deletion
  both at least 50 bp (rejected as complex in merging), and kept if it adds at least `remap_min_len` query bases. Both
  records bordering the unaligned sequence are extended independently and may align the same query bases, which query
  trimming resolves. Extended records replace the records they extend (`alignment_source` 4, new alignment indexes,
  re-scored and tested by the low-confidence alignment model). If the low-confidence alignment model flags an extended
  record, the record is not extended. Each attempted extension is a row in `align_merge.parquet` (`merge_pass` 2, one of
  `index_l` or `index_r`, status `EXTENDED`, `SHORT`, `LCALIGN`, or `NO_CUT`), and extensions are in
  `align_merge_filled_loci.parquet` (the flanking record on the other side is null). Merge table rows of an extended
  record point to it (`align_index`). Sequence an extension leaves unaligned (e.g. the rest of sequence that was not
  mapped because of the repeat) is mapped again, and records mapped from it are extended, until no unaligned sequence
  changes (`pav3.align.merge.map_and_extend()`, which runs both; the log reports mapping by round). Unchanged sequence
  is not mapped again. The second merge pass merges extended records as well as mapped records into colinear neighboring
  records, including records extended through the same unaligned sequence.
- **Breaking:** Duplication subtypes (`varsubtype`) are the ID of the duplication's VCF ALT allele: `DUP`
  (dispersed), `DUP:TANDEM`, `DUP:INV` (dispersed and inverted, on the same reference sequence), or `DUP:TANDEM:INV`.
  Tandem is decided for each duplicated region where it is found: the `dup` struct has a new `is_tandem` field, True
  for overlapping anchors of a large insertion or complex variant and for tandem duplications of remapped insertions,
  and False for aligned segments. A duplication derived from an insertion takes the subtype of its region, so a large
  insertion with an adjacent and a distant region derives a `<DUP:TANDEM>` and a `<DUP>`. The insertion takes the
  subtype of its longest region, so an insertion with one region has the same subtype as the duplication derived from
  it, written to `INFO/SUBTYPE` (was `TD` for tandem duplications and none otherwise). Inverted duplications are
  written as `<DUP:INV>` or `<DUP:TANDEM:INV>` (was `<DUP:INVDUP>`), and duplications from overlapping anchors of a
  complex variant as `<DUP:TANDEM>` (was `<DUP>`).
- **Breaking:** Every variant has a `var_index`, unique across all variant types and sources in a haplotype's call
  tables (was set only on large variant calls). It is assigned when the variant is called, before IDs are versioned at
  integration, and it does not change at integration, so tables written before integration link to variants by
  `var_index`: remapped insertion records (`ins_remapped.parquet`), the remapped insertion action table, and the large
  variant segment and reference trace tables. The variant source is in the high bits (`pav3.const.VAR_INDEX_SOURCE`,
  decoded by `pav3.call.util.var_index_source_expr`), and each source numbers its variants in a deterministic order, so
  variants called from the same alignments get the same index. SNV call tables now have `var_index`. In merged
  callsets, `mg_src` entries carry the source variant's `var_index` (was its row number in the haplotype table), and
  the lead variant's `var_index` column is dropped (it was not unique in the merged callset). Merging fails if a
  haplotype call table has a null or repeated `var_index` (tables written before this change): re-run integration
  (`call_integrate_sources`).
- **Breaking:** VCF `INFO/SVCLAIM` is `D` (abundance) for `<DUP>`, `<DUP:INV>`, and `<DUP:TANDEM:INV>` (was `J`). An
  adjacency claim on a duplication asserts that the end of the duplicated region is joined to its start, which is
  not true of a dispersed or inverted copy. `<DEL>` and `<DUP:TANDEM>` keep `J`.
- Complex variant reference traces (`trace_ref`, `varsubtype`, and the reference trace table) merge adjacent intervals
  of the same type. A trace split where two alignment records meet without a change in copy number is one feature,
  e.g. a tandem duplication inserted into one alignment record was `DUP:DUP` and is now `DUP`. An interval between two
  neighbors of the same type is absorbed into them if it is shorter than 50 bp and no longer than 5% of the variant
  (the larger of the variant length and the reference bases the trace spans), e.g. `DUP:NML[1]:DUP` where the two
  copies stop one base short of each other. Longer intervals, intervals at the ends of the trace, and intervals between
  neighbors of different types are kept. Merged intervals take their copy counts from their longest part, so types
  covering more than one copy number (`HDUP`, and `INVDUP` with one or no forward copy) are one interval. In three
  test samples, 37 of 1,310 complex variants changed subtype (33 of 872 PASS).
- Complex variant reference traces drop short intervals at their ends. Intervals before the first and after the last
  interval at least 50 bp or at least 1% of the variant long (the same variant length as for merging) are removed. These
  are breakpoint features where a segment meets an anchor, not part of the variant structure, e.g.
  `DEL[19,620]:INV[2,279]:DEL[17]` is now `DEL:INV`. A trace of only short intervals (e.g. `DUP[2]` at the insertion
  site of inserted sequence copied from elsewhere) is empty, like an insertion with no reference context. Interior
  intervals are kept at any length. In three test samples, 25 PASS complex variants changed subtype: 12 became empty
  (e.g. `DUP[2]`, `DEL[1]`), and 13 lost a breakpoint feature of an inversion.
- Large variant calling anchors variants on alignment records inside colinear ranges. If two records of a query anchor a
  variant that passes the anchor test (variant score plus the lesser anchor score at least 0), the records between them
  that are colinear with both (same chromosome and strand, in reference order, each starting and ending after the one
  before it, so gaps and overlaps are allowed but one record may not contain another) are anchors for variants between
  records of the range, supported by the lesser score of the two outer anchors instead of their own. Records failing
  filters do not border a range and keep their own score, so a passing variant is not split into filtered calls at a
  record it does not include in its structure. A short record between two deletions can now anchor each deletion, where
  the event was one complex variant (`DEL:NML:DEL`), and events dropped because no record pair could anchor them are
  called. Records next to each other in a range are tested if the range supports them, and others only within the
  record's own reach. Most junctions carry unaligned sequence of more than 50 bp, so split calls are mostly complex
  deletions with inserted sequence (`CPX` `DEL`). In three test samples (six haplotypes), calls changed at 64 loci (55
  in centromeric satellites): 80 new PASS calls replace 17, and no PASS call was lost. 17 of 46 `DEL:NML:DEL` calls were
  split. Outside satellites, a 142.6 kbp deletion on chr17 (three haplotypes) and 131-312 kbp substitutions at
  chr7:128-129 Mbp are now called.

### Added
- Alignment importing: existing alignments (SAM, BAM, or CRAM) in `align_*` columns of the assembly table (e.g.
  `align_h1` for `hap_h1`) are used instead of aligning with minimap2 (new rule `align_import`, module
  `pav3.align.external`). The new option `align_import` imports alignments where a file is given (`auto`, default),
  requires a file for every haplotype (`required`), or ignores alignment files (`disabled`). A missing alignment file
  or one that is not SAM, BAM, or CRAM stops the workflow when it starts. Imported alignments are checked:
  - Header: lengths (`LN`) and checksums (`M5`) of reference sequences must match the reference. CRAM headers must
    have checksums, and they are always checked. `align_import_skip_checksum` skips checksums for SAM and BAM.
  - Records: reference and query sequence names must be in the reference and assembly, and query lengths must match
    the assembly. All sequences that fail are reported together.
  - SEQ, when present, must have the query length of the CIGAR string. With `align_import_check_seq` (off by default),
    SEQ is also compared with the assembly.

  Imported alignments are written like PAV's own (bgzipped SAM without SEQ and QUAL) and are used from
  `align_tables` on. `M` operations are expanded with the assembly when SEQ is removed (the assembly FASTA is opened
  once instead of for each record).
- Remapped insertions: the inserted sequence of intra-alignment insertions (at least 50 bp) is mapped to the
  reference in query orientation (new rule `call_ins_remap`, parameter `ins_remap`, on by default) and written to
  `results/{asm_name}/align/{hap}/ins_remapped.parquet` as alignment records (`alignment_source` 3, alignment indexes
  after the highest index in the alignment tables) with columns linking each record to its insertion (`var_index`,
  the insertion's index in the call tables, and `var_id`, `var_align_index`, `var_qry_pos`, `var_qry_end` describing
  it). Among equally scoring alignments of the inserted sequence (e.g.
  the copies of a tandem repeat array), the one in the same orientation with an end nearest the insertion site is
  used. Insertions are mapped with the rule's threads (4 in the default profile).
- Tandem duplications of remapped insertions: an insertion whose sequence maps in one record next to its insertion
  site, or in two records meeting at the site in the order of a rotated copy (end of the duplicated region
  first, then its start), is annotated as a tandem duplication (`varsubtype` `DUP:TANDEM`, or `DUP:TANDEM:INV` for an
  inverted copy, duplicated region in `dup`), and the duplication is added to the derived callset. The insertion call
  is not moved. The tolerance is 10% of the insertion length (at most 50 bp). A copy containing the site with both
  ends more than 50 bp from it is a TD only if the inserted sequence aligns about as well (within one 50 bp gap) to the
  reference copy of the same length starting or ending at the site, which is then the duplicated region (a tandem
  repeat expansion; in unique sequence, such a copy is two adjacent copies rather than one). Copies (one record) or
  junctions (two records) farther from the site than the tolerance, insertions with an adjacent deletion longer than the tolerance, duplicated
  regions whose length differs from the aligned inserted bases by more than the tolerance, and copies with unaligned
  inserted bases, an adjacent deletion, or a gap between the two records scoring worse than one 50 bp gap, are not
  TDs. Filtered records (e.g. low MAPQ) on another chromosome or far from the site are left out when the rest of the
  insertion is a TD (a short piece of a split TD can land anywhere).
- Large variant calls over remapped insertions (rule `call_inter`, when `ins_remap` is on). An insertion whose inserted
  sequence maps to the reference is called again by the large variant caller: its alignment record, split at the
  insertion site, anchors both sides, the records mapped from the inserted sequence (without filters) are the segments
  between the anchors, and a deletion adjacent to the insertion on the same record is the reference gap between them.
  Insertions that are not tandem duplications are called if they have an adjacent deletion or a copy farther from the
  site than max(insertion length, 1 kbp) or on another reference sequence (nearer copies are likely tandem repeat
  units). Insertions on an aligned segment of a large variant call or inside its reference region are not called
  again. A complex variant or inversion call replaces the insertion and its adjacent deletions (written with the large
  variant calls, with call source "INTRA" since the variant is inside one alignment record); otherwise the insertion keeps its call, and the copies that are not near the site are added to `dup`
  as dispersed duplications (derived `<DUP>` or `<DUP:INV>`). Calls are used only if the mapped copies cover at least
  `lg_cpx_min_aligned_prop` (0.8) of the inserted bases: inserted sequence with a small piece matching another locus is
  often a transposable element insertion matching another copy of the element. Results are in
  `results/{asm_name}/call_hap/inter/inter_remap_ins_{hap}.parquet`, keyed by the intra-alignment variant's
  `var_index` (`lg_var_index` is the replacing large variant call).
- Large variant calling calls an inversion from an inverted alignment record that lies inside the query gap between
  the anchors (e.g. mapped unaligned query sequence) when at most 50 bp of query sequence on each side is unaligned.
- Inner variants of remapped insertions: SNVs, insertions, and deletions are called on the remapped insertion records
  (new rule `call_inner_snv_insdel`) and added to the SNV and INS/DEL call tables. They describe how an inserted copy
  differs from its reference source, not the haplotype at the source, so they all have the `INNER` filter and the
  filters of the call they belong to (with its `discord` IDs), and `inner` is that call's ID (the insertion, or the
  call replacing it).
- Advanced parameters `remap_min_len`, `remap_max_len`, and `remap_max_rep_prop` for `align_remap` and `ins_remap`.
- Integration (`call_integrate_sources`) checks the call tables it writes and fails if a variant has no `var_index` or
  ID, if a `var_index` or ID is repeated, or if a `derived`, `inner`, or `discord` link is not the ID of a variant in
  the tables.
- Reference minimap2 index for mapping query segments to the reference with mappy (rule `data_ref_mmi`,
  `data/ref/ref.mmi`), and a table of the reference occurrence of each minimizer in the index (rule
  `data_ref_mmi_occ`, `data/ref/ref.mmi.occ.npz`). Both are built by the `data_init` target. New parameter `ref_mmi` links an existing index instead of
  building one, after checking that its sequence names and lengths match the reference and that it is one part and
  stores sequences. PAV builds the index with `-k19 -w10` (advanced parameters `ref_mmi_k` and `ref_mmi_w`). These
  parameters can only be set in `pav.yaml`, not per assembly. Adds the `mappy` dependency (builds from source on
  Linux; needs a C compiler and zlib headers).
- `pav3.aligner.seed`: seeding and mapping query segments against the reference minimap2 index (used by
  `align_remap` and `ins_remap`). `AlignSeed` maps segments with mappy (genome-wide or in a reference window) in
  parallel threads (mappy releases the Python global interpreter lock) and can annotate each hit with its unique
  anchors: reference minimizers in the hit that occur once in the reference and that the hit matches exactly.
  `MinimizerOcc` reads genome-wide minimizer occurrence counts from the index (minimap2 skips high-occurrence
  minimizers when mapping, so mapping alone cannot show that a segment is a high-copy repeat such as a mobile
  element). Query minimizers are computed exactly as minimap2 computes them (numba port of `mm_sketch()`).
  `AlignSeed.ref_seeds` lists the reference minimizers of a hit and marks its unique anchors.
- `pav3.aligner`: a pairwise aligner (`PAVAligner`) that scores alignments with PAV's affine score model, including
  models with any number of affine gap pieces. Global, query-global, and local modes return alignment table-compatible
  records. Adds the `numba` dependency.
- Track of gap-filled loci for each assembly (`tracks/align/tracks_align_fill_{asm_name}.bb`, rule
  `tracks_align_fill`): regions of merged alignment records aligned by PAV across a gap between aligner records
  (`align_merge_filled_loci.parquet`). Loci are colored by haplotype like alignment records, slightly dimmed if not
  complete in query-reference-trimmed alignments, and dimmed to the color of filtered records if not complete in
  query-trimmed alignments.
- Track of remapped insertion records for each assembly with `ins_remap`
  (`tracks/align/tracks_align_insremap_{asm_name}.bb`, rule `tracks_align_insremap`), with the ID of the call each
  record belongs to (`callId`, the insertion or the large variant call replacing it, which inner variants of the
  record list in `inner`).
- Complex variant structure tracks for each haplotype (`sv_cpxstructpass` and `sv_cpxstructfail`, rule
  `tracks_var_cpxstruct`): a heatmap of the reference trace (the elements of `varsubtype`) colored by structure and
  copy number (light red: DEL, gray: NML, blue: DUP, green: INV, purple: MIX; darker for more copies, up to four).
  Adjacent intervals with the same color are joined, and copy numbers of four or more are joined into a range (e.g.
  "MIX 4-6x"). Meant to be displayed in dense mode.
- Alignment tracks report how each record was produced (`alignSource`: `ALIGNER`, `MERGE`, `UNALIGNED`, or `INS`),
  and the record name includes it for records not from the aligner.
- Variant tracks report the source of the variant index (`varIdxSrc`, e.g. `inner_insdel` for variants called on
  remapped insertion records), the reference region a complex variant sequence replaces (`seqRefRegion`), and tandem
  duplicated loci (`,TD` after the strand in `dup`).

### Removed
- `pav3.io.DecodeIterator`, which decoded `samtools view` output for `SamStreamer`.
- **Breaking:** Modules `pav3.align.op` and `pav3.align.score` moved to agglovar. Import `agglovar.align.op` and
  `agglovar.align.score` instead; see the agglovar changelog for API differences. PAV keeps its own score model
  defaults (`pav3.const.DEFAULT_ALIGN_SCORE_PARAMS`), and `pav3.params.get_score_model()` uses them when no model is
  given and for parameters a model string leaves out (including `align_score_model` and `align_merge_zdrop_model`
  strings in the configuration), so a change to agglovar's defaults does not change PAV's models. Models are
  unchanged.
- Unused configuration parameters `inv_max_overlap`, `inv_repeat_match_prop`, and `inv_min_kmer_run`, and constants
  `INV_MIN_INV_KMER_RUN` and `INV_REPEAT_MATCH_PROP`. Nothing read them, and configurations that set them are still
  accepted.
- **Breaking:** Parameter `df_qry_fai` of `pav3.inv.cluster_table()` and `pav3.call.intra.variant_flag_inv()`.
  `pav3.inv.cluster_table_sig()` takes `df_ref_fai` instead. Signature windows are clipped to the reference, so query
  lengths are not needed, and rule `call_intra_inv_flag` no longer reads the query index.
- **Breaking:** Reference trace smoothing for complex variants (parameter `lg_smooth_segments`). Complex variant
  subtypes (`varsubtype`) are the full reference trace (`trace_ref` without lengths). Smoothing removed features
  shorter than 5% of the variant length from the subtype, so large calls lost large features (in three test samples,
  it changed the subtype of 20% of PASS complex variants outside centromeric satellites, hiding features up to 214 kbp,
  e.g. `DEL:INV:DEL` with two 50 kbp deletions reported as `INV`), and some calls had an empty subtype. Alignment
  merging now handles the noisy alignments smoothing was meant for.

### Fixed
- Alignment records with "M" operations and no SEQ (`sam_to_align_table`) read the wrong assembly bases when the
  record was reverse-complemented and hard-clipped only on its left end in SAM order (e.g. a supplementary record
  ending at the start of its contig), so most matched bases became mismatches. PAV's own alignments use "=" and "X"
  (minimap2 `--eqx`) and were not affected. Imported alignments are: they have no SEQ when alignment tables are read,
  and "M" operations come from other aligner settings and from CRAM, which decodes "=" and "X" as "M" (5 of 13,683
  records of HG00733 h1 with operations changed to "M").
- Warnings about the configuration and assembly table (`pav3.pipeline`, e.g. an assembly without haplotypes) were not
  shown in workflow runs, since the `pav3` package logs to a `NullHandler`. The Snakefile now shows them.
- Reading BAM and CRAM files (`pav3.io.SamStreamer`) did not check whether `samtools view` failed, so a truncated
  file or a decoding error gave a silently shortened alignment table (e.g. `pav3 lift -a`), and the `samtools`
  process was never closed. Decoding errors now stop with the file path. CRAM reference sequences are not downloaded
  from the EBI reference server: reading a CRAM file sets `REF_PATH` to a local path for the rest of the process unless
  the user set it.
- Non-ASCII text in alignment headers (e.g. a minimap2 `@PG` command line with a non-ASCII path) was written to the
  alignment file `align_tables` reads as latin-1 (`Bio.bgzf.BgzfWriter`), so characters outside latin-1 failed the
  job and others could not be read back as UTF-8. Alignment files and headers (`align_headers.gz`) are now written and
  read as UTF-8 (`pav3.io.BGZFWriterIO`, which now takes a compression level).
- Integration (`call_integrate_sources`) could fail on complex variants with a Polars `ShapeError` ("cannot evaluate
  two Series of different lengths" or "unable to add a column of length 0 to a DataFrame of height 1"), depending on
  the calls and the number of Polars threads. The duplication subtype expression (`pav3.call.expr.dup_subtype_expr`)
  applied `fill_null` to its arguments and used each twice, and CPX-derived duplications pass it a literal. Polars
  1.42.1 factors a function of literals used more than once in a projection into a temporary column of the wrong
  length when the frame has more than one chunk. The expression now uses its arguments without functions applied, and
  subtypes are unchanged (CPX-derived variants of HG00733 are identical).
- Intra-alignment inversions are called on untrimmed alignment records but were never filtered by alignment trimming
  (`TRIMQRY`, `TRIMREF`), so redundant records could each give a passing call for the same inversion. An inversion is
  now filtered if trimming removed the query base at the center of the inverted region, so when two records call the
  same inversion, one call passes.
- `LiftRange.op_char` in `pav3.align.lift` read a nonexistent attribute (`qp_code`) instead of `op_code`.
- Intra-alignment inversion signature windows (`pav3.inv.cluster_table_sig`) covered almost whole alignment records,
  so almost no intra-alignment inversions were called (none in three test samples). Each variant raised the depth for
  the rest of its record, windows below the minimum depth were kept, and windows were clipped to the query length
  instead of the reference length. A window is now a run of at least `inv_sig_cluster_win_min` bp where every
  position is covered by at least `inv_sig_cluster_snv_min` SNVs or `inv_sig_cluster_indel_min` indels, each
  extended by `inv_sig_cluster_flank` bp on each side. In three test samples (six haplotypes), flagged windows went
  from 5,955 covering 15.6 Gbp to 131 covering 0.23 Mbp; intra-alignment inversion calls are unchanged (none).
- Intra-alignment inversion signature regions that merged with no other region were dropped, including single
  matched insertion and deletion pairs. Regions are now merged only within one alignment record
  (`pav3.inv.merge_sig_regions`), since each region is searched on one record.
- The inner region of an inversion found by k-mers with inverted repeats ended at the end of the outer region, so it
  included one inverted repeat. This affects intra-alignment inversions and large inversions called by k-mers: in
  three test samples, at least 11 of 236 large inversion calls get a smaller inner region (e.g. 122 kbp to 34 kbp at
  chr17:19.0 Mbp on hs1), which changes their position, end, and length.
- `AlignLift.to_ref()` and `to_qry()` with `align_pass=False` skipped every alignment record instead of including
  filtered records. Nothing called them with `align_pass=False`.
- Complex variant tracks drew inserted sequence at the far end of the previous segment, usually an anchor, instead of
  at the breakpoint. Markers were a median of 27-37 kbp from the variant, and 1.7-3.4 Mbp for complex variants called
  over remapped insertions, whose anchors are the two halves of one alignment record.
- Duplications derived from overlapping complex variant anchors (`DUP:TANDEM`) were in no track.
- Empty BED fields, such as the filter of a passing record, reached BigBed tracks as `""`.
- Alignment tracks with a `hap` configuration filter read the tables of every haplotype of the assembly.
- Alignment tracks no longer list fields that alignment tables do not have (`alignScoreMm`, `alignScoreMmProp`, and
  `anchorProp`).
- The variant index field of variant tracks is unsigned (`varIndex`), matching the variant tables.
- Complex variant records with no reference context showed an empty subtype instead of `.` in tracks.
- Complex variant tracks failed in `bedToBigBed` when a subtype was longer than 255 characters. The subtype field of
  variant tracks (`varSubtype`) is now `lstring`.
- Complex variant reference traces lost every deleted interval on a chromosome whose first alignment record starts at
  position 0 (common with T2T references): the depth table built with a FASTA index (`align_depth_table`) dropped all
  depth-0 intervals of such a chromosome instead of only the leading one. A `DEL:NML:DEL` complex variant was written as
  `NML`, and a deletion with inserted sequence had an empty subtype. In three test samples, 16 PASS complex variants
  gained deleted intervals (10 had an empty subtype). Reference depth tables from rule `align_depth` gain these
  intervals; callable regions are unchanged.
- Complex variant query traces (`trace_qry`) of passing variants left out unaligned query sequence and aligned segments
  failing filters, so inserted sequence was visible only in the variant length and sequence. Unaligned sequence is now
  written as `INS[n]` for every variant, as it was for filtered variants. In a passing variant, an aligned segment
  failing filters is not part of the structure (as in the reference trace) and is written as inserted sequence, merged
  with adjacent inserted sequence (e.g. 100 bp unaligned, a 150 bp filtered segment, and 25 bp unaligned are
  `INS[275]`). Template switch distances (`TS[n]`) were all measured from the left anchor; they are now measured from
  the end of the previous aligned segment (the left anchor for the first; reference start and end positions for either
  strand), so a switch after a segment on another chromosome is no longer a difference of positions on two chromosomes.
  A switch to another chromosome is written `TSCHR[chrom:pos]` (was `TSCHR[chrom-pos]` except before the right anchor).
- Alignment records with more than one clipping or indel operation at the start of the CIGAR (e.g. `H` followed by
  `S`, `I`, or `D`) failed with "Right-most hard-clip operations must be last", or silently kept operations from the
  end of the alignment (#17). Deletions at either end of an alignment were counted as hard-clipped query bases, which
  shifted query coordinates and query lengths, and a leading deletion did not move the reference start. They are now
  removed, and the reference start moves past a leading deletion. Alignments from PAV's minimap2 step (`--eqx`) do not
  have these operations at their ends.
- Variant ID versions (`.1`, `.2`, ...) were assigned in table order among variants with the same base ID and the same
  number of filters, which is not stable between runs (two runs from the same alignments swapped versions on about
  12,000 INS/DEL calls per haplotype, and merging haplotypes swapped versions in the merged callsets and the VCF).
  Ties are now broken by `var_index` in the haplotype call tables and by the lead source variant (`mg_src`) in merged
  callsets, and merged callsets are sorted after versioning, so reruns write identical tables and VCFs.
- The default profile sets memory for `call_merge_haps` (8 GB), `call_vcf` (16 GB), and `call_inner_snv_insdel`
  (8 GB). They used the 2 GB default, which merging the SNVs of a human sample (2.1 GB) and writing its VCF (3.4 GB)
  exceed.
- Duplicated regions of large insertions (`dup`) from inverted aligned segments have `is_rev` True (was always
  unset), so duplications derived from them are `<DUP:INV>` on the same reference sequence.
- Large variant calling made no call over intervals of at least 1,000 query k-mers when more than 90% of the query
  k-mers matching the reference were forward. Query k-mers with no match were not counted, so a novel insertion with a
  few chance or breakpoint-homology matches was skipped (e.g. tandem repeat expansions of several kbp that `-x asm20`
  alignments call, lost in every haplotype at recurrent loci). The rule is removed. Intervals are skipped only when
  the query sequence realigns to the reference gap (`lg_ref_match_prop`). The k-mer density table of an interval is
  now built only to test an inversion by k-mer density (was every interval tried): `call_inter` uses 26-31% less CPU
  (HG00096) with identical calls.
- Inversions by k-mer density depended on an unordered table: the run-length table of k-mer states was grouped without
  keeping order, and the inversion test trims its first and last runs as flanks. Runs are now in query order (calls
  were unchanged with the Polars version tested, which happened to return them in order).
- Merging haplotypes with call tables written before every variant had a `var_index` failed with a Polars
  `ColumnNotFoundError` instead of the error asking to re-run integration.
- Integrating calls (`call_integrate_sources`) read the reference sequence of derived duplications and CPX-derived
  variants by loading whole reference sequences through a one-sequence cache, which reloaded a chromosome for most
  variants when they were spread over many chromosomes. Regions are now read from the indexed FASTA directly (one
  HG00096 haplotype with about 2,000 derived duplications: 5.6 minutes to 11 seconds).
- Alignment trimming chose cut-sites that maximized the alignment score removed, which kept variants (mismatches and gaps)
  in the trimmed overlap instead of removing them. Cut-sites now minimize the score lost, so trimming removes more and
  larger variants.
- Alignment trimming could over-trim when an exact cut-site existed, leaving query or reference bases between the trimmed
  records unaligned. Exact cut-sites are now always preferred.
- Deletions at the edge of a trimmed alignment record were not filtered (`TRIMREF`, `TRIMQRY`) when trimming cut the
  record at the deletion. A deletion lies between two query bases, and only the one after it in query coordinates
  (`qry_pos`) was tested, so when the record was cut between them the deletion stayed and deleted reference bases
  another record of the haplotype aligns, overlapping that record's calls. A deletion is now filtered unless the query
  bases on both sides of it are in the trimmed record. In three test samples, 33-84 PASS deletions per haplotype were
  affected.
- Large SV calling no longer calls a complex variant (CPX) where an aligner split one alignment into two records with
  identical or nearly identical unaligned sequence on the query and reference between them. Identical calls described
  no change and were dropped from the VCF with a warning, and nearly identical calls (a few SNVs) were written as false
  CPX variants. A candidate with no aligned segments between its anchors is skipped when the query and reference
  sequence between the anchors differ in length by at most the new parameter `lg_ref_match_prop` (default 0.90; 0
  disables, 1 requires an exact match) and the query sequence realigns end to end to the reference sequence with at
  least that identity (matched bases over alignment columns, PAV aligner with the alignment score model). Candidates
  differing more in length, or too large to realign, are called.
- The VCF warning for skipped no-op complex variants names the sample.

## 3.0.1 - 2026-11-03

Updating dependencies

### Changed
- Updated to agglovar release 1.0.0

## 3.0.0 - 2026-10-28

_First stable release of PAV 3, listing changes since the last prerelease (3.0.0.dev26)._

### Changed
- **Breaking:** Low-confidence alignment filtering (`LCALIGN`) is off by default (config parameter `lc_model`
  defaults to `none`). It removed correct calls in highly diverged regions such as HLA class II. Set `lc_model` to
  `default` for the previous behavior.
- **Breaking:** Alignment records with MAPQ below 20 are filtered by default (new config parameter `min_mapq`).
  Their variants are filtered with `MAPQ`, and their regions are not callable. Low-MAPQ fragments in satellites and
  repeats produced false calls that broke haplotype reconstruction from the VCF.
- **Breaking:** Haplotype merge defaults (`pav3.const.DEFAULT_MERGE_PARAMS`) for `insdel` and `cpx` merge only
  matching alleles: same position and end, size and sequence identity of at least 0.998 for insertions and
  deletions, and 0.98 for complex variants (with segment overlap 0.8). The previous population-style tolerances
  merged different alleles from the two haplotypes into one homozygous record and moved variants up to 200 bp to the
  other haplotype's position. Override with the new `merge_params` config parameter.
- **Breaking:** VCF records at the same position are combined into multi-allelic records when they have the same
  filter and no haplotype carries more than one of them, so different alleles on two haplotypes are written as one
  record (e.g. `1|2`) instead of two overlapping records (`1|0` and `0|1`).
- **Breaking:** Complex variants are written as sequence-resolved REF and ALT alleles by default. The record
  replaces the reference bases skipped by the variant with the variant sequence, so applying it to the reference
  (e.g. `bcftools consensus`) reconstructs the haplotype. Set `vcf_cpx_symbolic` to write `<CPX>` alleles.
- **Breaking:** VCF `INFO/SVLEN` is always positive. Deletions are no longer negated.
- **Breaking:** VCF `INFO/SVLEN` is written only for symbolic ALT alleles. VCF defines it for symbolic structural
  variant alleles and directs writers to use the missing value for all others, where REF and ALT give the length.
  Multi-allelic records combining an SNV with an indel carried `SVLEN=.,N`, which crashed Truvari, and htslib 1.22
  sized sequence-resolved records by SVLEN.
- **Breaking:** VCF `INFO/END` and `INFO/SEQ` are written only for symbolic ALT alleles, where REF and ALT do not
  carry the span or the sequence. `SEQ` is upper-cased to match REF and ALT, and is not written for derived
  variants, where it does not describe the alternate allele.
- **Breaking:** VCF INFO values no longer contain literal commas, which VCF reserves as the value delimiter. `DUP`
  separates regions with `/`, and `CPX_REF_TRACE` and `CPX_QRY_TRACE` drop thousands separators. The `trace_ref`
  and `trace_qry` variant table columns are unchanged.
- **Breaking:** Tandem and inverted duplications are written as `<DUP:TANDEM>` and `<DUP:INVDUP>` rather than
  `INFO/SUBTYPE`.
- **Breaking:** Replaced VCF `INFO/HOMREF` and `INFO/HOMQRY` with the reserved `INFO/HOMLEN`, summing upstream and
  downstream homology from reference breakpoints for `DEL` and `DUP` and query breakpoints for `INS` and `CPX`.
- **Breaking:** Workflow targets are renamed for the output they build: `pav_all` to `vcf` (still the default),
  `align_all` to `align`, `call_tables_all` to `call_tables`, `call_tables_hap_all` to `call_tables_hap`,
  `tracks_all` to `tracks`, and `tracks_align_all` to `tracks_align`. The rules previously named `call_tables`,
  `call_tables_callable`, and `tracks_align` are renamed `call_merge_haps`, `call_callable`, and
  `tracks_align_trim`, so Snakemake profiles setting resources for them need the new names.
- **Breaking:** The assembly table is the first of `assemblies.csv`, `assemblies.xlsx`, and `assemblies.tsv` found
  in the run directory (previously `assemblies.tsv`, then `assemblies.xlsx`). A run directory with more than one of
  these files may read a different table.
- Tighter compliance with VCF 4.5.
- Complex variant tables have new columns `seq_ref_pos` and `seq_ref_end`, the reference region the variant
  sequence replaces.
- VCF INFO headers declare an accurate `Number`. `END` is `Number=1` and `SVLEN` is `Number=A`, matching the
  reserved keys; all others are `Number=A`. All were previously `Number=.`.
- Contig names embedded in VCF INFO values (`QUERY`, `DUP`, and the complex variant traces) are percent-encoded
  where they contain `;`, `=`, `,`, `%`, a tab, or a line break, as VCF requires.
- VCF records are sorted in reference order, the order of the `##contig` header lines, rather than by chromosome
  name (`chr1`, `chr10`, `chr2`). Tools validating records against the sequence dictionary (e.g. Picard) reject
  other orders.
- VCF REF and ALT reduce IUPAC ambiguity codes to the base that is first alphabetically (e.g. `R` to `A`), as VCF
  requires.
- The VCF header writes `##fileDate` instead of `##filedate`, and `##reference` as the reference file name instead
  of a `file://` URI, which read the file name as a host name.
- Variant tracks report `.` for strand. The strand column was never set, and a variant carries no orientation of
  the reference feature it is drawn on.
- The multi-allelic record summary is printed only with `verbose`, and its statistics are not computed otherwise.
- `pav3 --help` directs users to `batch` and lists `call` as deprecated.
- The README cites the PAV 3 preprint (https://doi.org/10.1101/2024.12.19.629504), is reorganized into install,
  configuration, run, and output sections, and documents the workflow targets and the other `pav3` subcommands.

### Added
- YAML configuration file `pav.yaml` (or `pav.yml`), accepting the same parameters as `pav.json`. PAV reads
  `pav.json` only if no YAML configuration is found, and warns and uses the YAML configuration if both are present.
- Config parameters `min_mapq`, `merge_params`, and `vcf_cpx_symbolic`.
- VCF `INFO/SVCLAIM` is written as `J` for symbolic `DEL` and `DUP` alleles, which VCF requires. PAV calls these
  from non-reference adjacencies rather than from a measure of DNA abundance.
- Duplications derived from insertions placing a copy of a reference region. A tandem-duplication insertion
  derives a tandem duplication.
- Insertions over deleted reference bases and deletions with inserted bases now emit both variants instead of the
  larger one alone. The smaller component was previously discarded, leaving an allele that reported no inserted
  sequence.
- Documentation page describing the VCF output.
- Config parameter `perf_log` logs the CPU and memory usage of each rule from input assemblies to the VCF to
  `log/perf/{asm_name}/{rule}_{wildcards}.parquet` (e.g. `log/perf/HG00171/call_intra_snv_insdel_h1.parquet`).
  `true` takes a snapshot every 30 seconds, a positive integer sets the seconds between snapshots, and `false` or `0`
  (default) disables it. The table is rewritten after every snapshot, so a job killed for exceeding its memory keeps
  its samples. Adjunct rules (tracks, alignment depth) are not logged.
- Runtime dependencies PyYAML, for `pav.yaml`, and psutil, for `perf_log`.
- Workflow targets `callable`, the callable regions of each haplotype, and `tracks_var`, the variant tracks of each
  haplotype.

### Removed
- **Breaking:** Snakemake `benchmark` directives (`log/benchmark/`), replaced by `perf_log`.
- **Breaking:** VCF `INFO/SVTYPE`. VCF 4.5 deprecates it as redundant with ALT, which carries the type in the
  symbolic allele or in the REF and ALT lengths.
- The `##FILTER=<ID=PASS>` header. VCF defines PASS implicitly.
- Workflow target `align_export_all`. It always failed in PAV 3, which does not yet implement the alignment export
  rule it requires.

### Fixed
- Alignment trimming truncated the passing alignment instead of the filtered one where a passing and a filtered
  alignment overlapped (the filtered flag was inverted).
- Alignment trimming applied the left-aligning tie-break to alignments in opposite orientations instead of
  alignments in the same orientation.
- Alignment trimming removed a passing alignment contained in a higher-scoring filtered alignment. The filtered
  alignment is now removed.
- The haplotype merge dropped one of two variants with the same position, end, and length on one haplotype (e.g. a
  1 bp insertion and deletion at one site). Duplicates are now identified with the variant type and sequence.
- Symbolic VCF records (INV, DUP) had the first base of the variant as `REF` instead of the base at `POS`.
- VCF FORMAT keys and sample values were separated by `;` instead of `:`.
- An unknown `lc_model` name is an error instead of silently disabling LC filtering (path-like names) or raising an
  unrelated import error (plain names).
- Variant IDs were duplicated when a variant merged into both the passing and non-passing haplotype merges. IDs
  are now versioned across both merges rather than within each.
- Deletions derived from complex variants were written with an empty VCF `REF`.
- Insertions at a tandem duplication were written with `REF` matching `ALT`, encoding no variant.
- Writing a VCF now fails, naming the variants, if a record has an empty `REF`, an empty `ALT`, or a `REF`
  matching its `ALT`.
- Query homology was read from the reference homology field.
- VCF `INFO/DUP` was dropped for variants duplicating an even number of regions.
- `DUP` and `CPX` records carried no `INFO/END`, so they indexed as 1 bp and could be missed by region queries.
- Large deletions reported an empty query region, which wrote `INFO/QUERY` as an inverted range. Deletions now
  report a 1 bp query region at the breakpoint, matching intra-alignment deletions. Query homology is still
  measured over the query region between the anchors.
- Complex variants reported the query region between the untrimmed anchors, which excludes bases duplicated at
  the variant site, leaving `INFO/QUERY` shorter than `INFO/SVLEN`. They now report the region from the
  query-reference-trimmed alignments, as insertions do, when that region spans the duplicated bases.
- Insertions and complex variants took the duplicated bases at the variant site from the query region of the
  query-reference-trimmed alignments without checking that reference trimming resolved the overlap between the
  anchors. Where it did not, a tandem duplication was written with no sequence at all. The duplicated bases are
  again read from the reference in that case, and the variant reports a 1 bp query region rather than an empty
  one.
- Perfect homology was reported as zero when it ran to the end of the compared flank, understating `INFO/HOMLEN`
  for short variants in low-complexity sequence.
- The assertion comparing the query-trimmed and query-reference-trimmed reference regions of an alignment
  interval joined its conditions with `or`, so it passed whenever any one of them held.
- INV/DUP/CPX tracks failed to build with `Trailing characters parsing integer in field 7` once the duplication
  callset carried duplications derived from insertions. Duplications are the only records without their own
  thick-line coordinates, and the missing values were filled with the literal text `pos` and `end` instead of the
  variant position, which `bedToBigBed` rejected.
- Track columns typed as numbers in the AutoSQL table are now checked before the BED is written, naming the
  column rather than failing inside `bedToBigBed`. UCSC itemRgb columns, which are declared `uint` but hold
  `R,G,B` strings, are exempt.
- Duplication filters were assigned to the wrong records. The duplication table sorted its filter column on its
  own rather than the codes within each record, moving filters such as `LCALIGN` and `MAPQ` between duplications.
- Duplication IDs were not unique. Derived duplications of the same reference region (e.g. a region copied twice by
  one complex variant) shared one ID, because the duplication table was written without the ID versioning applied
  to the other tables. Repeated IDs now take a version suffix (`.1`, `.2`), and passing variants keep the
  unversioned ID.
- Variant IDs changed after other records were linked to them. IDs were versioned as each call source was
  integrated, when the `derived`, `discord`, and `inner` columns and the complex variant segment and reference trace
  tables link to them, then versioned again when the table was written, which reassigned versions among variants
  sharing an ID. IDs are now versioned once. Variants derived from other variants are versioned last, so they never
  take an ID another record links to. A passing variant takes a versioned ID when a variant integrated before it has
  the same ID (e.g. an alignment-truncating deletion filtered by `LCALIGN` keeps its ID over a passing deletion at
  the same site).
- Complex variants whose sequence matches the reference bases they replace were written with REF equal to ALT when
  the reference was soft-masked, because the check compared case. They are left out of the VCF with a warning.
- VCF `INFO/SUBTYPE`, `INFO/CPX_REF_TRACE`, and `INFO/CPX_QRY_TRACE` were written with an empty value for complex
  variants with an empty reference or query trace.
- VCF records were written with CSV quoting: an empty INFO column was written as `""`, and a value containing a
  quote was wrapped in quotes. An empty INFO column is now `.`.
- With `vcf_haplotypes`, variants carried only by haplotypes left out of the VCF were written with no haplotype
  carrying the ALT allele (e.g. `0|0`).
- `pav3 license` without a format argument failed instead of printing the brief license.

## 3.0.0.dev26 - 2026-08-28

### Changed
- Version bump to mitigate version conflicts with built containers with a stale version number.

## 3.0.0.dev25 - 2026-08-28

### Added
- `lift`, `subseq`, and `maketable` subcommands.

### Changed
- Repository moved to BeckLaboratory/pav3 and images deployed to GHCR.
- Updated Agglovar version and merge fields.
- Documentation fixes for Read the Docs and a callout about container permissions.

### Fixed
- `pav3.workflow.link_fasta()` returned an empty list for uncompressed FASTA files.

## 3.0.0.dev23 - 2026-06-18

### Added
- Docker and Apptainer build processes.

### Changed
- Routines locating PAV resources accept a path other than the working directory.
- Updated Polars and other dependency versions.

### Fixed
- Workaround for a Polars 1.41 streaming bug.

## 3.0.0.dev22 - 2026-05-06

### Added
- Functions converting alignment operations to sequence operations (`M` to `=`/`X`).

### Changed
- VCF writing supports multiple samples.
- Schema harmonized with Agglovar.

### Fixed
- Reading `M` alignment operations from SAM files.
- Intra-alignment variant performance.
- `from_definition` typo.

## 3.0.0.dev21 - 2026-03-30

### Fixed
- Off-by-one error lifting regions.
- Float32/Float64 mismatch with Polars 1.38 and newer.
- Snakemake `namedlist` import location varies by version.

## 3.0.0.dev20 - 2026-03-23

### Changed
- Genotype procedure supports multi-sample merges.
- Removed Snakemake from `rules/align.smk`.

### Fixed
- VCF irregularities.

## 3.0.0.dev19 - 2026-03-19

### Changed
- Tuned inter-alignment variant models for robustness.
- Score model accepts n template switches.
- `integrate_sources` moved from Snakemake into a library routine.

### Fixed
- Inter-alignment variant discovery and scoring model bugs.
- Interval reported the absolute value for `ref_len`, which is negative for a tandem duplication at a breakpoint.
- Float32/Float64 type mismatch between NumPy and Polars.

## 3.0.0.dev18 - 2026-02-18

### Fixed
- Complex variant structures, including duplications at a breakpoint.
- VCF failures with empty variant tables.
- Dependabot vulnerability alert.

## 3.0.0.dev17 - 2026-02-10

### Fixed
- Missing inversion schema for intra-alignment inversions with no variants.

## 3.0.0.dev16 - 2026-02-09

### Changed
- Schema cast sorts columns by schema order.

### Fixed
- Intra-alignment inversion discovery.
- Dependabot alerts (urllib3, filelock, virtualenv).

## 3.0.0.dev15 - 2026-02-08

### Added
- Variant and alignment tracks.
- Tools for interactive development and troubleshooting.
- Configuration file flexibility.

### Changed
- Reworked the workflow framework.
- Alignment lift framework rewritten for efficiency.

### Fixed
- Inversion detection, including false negatives around alignment breaks with no aligned inverted segment.
- Intra-alignment variant calling and coordinate lifts.
- Variant sort order at intermediate stages.
- Variant table schema mismatches.

## 3.0.0.dev14 - 2025-12-08

### Changed
- Semicolons are converted when writing VCFs.

## 3.0.0.dev13 - 2025-12-05

### Added
- VCF writer.

### Changed
- `call` subcommand renamed to `batch`.
- Configuration file renamed from `config.json` to `pav.json`, with a warning for the old name.

## 3.0.0.dev12 - 2025-11-27

### Fixed
- Inversion flag bugs.
- Errors from PAV and Agglovar versions getting out of sync.

## 3.0.0.dev11 - 2025-11-26

### Changed
- Updated Agglovar version.

## 3.0.0.dev10 - 2025-11-26

### Added
- Complex variants in the haplotype merge (`results/{asm_name}/call/call_cpx.parquet`).

### Changed
- Replaced the `polars-u64-idx` dependency with `polars` 1.35.2 or newer.

## 3.0.0.dev9 - 2025-11-20

### Added
- Haplotype merge combining the per-haplotype call tables of an assembly into
  `results/{asm_name}/call/call_{vartype}.parquet` for INS/DEL, INV, and SNV, merging passing and filtered variants
  separately. Merge parameters are in `pav3.const.DEFAULT_MERGE_PARAMS`.

### Changed
- Large insertion and tandem duplication tables replace the `ref_templ` column with `dup`, the duplicated reference
  loci. Complex variant tables add `seg`, the aligned segments between the anchors, and `dup`.
- Large variants are sorted by reference position before they are resolved, speeding sequence and homology lookups.
- Updated Agglovar version.

## 3.0.0.dev8 - 2025-11-06

### Changed
- Variant ID expressions moved to Agglovar.

### Fixed
- QC routines causing inversion loss.
- Build not finding PAV files.

## 3.0.0.dev6, 3.0.0.dev7 - 2025-10-21

### Fixed
- Removed a line raising `NotImplementedError`.

## 3.0.0.dev5 - 2025-10-21

### Changed
- Haplotype variant tables relocated.

### Fixed
- Variant table handling.

## 3.0.0.dev4 - 2025-10-08

### Added
- Command-line interface.
- `CONTRIBUTING.md`.

### Changed
- Package data relocated and packaging updated for upload.

## 3.0.0.dev3 - 2025-10-06

### Added
- PAV 3 complete through haplotype call tables (rule `call_tables_hap`).

## 3.0.0.dev2 - 2025-06-23

### Added
- Low-confidence alignment prediction model for filtering alignment records.
- QC for large SV calling and tracks.

### Changed
- Alignment trimming performance for deep overlapping alignment records.
- Reworked feature handling and alignment operation handling.
- CIGAR and non-large inversion calls integrated with PAV 3.
- I/O avoids pysam, which breaks on large operation lengths.
- Renamed `.snakemake` files to `.smk`.

### Removed
- `keep-going` from the default Snakemake profiles.

### Fixed
- Large variant calls and alignment filter aliases.

## 3.0.0.dev1 - 2024-12-22

### Changed
- Altered PAV project structure including library.
- Replaced Pandas with Polars.
- Increased performance with Polars and vectorization.
- Repository transitioned to the Beck laboratory.

### Added
- Variant intersects are handled by agglovar.

### Removed
- SVPop was replaced by agglovar and some functions were moved into PAV.
