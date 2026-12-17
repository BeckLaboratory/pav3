"""
PAV configuration parameter definitions and utilities.

A consistent interface for creating and accessing configuration parameters is provided by the `ConfigParams` class.
"""

__all__ = [
    'DEFAULT_ALIGNER',
    'DEFAULT_ALIGNER_PARAMS',
    'NAMED_ALIGNER_PARAMS',
    'KNOWN_ALIGNERS',
    'PavParams',
    'format_config_md',
    'get_align_params',
    'get_perf_log_interval',
    'get_score_model',
]

from dataclasses import dataclass
import json
import polars as pl
import sys
import textwrap
from typing import Any, Optional, TextIO

import agglovar.align.score
from agglovar.align.score import ScoreModel

from . import const
from .util import as_bool

DEFAULT_ALIGNER: str = 'minimap2'
"""Default alignment program."""

DEFAULT_ALIGNER_PARAMS: dict[str, str] = {
    'minimap2': '-x asm20',
    'lra': '',
}
"""Default alignment parameters by aligner."""

NAMED_ALIGNER_PARAMS: dict[str, dict[str, str]] = {
    'pav2': {
        'minimap2': '-x asm20 -m 10000 -z 10000,50 -r 50000 --end-bonus=100 -O 5,56 -E 4,1 -B 5',
        'lra': ''
    }
}
"""A set of named alignment parameters to support string names for parameter sets."""

KNOWN_ALIGNERS: list[str] = sorted(DEFAULT_ALIGNER_PARAMS.keys())
"""List of known aligners."""


#
# Configuration parameters
#

class PavParams:
    """Manage pipeline configurations."""

    def __init__(
        self,
        asm_name: Optional[str] = None,
        pav_config: Optional[dict] = None,
        asm_table: Optional[pl.DataFrame] = None,
        verbose: Optional[bool] = None
    ) -> None:
        """Initialize PavParams.

        :param asm_name: Assembly name.
        :param pav_config: PAV configuration.
        :param asm_table: Assembly table.
        :param verbose: Verbose output.
        """
        self._asm_name = asm_name
        self._pav_config = dict(pav_config) if pav_config is not None else dict()
        self._asm_table = asm_table

        self._set_config_override_dict()

        if verbose is None:
            self.verbose = CONFIG_PARAM_DICT['verbose'].get_value(
                self._config_override.get('verbose', self._pav_config.get('verbose', None))
            )
        else:
            self.verbose = verbose

    def __getattr__(self, key):
        """Get a configuration parameter, set if needed.

        Caches value to self.
        """
        if key not in CONFIG_PARAM_DICT.keys():
            raise KeyError(f'Unknown configuration parameter "{key}"')

        if key == 'align_params':
            setattr(
                self,
                key,
                get_align_params(
                    self.aligner,
                    CONFIG_PARAM_DICT[key].get_value(
                        self._config_override.get(key, self._pav_config.get(key, None))
                    )
                )
            )

        elif key == 'perf_log':
            setattr(
                self,
                key,
                get_perf_log_interval(
                    self._config_override.get(key, self._pav_config.get(key, None))
                )
            )

        else:
            setattr(
                self,
                key,
                CONFIG_PARAM_DICT[key].get_value(
                    self._config_override.get(key, self._pav_config.get(key, None))
                )
            )

        val = getattr(self, key)

        if self.verbose:
            print(f'Config: {key} = {val} [{str(self)}]')

        return val

    def _set_config_override_dict(self) -> None:
        """Set a dictionary of overridden parameters using the CONFIG column of the assembly table."""
        # Init config override
        self._config_override = dict()

        # Get override config string
        if self._asm_table is None or self._asm_name is None or self._asm_name not in self._asm_table['name']:
            return

        config_string = (
            self._asm_table
            .filter(pl.col('name') == self._asm_name)
            .select('config')
            .item(0, 0)
        )

        config_string = config_string.strip() if config_string is not None else None

        if not config_string:
            return

        # Process each config directive
        tok_list = config_string.split(';')

        for tok in tok_list:

            # Check tok
            tok = tok.strip()

            if not tok:
                continue

            if '=' not in tok:
                raise RuntimeError(
                    f'Cannot get assembly configuration: Missing "=" in config token {tok}: {config_string}'
                )

            # Get attribute and value
            key, val = tok.split('=', 1)

            key = key.strip()
            val = val.strip()

            if not key:
                raise RuntimeError(
                    f'Cannot get assembly configuration: Missing key (key=value) in config token {tok}: '
                    f'{config_string}'
                )

            if not val:
                raise RuntimeError(
                    f'Cannot get assembly configuration: Missing value (key=value) in config token {tok}: '
                    f'{config_string}'
                )

            if key in CONFIG_PARAM_DICT.keys() and CONFIG_PARAM_DICT[key].global_only:
                raise RuntimeError(
                    f'Cannot get assembly configuration: Parameter "{key}" applies to all assemblies and cannot be '
                    f'set per assembly (set it in the PAV configuration file): {config_string}'
                )

            # Set value
            self._config_override[key] = val

    def get_aligner_index_input(self):
        """Get a list of index files needed by an aligner.

        :returns: Alignment index files.
        """
        # Check parameters
        aligner = self.aligner

        # Return list of input file (FASTA file is first)
        if aligner == 'minimap2':
            return []

        # if aligner == 'lra':
        #     return [
        #         'data/ref/ref.fa.gz.gli',
        #         'data/ref/ref.fa.gz.mms'
        #     ]

        raise RuntimeError(f'Unknown aligner: {aligner}')

    def __repr__(self):
        """Return a string representation of the object."""
        return (
            f'ConfigParams('
            f'asm_name={self._asm_name}, '
            f'config={'CONFIG' if self._pav_config is not None else 'None'}, a'
            f'sm_table={'ASM_TABLE' if self._asm_table is not None else 'None'})'
        )


@dataclass(frozen=True)
class _ConfigParamElement(object):
    """A configuration parameter object.

    Minimum and maximum values can be either a single value to check or a tuple of (value, inclusive/exclusive). If
    it is a single value, then the min/max is inclusive. If it is a tuple, then min/max is inclusive if the second
    element of the tuple is `True` and exclusive if it is `False`.

    :param name: Parameter name.
    :param val_type: Type of parameter as a string.
    :param default: Default value.
    :param min: Minimum value if not `None`.
    :param max: Maximum value if not `None`.
    :param allowed: Set of allowed values if not `None`.
    :param to_lower: String value is converted to lower case if `True`. Only valid if `val_type` is `str`.
    :param fail_none: If `True`, fail if a parameter value is `None`, otherwise, return the default value.
    :param description: Description of the parameter.
    :param is_null: `True` if the parameter is included for documentation purposes, but parameter processing is handled
        outside this class. Alignment parameters must be adjusted for the aligner, and so it is not processed here,
        however, the alignment ConfigParam objects are included to simplify parameter documentation.
    :param advanced: `True` if the parameter is an advanced option and should not be shown in brief documentation.
    :param global_only: `True` if the parameter applies to the whole run (e.g. shared reference files) and can only be
        set in the PAV configuration, not per assembly.
    """

    name: str
    val_type: str
    default: Optional[Any] = None
    min: Optional[Any] = None
    max: Optional[Any] = None
    allowed: set[Any] = None
    to_lower: bool = False
    fail_none: bool = False
    description: str = None
    is_null: bool = False
    advanced: bool = False
    global_only: bool = False

    def __post_init__(self) -> None:
        """Check attributes."""
        # Check name
        if self.name is None or not isinstance(self.name, str) or not self.name.strip():
            raise ValueError('name is missing or empty')

        object.__setattr__(self, 'name', self.name.strip().lower())

        # Check type
        if self.val_type is None or not isinstance(self.val_type, str) or not self.val_type.strip():
            raise ValueError('Type is missing or empty')

        object.__setattr__(self, 'val_type', self.val_type.strip().lower())

        if self.val_type not in {'int', 'float', 'bool', 'str', 'json'}:
            raise ValueError(f'Unrecognized parameter type: {self.val_type}')

        # Check allowed values
        if self.allowed is not None:
            if not isinstance(self.allowed, set):
                raise ValueError(f'Allowed values must be a set: {type(self.allowed)}')

            object.__setattr__(self, 'allowed', self.allowed.copy())

        # Check min/max
        if self.min is not None or self.max is not None:
            if self.val_type not in {'int', 'float'}:
                raise ValueError(f'min/max must be int/float: {type(self.val_type)}')

        # Check to_lower
        if self.to_lower not in {True, False}:
            raise ValueError(f'to_lower must be True or False (bool): {type(self.to_lower)}')

        # Check fail_none
        if self.fail_none not in {True, False}:
            raise ValueError(f'fail_none must be True or False (bool): {type(self.fail_none)}')

    def get_value(self, val):
        """Check and get value.

        :param val: Value to check.

        :returns: Value after checking and type conversion.

        :raises ValueError: If the value fails validation.
        """
        # Check default.
        if val is None:
            if self.fail_none:
                raise ValueError(f'Missing value for parameter {self.name}: Receieved None')

            val = self.default

        if val is None:
            return val

        # Surrounding whitespace is not part of a value (e.g. " true " or " Auto " in the assembly table)
        if isinstance(val, str):
            val = val.strip()

        # Check and cast type
        if self.val_type == 'int':
            try:
                val = int(val)
            except ValueError as e:
                raise ValueError(f'Failed casting {self.name} to int: {str(val)}') from e

        elif self.val_type == 'float':
            try:
                val = float(val)
            except ValueError as e:
                raise ValueError(f'Failed casting {self.name} to float: {str(val)}') from e

        elif self.val_type == 'bool':
            bool_val = as_bool(val, fail_to_none=True)
            val = bool_val

            if val is None:
                raise ValueError(f'Failed casting {self.name} to bool: {str(val)}')

        elif self.val_type == 'str':
            val = str(val)

        elif self.val_type == 'json':
            # A JSON object, either parsed (config file) or as a JSON string (e.g. the assembly table config column)
            if isinstance(val, str):
                try:
                    val = json.loads(val)
                except ValueError as e:
                    raise ValueError(f'Failed parsing {self.name} as JSON: {val}') from e

            if not isinstance(val, dict):
                raise ValueError(f'Parameter {self.name} must be a JSON object: Received {type(val)}')

        else:
            raise ValueError(f'Unrecognized parameter type (PROGRAM BUG) for {self.name}: {self.val_type}')

        # Convert to lower case
        if self.to_lower:
            if not self.val_type == 'str':
                raise ValueError(f'Cannot specify `to_lower=True` for non-string type {self.name}: {self.val_type}')

            val = val.lower()

        # Check allowed values
        if self.allowed is not None and val not in self.allowed:
            raise ValueError(
                f'Illegal value for {self.name}: "{val}" (allowed values: '
                f'{", ".join(f'"{v}"' for v in sorted(self.allowed, key=str))})'
            )

        # Enforce min/max
        if self.min is not None:
            if isinstance(self.min, tuple):
                min_val, min_inclusive = self.min
            else:
                min_val, min_inclusive = self.min, True

            if val < min_val or (val == min_val and not min_inclusive):
                raise ValueError(
                    f'Illegal range for {self.name}: '
                    f'Minimum allowed value is {min_val} ({"inclusive" if min_inclusive else "exclusive"})'
                )

        if self.max is not None:
            if isinstance(self.max, tuple):
                max_val, max_inclusive = self.max
            else:
                max_val, max_inclusive = self.max, True

            if val > max_val or (val == max_val and not max_inclusive):
                raise ValueError(
                    f'Illegal range for {self.name}: '
                    f'Maximum allowed value is {max_val} ({"inclusive" if max_inclusive else "exclusive"})'
                )

        # Done converting and checking
        return val


_CONFIG_PARAM_LIST: list[_ConfigParamElement] = [

    # Alignments
    _ConfigParamElement(
        'align_import', 'str', 'auto', allowed={'auto', 'required', 'disabled'}, to_lower=True,
        description='Alignment importing: use existing alignments (SAM, BAM, or CRAM) from "align_{hap}" columns of '
                    'the assembly table instead of aligning with "aligner". "auto": import an alignment file where '
                    'one is given and align the other haplotypes. "required": every haplotype must have an alignment '
                    'file (prevents mixing PAV and imported alignments in one run). "disabled": ignore alignment '
                    'files and align every haplotype (warns for each haplotype with an alignment file). Imported '
                    'alignments are checked against the reference and the assembly before they are used. Aligner '
                    'options ("aligner", "align_params") do not apply to imported alignments.'
    ),
    _ConfigParamElement(
        'align_import_skip_checksum', 'bool', False,
        description='Alignment importing: do not compare the reference sequence checksums in the header of SAM and '
                    'BAM alignment files (@SQ M5 tags) with the reference. Ignored for CRAM, which is always checked '
                    'because CRAM records are decoded with the reference. Sequence names and lengths are always '
                    'checked.',
        advanced=True
    ),
    _ConfigParamElement(
        'align_import_check_seq', 'bool', False,
        description='Alignment importing: compare the query sequence of alignment records (SEQ, when present) with '
                    'the assembly, and fail on the first record that does not match. Catches alignments of a '
                    'different version of the assembly with the same sequence names and lengths (e.g. another '
                    'polishing round). Only A, C, G, and T are compared (case-insensitive). Adds about 10 seconds '
                    'for a 3 Gbp haplotype.',
        advanced=True
    ),
    _ConfigParamElement(
        'aligner', 'str', allowed={'minimap2', 'lra'}, default='minimap2', is_null=True,
        description='Alignment program to use.'
    ),
    _ConfigParamElement(
        'align_params', 'str', is_null=True,
        description='Parameters for the aligner. Default depends on aligner (minimap2: "-x asm20"). Presets that '
                    'break alignments into colinear fragments at diverged sequence and moderately sized indels (e.g. '
                    'minimap2 "-x asm5") are re-joined by merging alignment records (see "align_merge"). Keyword '
                    '"pav2" reverts to legacy parameters used by PAV versions 1 & 2.'
    ),
    _ConfigParamElement(
        'ref_mmi', 'str',
        description='Existing minimap2 index (.mmi) of the reference for mapping query segments to the reference '
                    '(mappy). PAV links it to "data/ref/ref.mmi" instead of building an index. The index must be '
                    'built from the same reference sequences (names and lengths are checked), store sequences and '
                    'names (no "--idx-no-seq" or "--idx-no-name"), and be one part (minimap2 "-I" larger than the '
                    'reference). If not set, PAV builds the index (see "ref_mmi_k" and "ref_mmi_w"). Set in the PAV '
                    'configuration file only (not per assembly).',
        global_only=True
    ),
    _ConfigParamElement(
        'ref_mmi_k', 'int', const.DEFAULT_REF_MMI_K, min=1, max=28,
        description='k-mer size of the reference minimap2 index PAV builds when "ref_mmi" is not set (minimap2 "-k"). '
                    'Set in the PAV configuration file only.',
        advanced=True, global_only=True
    ),
    _ConfigParamElement(
        'ref_mmi_w', 'int', const.DEFAULT_REF_MMI_W, min=1, max=255,
        description='Minimizer window size of the reference minimap2 index PAV builds when "ref_mmi" is not set '
                    '(minimap2 "-w"). Smaller values find shorter segments but make a larger index (about 9.5 GB at '
                    'the default for a human reference, 6 GB at 19). Set in the PAV configuration file only.',
        advanced=True, global_only=True
    ),
    _ConfigParamElement(
        'lc_model', 'str', default='none',
        description='Low-confidence (LC) alignment prediction model. May be the name of a model packaged with '
                    'PAV (e.g. "default"), a path to a custom model, or "none" to disable LC filtering. LC '
                    'filtering is disabled by default because it removes correct calls in highly diverged regions. '
                    'See "files/lcmodel/LC_MODEL_TRAINING.md" in the PAV distribution for more information.',
        advanced=True
    ),
    _ConfigParamElement(
        'min_mapq', 'int', default=const.DEFAULT_MIN_MAPQ, min=0,
        description='Minimum MAPQ for an alignment record. Records below this threshold are tagged with the MAPQ '
                    'filter, so their variants are filtered and their regions are not callable. Set to 0 to disable.'
    ),
    _ConfigParamElement(
        'align_score_model', 'str', const.DEFAULT_ALIGN_SCORE_MODEL,
        description='Alignment score model as a string argument to agglovar.align.score.get_score_model(). '
                    'These parameters are also used for scoring large variants. Parameters missing from the '
                    'string take PAV\'s defaults (the values in the default model).',
        advanced=True
    ),
    _ConfigParamElement(
        'redundant_callset', 'bool', False,
        description='Per haplotype assembly, callset is nonredundant per assembled sequence instead of globally '
                    'across all assembly sequences. Allows for multiple representations of the same locus '
                    'assembled in different sequences. May be useful for somatic variation, but requires more '
                    'significant downstream work, but will increase false-positive calls and requires more '
                    'downstream processind and QC to obtain a good-quality callset.',
        advanced=True
    ),
    _ConfigParamElement(
        'align_trim_max_depth', 'int', const.DEFAULT_ALIGN_TRIM_MAX_DEPTH, min=1,
        description='When trimming alignment records, filter out records where a proportion of the alignment '
                    'record is in regions with this depth or greater (see "align_trim_max_depth_prop").',
        advanced=True
    ),
    _ConfigParamElement(
        'align_trim_max_depth_prop', 'float', 0.8, min=0.0, max=1.0,
        description='When trimming alignment records, filter out records where this proportion of the '
                    'alignment record is in regions with depth greater than "align_trim_max_depth").',
        advanced=True
    ),

    _ConfigParamElement(
        'align_merge', 'bool', const.DEFAULT_ALIGN_MERGE,
        description='Alignment finishing, first pass: merge colinear alignment records the aligner fragmented (e.g. '
                    'at diverged sequence or moderately sized indels). The query and reference between adjacent '
                    'records are aligned with the alignment score model ("align_score_model"), and the records are '
                    'merged into one record if the alignment is colinear (see "align_merge_zdrop"). In the second '
                    'pass (see "align_extend" and "align_remap"), extended records and records mapped from '
                    'unaligned query sequence between records are merged into colinear neighboring records the same '
                    'way. Variants in merged gaps are called within the merged alignment record instead of by the '
                    'large variant caller. Alignments before finishing are written to '
                    '"results/{asm_name}/align/{hap}/align_premerge.parquet" '
                    '("align_trim-none.parquet" is finished), and merged and extended records get new alignment '
                    'indexes numbered after the highest pre-merge index. Each candidate junction and record extension '
                    'is reported in "align_merge.parquet", and the regions of merged and extended records aligned by '
                    'finishing (to identify variants called in them) are in "align_merge_filled_loci.parquet".'
    ),
    _ConfigParamElement(
        'align_merge_max_gap', 'int', const.DEFAULT_ALIGN_MERGE_MAX_GAP, min=0,
        description='Maximum reference or query gap between two alignment records to merge them (see "align_merge"). '
                    'Reference overlaps up to this size are also merged.',
        advanced=True
    ),
    _ConfigParamElement(
        'align_merge_flank', 'int', const.DEFAULT_ALIGN_MERGE_FLANK, min=1,
        description='When merging or extending alignment records (alignment finishing), cut each record back by this '
                    'many aligned bases from the gap and re-align them with the gap so variants near the original '
                    'record ends are placed with the full context.',
        advanced=True
    ),
    _ConfigParamElement(
        'align_merge_zdrop', 'float', const.DEFAULT_ALIGN_MERGE_ZDROP, min=0.0,
        description='When merging alignment records, do not merge if the gap alignment score drops by more than this '
                    'value beyond what gap lengths explain (minimap2 Z-drop test scored with '
                    '"align_merge_zdrop_model"). When extending records ("align_extend"), truncate the extension where '
                    'the test fails. Prevents aligning through unrelated or inverted sequence. 0 disables the test.',
        advanced=True
    ),
    _ConfigParamElement(
        'align_merge_zdrop_model', 'str', const.DEFAULT_ALIGN_MERGE_ZDROP_MODEL,
        description='Score model for the Z-drop test when merging or extending alignment records (see '
                    '"align_merge_zdrop"), as a string argument to agglovar.align.score.get_score_model(). The default '
                    'is minimap2 "asm20" scoring. Parameters missing from the string take PAV\'s defaults (see '
                    '"align_score_model").',
        advanced=True
    ),
    _ConfigParamElement(
        'align_extend', 'bool', const.DEFAULT_ALIGN_EXTEND,
        description='Alignment finishing, second pass: extend alignment records into adjacent unaligned query sequence '
                    '(at least "remap_min_len" bases outside every untrimmed record between two records, after '
                    'merging and mapping), e.g. a mobile element or other high-copy repeat at the edge of a record the '
                    'aligner did not align. Each unfiltered record bordering the sequence, including records mapped by '
                    '"align_remap", is cut back by "align_merge_flank" bases '
                    'and aligned from the cut into the unaligned sequence and the adjacent reference with the '
                    'alignment score model. The extension ends where it scores best, is truncated where the Z-drop '
                    'test fails (see "align_merge_zdrop") or before an adjacent insertion and deletion both at least '
                    '50 bases, and is kept if it adds at least "remap_min_len" query bases to the record and the '
                    'low-confidence alignment model ("lc_model") does not flag the extended record. Query bases '
                    'aligned by both records bordering the sequence are resolved by query trimming. Extended records '
                    'have "alignment_source" 4. Extension runs after "align_remap" maps unaligned sequence, so '
                    'sequence with a confident placement elsewhere is not aligned to a paralog next to a record. '
                    'Sequence an extension leaves unaligned is mapped again, and records mapped from it are extended, '
                    'until no unaligned sequence changes. Extended and mapped records are merged into colinear '
                    'neighboring records ("align_merge").'
    ),
    _ConfigParamElement(
        'align_remap', 'bool', const.DEFAULT_ALIGN_REMAP,
        description='Alignment finishing, second pass: map unaligned query sequence between alignment records (at '
                    'least "remap_min_len" bases outside every untrimmed record, after merging) to the reference with '
                    'the reference minimap2 index ("ref_mmi"), and add the alignments to the untrimmed alignment table '
                    'before query trimming. Mapping runs before records are extended into the unaligned sequence that '
                    'remains (see "align_extend"). '
                    'Repetitive sequence is not mapped (see "remap_max_rep_prop"), and alignments below "min_mapq" are '
                    'not added. New records have "alignment_source" 2 in the alignment tables and are used like other '
                    'alignment records, including for large variant calls.'
    ),
    _ConfigParamElement(
        'ins_remap', 'bool', const.DEFAULT_INS_REMAP,
        description='Map the inserted sequence of intra-alignment insertions (at least "remap_min_len" bases) to the '
                    'reference with the reference minimap2 index ("ref_mmi"). Alignments are written to '
                    '"results/{asm_name}/align/{hap}/ins_remapped.parquet" ("alignment_source" 3) with columns '
                    'linking them to the insertion. Repetitive sequence is not mapped (see "remap_max_rep_prop").'
    ),
    _ConfigParamElement(
        'remap_min_len', 'int', const.DEFAULT_REMAP_MIN_LEN, min=1,
        description='Minimum length of unaligned query sequence ("align_remap") and insertions ("ins_remap") to map, '
                    'and of unaligned query sequence records are extended into and of extensions ("align_extend").',
        advanced=True
    ),
    _ConfigParamElement(
        'remap_max_len', 'int', const.DEFAULT_REMAP_MAX_LEN, min=1,
        description='Maximum length of unaligned query sequence ("align_remap") and insertions ("ins_remap") to map.',
        advanced=True
    ),
    _ConfigParamElement(
        'remap_max_rep_prop', 'float', const.DEFAULT_REMAP_MAX_REP_PROP, min=0.0, max=1.0,
        description='Do not map unaligned query sequence ("align_remap") or insertions ("ins_remap") if at least this '
                    'proportion of the sequence\'s minimizers occur in the reference at least as often as the '
                    'minimap2 repeat threshold (the most frequent 0.02% of minimizers). Repetitive sequence is slow '
                    'to map and its placements are arbitrary copies of the repeat.',
        advanced=True
    ),

    # Variant calling
    _ConfigParamElement(
        'min_anchor_score', 'str', const.DEFAULT_MIN_ANCHOR_SCORE,
        description='Minimum score of an aligned segment to allow it to be used as an anchor. This value may '
                    'be the absolute score value or a relative value adjusted for the score of a perfectly '
                    'aligned segment of some length (e.g. "1000bp" would be the score of 1000 aligned bases '
                    'with no gaps or mismatches, i.e. 2000 with default alignment parameters with match=2). '
                    'Any alignment record with a score of at least this value may be used as an anchor for '
                    'alignment-truncating variants.'
    ),
    _ConfigParamElement(
        'lg_gap_scale', 'float', const.DEFAULT_LG_GAP_SCALE,
        min=(0.0, False),
        description='Alignment anchoring candidate SVs are ignored if the penalty of the gap between two '
                    'candidate anchor alignments (reference gap) is greater than the alignment score of '
                    'either anchor. The gap score between anchors is multiplied by this value before it is '
                    'compared to the anchor scores. A value of less than 1.0 reduces the gap penalty (i.e. '
                    'allows smaller alignments to anchor larger variants), and a value greater than 1.0 '
                    'increases the gap penalty (i.e. variant require more substantial anchoring alignments. '
                    'See parameter "align_score_model" for how gap and anchor alignments are score.',
        advanced=True
    ),
    _ConfigParamElement(
        'lg_cpx_min_aligned_prop', 'float', default=const.DEFAULT_LG_CPX_MIN_ALIGNED_PROP,
        min=(0.0, True), max=(1.0, True),
        description='For complex variant calls, require this proportion of the total SV length to be aligned '
                    'to the reference sequence. Large variant calls over remapped insertions (complex variants '
                    'replacing an insertion, or duplicated regions added to it) are made only if the mapped copies '
                    'cover this proportion of the inserted bases.',
        advanced=True
    ),
    _ConfigParamElement(
        'lg_ref_match_prop', 'float', const.DEFAULT_LG_REF_MATCH_PROP,
        min=(0.0, True), max=(1.0, True),
        description='Do not call a large variant over a region where the alignment is broken into two records with no '
                    'aligned segments between them and the unaligned query sequence matches the reference sequence '
                    'between the alignments. The sequences match if the shorter is at least this proportion of the '
                    'longer and the query sequence realigns end to end to the reference sequence with at least this '
                    'identity (matched bases over alignment columns, PAV aligner with the alignment score model). '
                    'Sequences differing more in length are called without realignment, as are regions too large to '
                    'realign. A value of 1.0 requires an exact match, and 0.0 disables the check.',
        advanced=True
    ),
    _ConfigParamElement(
        'vcf_haplotypes', 'str', None,
        description='A comma-separated list of haplotype names to include in the VCF where genotypes are given in this '
                    'order. If not defined, then all haplotypes are written in the order they are defined.'
    ),
    _ConfigParamElement(
        'vcf_cpx_symbolic', 'bool', False,
        description='Write complex variants (CPX) as symbolic "<CPX>" ALT alleles. By default, complex variants are '
                    'written with sequence-resolved REF and ALT alleles, which replace the reference bases skipped '
                    'by the variant with the variant sequence (e.g. for "bcftools consensus").',
        advanced=True
    ),
    _ConfigParamElement(
        'merge_params', 'json', None,
        description='Haplotype merge parameters overriding the defaults (pav3.const.DEFAULT_MERGE_PARAMS). A JSON '
                    'object keyed by variant type ("insdel", "snv", "inv", "cpx", "dup"), where each value is a list '
                    'of agglovar pairwise overlap stages (or a single stage object). Variant types not listed keep '
                    'the defaults. The defaults merge only matching alleles within one sample; looser parameters '
                    'collapse distinct alleles from different haplotypes into one record.',
        advanced=True
    ),

    # Inversion site flagging from variant call clusters
    _ConfigParamElement(
        'inv_sig_cluster_flank', 'int', 100,
        description='Extend each SNV and indel by this many bases upstream and downstream before clustering.'
    ),
    _ConfigParamElement(
        'inv_sig_cluster_win_min', 'int', 500,
        description='Minimum size of SNV & indel cluster windows.'
    ),
    _ConfigParamElement(
        'inv_sig_cluster_snv_min', 'int', 20,
        description='Minimum depth of SNVs in a cluster window.'
    ),
    _ConfigParamElement(
        'inv_sig_cluster_indel_min', 'int', 10,
        description='Minimum depth of indels in a cluster window.'
    ),
    _ConfigParamElement(
        'inv_sig_cluster_varlen_min', 'int', 1,
        description='Discard indels less than this size.'
    ),
    _ConfigParamElement(
        'inv_sig_insdel_offset_prop', 'float', 2.0,
        description='Offset proportion (offset_prop_max) when intersecting INS and DEL variants of similar size.'
    ),
    _ConfigParamElement(
        'inv_sig_insdel_varlen_ro', 'float', 0.8,
        description='Variant length overlap proportion (size_ro_min) when intersecting INS and DEL variants of similar '
                    'size.'
    ),
    _ConfigParamElement(
        'inv_sig_merge_flank', 'int', 1000,
        description='Merge windows within this many bp.'
    ),

    # Inversions
    _ConfigParamElement(
        'inv_min', 'int', 0, min=0, description='Minimum inversion size.'
    ),
    _ConfigParamElement(
        'inv_max', 'int', 0, min=0, description='Maximum inversion size. Unlimited inversion size if value is 0.'
    ),

    _ConfigParamElement(
        'inv_region_limit', 'int', const.INV_REGION_LIMIT,
        description='maximum region size when searching for inversions. Value 0 ignores limits and allows regions to '
                    'be any size.',
        advanced=True
    ),
    _ConfigParamElement(
        'inv_min_expand', 'int', const.INV_MIN_EXPAND_COUNT,
        description='Number of times to expand the region and search again when a search does not find an '
                    'inversion. The first search covers the flagged region expanded by "inv_init_expand", then up to '
                    'this many larger regions are searched.',
        advanced=True
    ),
    _ConfigParamElement(
        'inv_init_expand', 'int', const.INV_INIT_EXPAND,
        description='Expand the flagged region by this (bp) before starting.',
        advanced=True
    ),
    _ConfigParamElement(
        'inv_min_kmers', 'int', const.INV_MIN_KMERS,
        description='Minimum number of k-mers with a distinct state (sum of FWD, FWDREV, and REV). Stop if the '
                    'number of k-mers is less after filtering uninformative and high-count k-mers.',
        advanced=True
    ),
    _ConfigParamElement(
        'inv_max_ref_kmer_count', 'int', const.INV_MAX_REF_KMER_COUNT,
        description='If canonical reference k-mers have a higher count than this, they are discarded.',
        advanced=True
    ),
    _ConfigParamElement(
        'inv_min_qry_ref_prop', 'float', const.INV_MIN_QRY_REF_PROP,
        description='Minimum query and reference region size proportion.',
        advanced=True
    ),
    _ConfigParamElement(
        'inv_k_size', 'int', const.INV_K_SIZE, description='K-mer size.',
        advanced=True
    ),
    _ConfigParamElement(
        'inv_kde_bandwidth', 'float', const.INV_KDE_BANDWIDTH,
        description='Convolution KDE bandwidth.',
        advanced=True
    ),
    _ConfigParamElement(
        'inv_kde_trunc_z', 'float', const.INV_KDE_TRUNC_Z,
        description='Convolution KDE truncated normal Z-score based on a standard normal (N(0,1)) distribution.',
        advanced=True
    ),
    _ConfigParamElement(
        'inv_kde_func', 'str', const.INV_KDE_FUNC, allowed={'auto', 'fft', 'conv'}, to_lower=True,
        description='Convolution method. "fft" uses a Fast-Fourier Transform, "conv" is a standard truncated '
                    'normal distribution. "auto" defaults to "fft" if scipy.signal is available and "conv" '
                    'otherwise.',
        advanced=True
    ),

    # Troubleshooting and verbosity
    _ConfigParamElement(
        'verbose', 'bool', default=False,
        description='Verbose output.'
    ),
    _ConfigParamElement(
        'debug', 'bool', default=False, advanced=True,
        description='Extra debugging checks. This option may slow down the pipeline significantly and should be used '
                    'for testing only. Do not enable in production.'
    ),
    _ConfigParamElement(
        'perf_log', 'bool', default=False, is_null=True,
        description='Log the CPU and memory usage of each rule from input assemblies to the VCF to '
                    '"log/perf/{asm_name}/{rule}_{wildcards}.parquet". "true" takes a snapshot every '
                    f'{const.DEFAULT_PERF_LOG_INTERVAL} seconds, a positive integer sets the number of seconds '
                    'between snapshots, and "false" or 0 disables logging.'
    ),
]
"""List of known configuration parameters, default values, documentation, and validation rules."""


class _ConfigParamMap:
    """Dictionary of known configuration parameters."""

    def __init__(self) -> None:
        """Initialize the dictionary."""
        self._map = dict()
        for param in _CONFIG_PARAM_LIST:
            self._map[param.name] = param

    def __getitem__(self, key: str) -> _ConfigParamElement:
        """Get a parameter by name."""
        return self._map[key]

    def keys(self):
        """Get parameter keys."""
        return self._map.keys()


CONFIG_PARAM_DICT: _ConfigParamMap = _ConfigParamMap()
"""Dictionary of known configuration parameters.

Each parameter has default values, documentation, and validation rules keyed by parameter name.
"""


def format_config_md(
        out_file: TextIO = sys.stdout,
        width: int = 80,
        advanced: bool = True
):
    """Write markdown-formatted help for configuration options.

    :param out_file: Output file.
    :param width: Line-wrap length.
    :param advanced: Include advanced options.
    """
    for param in _CONFIG_PARAM_LIST:

        if not advanced and param.advanced:
            continue

        first_line = f'* {param.name} [{param.val_type}'

        if param.default is not None:
            if param.val_type == 'str':
                first_line += f', "{param.default}"'
            else:
                first_line += f', {param.default}'

        if param.min is not None or param.max is not None:
            if param.min is not None:
                range = ('[' if isinstance(param.min, tuple) and param.min[1] else '(') + str(param.min) + ':'
            else:
                range = '(-inf : '

            if param.max is not None:
                range += str(param.max) + (']' if isinstance(param.max, tuple) and param.max[1] else ')')
            else:
                range += 'inf)'

            first_line += f', {range}'

        if param.allowed is not None:
            first_line += f', {param.allowed}'

        first_line += ']: '

        out_file.write(
            '\n'.join(textwrap.wrap(param.description, initial_indent=first_line, subsequent_indent='  ', width=width))
        )

        out_file.write('\n')


def get_align_params(aligner, align_params):
    """Get alignment parameters.

    :returns: A string of parameters for the aligner. Will pull from default values if not overridden.
    """
    if align_params is None:
        return DEFAULT_ALIGNER_PARAMS.get(aligner, None)

    named_key = align_params.strip().lower()

    if named_key in NAMED_ALIGNER_PARAMS.keys():
        if aligner not in NAMED_ALIGNER_PARAMS[align_params.lower()]:
            raise RuntimeError(
                f'Named alignment parameters are not defined for this aligner: {align_params}, aligner={aligner}'
            )

        return NAMED_ALIGNER_PARAMS[align_params.lower()][aligner]

    return align_params


def get_perf_log_interval(val: Any) -> int:
    """Get the number of seconds between resource snapshots from config parameter "perf_log".

    Integers are read before booleans, so "1" is a 1-second interval and not `True`.

    :param val: `True`, `False`, an integer 0 or greater, or a string of one of these. `None` disables logging.

    :returns: Seconds between snapshots, or 0 if performance logging is disabled.

    :raises ValueError: If the value is not a boolean or an integer 0 or greater.
    """
    if val is None:
        return 0

    if isinstance(val, str):
        val_str = val.strip()

        try:
            val = int(val_str)
        except ValueError:
            val = as_bool(val_str, fail_to_none=True)

            if val is None:
                raise ValueError(
                    f'Illegal value for perf_log: "{val_str}" (expected true, false, or an integer number of '
                    f'seconds 0 or greater)'
                )

    # bool is a subclass of int, so it is checked first
    if isinstance(val, bool):
        return const.DEFAULT_PERF_LOG_INTERVAL if val else 0

    if not isinstance(val, int):
        raise ValueError(
            f'Illegal value for perf_log: {val} ({type(val).__name__}, expected true, false, or an integer number of '
            f'seconds 0 or greater)'
        )

    if val < 0:
        raise ValueError(f'Illegal value for perf_log: {val} (seconds between snapshots must be 0 or greater)')

    return val


def get_score_model(
        score_model: Optional[str | ScoreModel] = None
) -> ScoreModel:
    """Get an alignment score model with PAV's defaults.

    Parameters a model string leaves out, or all parameters if no model is given, take PAV's defaults
    (:const:`pav3.const.DEFAULT_ALIGN_SCORE_PARAMS`) instead of agglovar's, so a change to agglovar's defaults does
    not change PAV's models.

    :param score_model: Score model object (returned as it is), a string argument to
        :func:`agglovar.align.score.get_score_model`, or None or an empty string for PAV's default model.

    :returns: A score model.
    """
    return agglovar.align.score.get_score_model(score_model, defaults=const.DEFAULT_ALIGN_SCORE_PARAMS)
