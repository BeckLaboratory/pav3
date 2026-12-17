"""Tests for locating and reading the PAV configuration file."""
from __future__ import annotations

import logging

import pytest

from pav3.errors import PavConfigError, PavInputError
from pav3.params import PavParams
from pav3.pipeline import (
    get_align_import_path,
    get_pav_asm_table_path,
    get_pav_config_path,
    read_assembly_table,
    read_pav_config,
)

CONFIG_JSON = """{
  "reference": "/path/to/hg38.no_alt.fa.gz",
  "min_mapq": 10,
  "vcf_cpx_symbolic": true,
  "merge_params": {"insdel": {"ro_min": 0.5}}
}
"""

CONFIG_YAML = """reference: /path/to/hg38.no_alt.fa.gz
min_mapq: 10
vcf_cpx_symbolic: true
merge_params:
  insdel:
    ro_min: 0.5
"""


def test_config_path_yaml(tmp_path):
    """A YAML config is found."""
    (tmp_path / 'pav.yaml').write_text(CONFIG_YAML)

    assert get_pav_config_path(root_path=tmp_path) == tmp_path / 'pav.yaml'


def test_config_path_yml(tmp_path):
    """A YAML config with the ".yml" extension is found."""
    (tmp_path / 'pav.yml').write_text(CONFIG_YAML)

    assert get_pav_config_path(root_path=tmp_path) == tmp_path / 'pav.yml'


def test_config_path_json_fallback(tmp_path):
    """Without a YAML config, the JSON config is used."""
    (tmp_path / 'pav.json').write_text(CONFIG_JSON)

    assert get_pav_config_path(root_path=tmp_path) == tmp_path / 'pav.json'


def test_config_path_yaml_and_json(tmp_path, capsys):
    """With both YAML and JSON configs, the YAML config is used and a warning names the ignored JSON config."""
    (tmp_path / 'pav.yaml').write_text(CONFIG_YAML)
    (tmp_path / 'pav.json').write_text(CONFIG_JSON)

    assert get_pav_config_path(root_path=tmp_path) == tmp_path / 'pav.yaml'

    out = capsys.readouterr().out
    assert 'WARNING' in out
    assert str(tmp_path / 'pav.json') in out


def test_config_path_missing(tmp_path):
    """A missing config raises FileNotFoundError naming the expected config."""
    with pytest.raises(FileNotFoundError, match='pav.yaml'):
        get_pav_config_path(root_path=tmp_path)


def test_read_config_yaml_matches_json(tmp_path):
    """YAML and JSON configs with the same values produce the same config and parameters."""
    yaml_path = tmp_path / 'pav.yaml'
    json_path = tmp_path / 'pav.json'

    yaml_path.write_text(CONFIG_YAML)
    json_path.write_text(CONFIG_JSON)

    config_yaml = read_pav_config(yaml_path)
    config_json = read_pav_config(json_path)

    assert config_yaml == config_json

    params = PavParams('asm', config_yaml)
    assert params.min_mapq == 10
    assert params.vcf_cpx_symbolic is True
    assert params.merge_params == {'insdel': {'ro_min': 0.5}}


def test_read_config_json_txt(tmp_path):
    """A ".json.txt" config is parsed as JSON."""
    path = tmp_path / 'pav.json.txt'
    path.write_text(CONFIG_JSON)

    assert read_pav_config(path)['min_mapq'] == 10


@pytest.mark.parametrize(
    'filename, content',
    [
        ('pav.yaml', 'reference: [unclosed\n'),
        ('pav.json', '{"reference": }'),
        ('pav.yaml', '- reference\n'),
        ('pav.yaml', ''),
    ]
)
def test_read_config_invalid(tmp_path, filename, content):
    """Malformed configs and configs without a top-level mapping raise ValueError."""
    path = tmp_path / filename
    path.write_text(content)

    with pytest.raises(ValueError, match=filename):
        read_pav_config(path)


@pytest.mark.parametrize(
    'present, expected',
    [
        (['assemblies.csv', 'assemblies.xlsx', 'assemblies.tsv'], 'assemblies.csv'),
        (['assemblies.xlsx', 'assemblies.tsv'], 'assemblies.xlsx'),
        (['assemblies.tsv'], 'assemblies.tsv'),
    ]
)
def test_asm_table_path_order(tmp_path, present, expected):
    """Default assembly tables are searched in order: CSV, Excel, then TSV."""
    for filename in present:
        (tmp_path / filename).write_text('')

    assert get_pav_asm_table_path(root_path=tmp_path) == tmp_path / expected


def test_asm_table_path_config(tmp_path):
    """An assembly table set in the configuration is used over the defaults."""
    (tmp_path / 'assemblies.csv').write_text('')
    (tmp_path / 'samples.parquet').write_text('')

    assert get_pav_asm_table_path({'assembly_table': 'samples.parquet'}, tmp_path) == tmp_path / 'samples.parquet'


def test_asm_table_path_missing(tmp_path):
    """Without an assembly table, the error names each default path."""
    with pytest.raises(FileNotFoundError, match='assemblies.csv.*assemblies.xlsx.*assemblies.tsv'):
        get_pav_asm_table_path(root_path=tmp_path)


#
# Alignment importing: assembly table columns and the "align_import" option
#

SAM_TEXT = '@SQ\tSN:chr1\tLN:100\nq1\t0\tchr1\t1\t60\t10M\t*\t0\t0\t*\t*\n'


def _asm_table(tmp_path, text):
    """Write and read an assembly table (TSV)."""
    path = tmp_path / 'assemblies.tsv'
    path.write_text(text)

    return read_assembly_table(path)


def test_asm_table_align_columns(tmp_path):
    """ALIGN_{hap} and ALIGN{n} columns map to align_{hap}; blank entries are null."""
    df = _asm_table(tmp_path, 'NAME\tHAP1\tHAP_mat\tALIGN1\tAlign_mat\ns1\ta.fa\tb.fa\t  x.bam \t  \n')

    assert df.columns == ['name', 'hap_h1', 'hap_mat', 'align_h1', 'align_mat', 'config']
    assert df.row(0) == ('s1', 'a.fa', 'b.fa', 'x.bam', None, None)


@pytest.mark.parametrize('text, match', [
    ('NAME\tHAP_h1\tALIGN_h2\ns1\ta.fa\tx.bam\n', 'without a matching haplotype column.*ALIGN_h2'),
    ('NAME\tHAP_h1\tHAP_h2\tALIGN_h2\ns1\ta.fa\t\tx.bam\n', 'without an assembly for haplotype "h2".*s1'),
    ('NAME\tHAP1\tALIGN1\tALIGN_h1\ns1\ta.fa\tx.bam\ty.bam\n', 'Duplicate alignment column for haplotype "h1"'),
])
def test_asm_table_align_errors(tmp_path, text, match):
    """Alignment columns need a haplotype column, an assembly, and one column per haplotype."""
    with pytest.raises(ValueError, match=match):
        _asm_table(tmp_path, text)


@pytest.fixture
def align_run(tmp_path, monkeypatch):
    """Run directory with an assembly table: s1 has an alignment file for h1 but not h2."""
    monkeypatch.chdir(tmp_path)

    (tmp_path / 's1_h1.sam').write_text(SAM_TEXT)
    (tmp_path / 'not_align.fa').write_text('>chr1\nACGT\n')

    return _asm_table(
        tmp_path,
        'NAME\tHAP_h1\tHAP_h2\tALIGN_h1\tALIGN_h2\tCONFIG\n'
        's1\ta.fa\tb.fa\t{asm_name}_{hap}.sam\t\t\n'
        's2\ta.fa\tb.fa\tmissing.bam\tnot_align.fa\t\n'
        's3\ta.fa\tb.fa\ts1_h1.sam\ts1_h1.sam;s1_h1.sam\t\n'
        's4\ta.fa\tb.fa\ts1_h1.sam\t\talign_import=disabled\n'
    )


@pytest.mark.parametrize('value', ['auto', ' Auto ', None])
def test_align_import_auto(align_run, value):
    """"auto" (the default, case and whitespace ignored) imports where a file is given."""
    config = {'align_import': value} if value is not None else {}

    assert PavParams('s1', config).align_import == 'auto'
    assert get_align_import_path('s1', 'h1', align_run, config) == 's1_h1.sam'  # Placeholders formatted
    assert get_align_import_path('s1', 'h2', align_run, config) is None


def test_align_import_required(align_run):
    """"required" fails for a haplotype without an alignment file, naming the column."""
    config = {'align_import': 'REQUIRED'}

    assert get_align_import_path('s1', 'h1', align_run, config) == 's1_h1.sam'

    with pytest.raises(PavConfigError, match='s1 haplotype h2.*"align_h2"'):
        get_align_import_path('s1', 'h2', align_run, config)


def test_align_import_disabled(align_run, caplog):
    """"disabled" ignores alignment files and warns once per haplotype (also set per assembly)."""
    config = {'align_import': 'disabled'}

    with caplog.at_level(logging.WARNING, logger='pav3.pipeline'):
        assert get_align_import_path('s2', 'h1', align_run, config) is None  # Missing file is not checked
        assert get_align_import_path('s2', 'h1', align_run, config) is None
        assert get_align_import_path('s1', 'h2', align_run, config) is None  # No file, no warning

    warnings = [rec.message for rec in caplog.records if 'disabled' in rec.message]

    assert len(warnings) == 1 and 'missing.bam' in warnings[0]

    assert get_align_import_path('s4', 'h1', align_run, {}) is None  # Assembly config column


def test_align_import_invalid(align_run):
    """Values other than auto, required, and disabled are errors listing the allowed values."""
    with pytest.raises(ValueError, match='"sometimes".*"auto", "disabled", "required"'):
        get_align_import_path('s1', 'h1', align_run, {'align_import': 'sometimes'})


def test_align_import_bad_files(align_run):
    """Missing files, other formats, and more than one file are errors naming the file."""
    with pytest.raises(PavInputError, match='missing.*missing.bam'):
        get_align_import_path('s2', 'h1', align_run, {})

    with pytest.raises(PavInputError, match='not SAM, BAM, or CRAM.*not_align.fa'):
        get_align_import_path('s2', 'h2', align_run, {})

    with pytest.raises(PavConfigError, match='one alignment file per haplotype, found 2'):
        get_align_import_path('s3', 'h2', align_run, {})


def test_align_import_skip_checksum_param():
    assert PavParams('s1', {}).align_import_skip_checksum is False
    assert PavParams('s1', {}).align_import_check_seq is False
    assert PavParams('s1', {'align_import_skip_checksum': ' true '}).align_import_skip_checksum is True
