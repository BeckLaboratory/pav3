"""Tests for duplications derived from insertions."""
from __future__ import annotations

import polars as pl
import pysam
import pytest

from pav3.call.integrate import add_ins_derived, set_ins_dup_subtype
from pav3.vcf import standard_info_fields


REF_SEQ = 'ACGT' * 250

_DUP_TYPE = pl.List(pl.Struct({
    'chrom': pl.String, 'pos': pl.Int64, 'end': pl.Int64, 'is_rev': pl.Boolean, 'is_tandem': pl.Boolean,
}))


def _region(pos: int, end: int, is_tandem: bool | None, is_rev: bool | None = None, chrom: str = 'chr1') -> dict:
    """Duplicated region."""
    return {'chrom': chrom, 'pos': pos, 'end': end, 'is_rev': is_rev, 'is_tandem': is_tandem}


@pytest.fixture
def ref_fa(tmp_path):
    """Write a small indexed reference FASTA."""
    path = tmp_path / 'ref.fa'
    path.write_text(f'>chr1\n{REF_SEQ}\n>chr2\n{REF_SEQ}\n')
    pysam.faidx(str(path))

    return path


def _insdel_frame(vartype: str, varsubtype: str | None, dup: list | None) -> pl.LazyFrame:
    """Build a one-row insertion table."""
    return pl.LazyFrame({
        'id': ['src-1'],
        'chrom': ['chr1'],
        'vartype': [vartype],
        'varsubtype': [varsubtype],
        'qry_id': ['q1'],
        'qry_rev': [False],
        'var_score': [1.0],
        'align_source': [[1, 2]],
        'filter': [[]],
        'dup': [dup],
    }, schema_overrides={
        'filter': pl.List(pl.String), 'dup': _DUP_TYPE,
        'align_source': pl.List(pl.Int32), 'varsubtype': pl.String,
    })


def _derive(df: pl.LazyFrame, ref_fa) -> pl.DataFrame:
    """Run the derivation and collect the duplication table."""
    collect_list = {'dup': []}
    add_ins_derived(df=df, collect_list=collect_list, ref_fa=ref_fa)

    if not collect_list['dup']:
        return pl.DataFrame()

    return pl.concat(collect_list['dup']).collect()


def test_tandem_insertion_derives_a_tandem_duplication(ref_fa):
    """A tandem region derives a tandem duplication."""
    out = _derive(_insdel_frame('INS', 'DUP:TANDEM', [_region(100, 140, True)]), ref_fa)

    assert out.height == 1

    row = out.row(0, named=True)

    assert row['vartype'] == 'DUP'
    assert row['varsubtype'] == 'DUP:TANDEM'
    assert (row['chrom'], row['pos'], row['end']) == ('chr1', 100, 140)
    assert row['varlen'] == 40
    assert row['derived'] == 'src-1'
    assert row['call_source'] == 'DERIVED'
    assert 'DERIVED' in row['filter']


@pytest.mark.parametrize('is_tandem', [False, None])
def test_dispersed_region_derives_a_dispersed_duplication(ref_fa, is_tandem):
    """A region that is not tandem derives a dispersed duplication, whatever the insertion's subtype."""
    out = _derive(_insdel_frame('INS', 'DUP:TANDEM', [_region(100, 140, is_tandem)]), ref_fa)

    assert out.row(0, named=True)['varsubtype'] == 'DUP'


@pytest.mark.parametrize(
    ('is_tandem', 'dup_chrom', 'is_rev', 'dup_subtype'),
    [
        (True, 'chr1', False, 'DUP:TANDEM'),
        (True, 'chr1', True, 'DUP:TANDEM:INV'),
        (False, 'chr1', True, 'DUP:INV'),
        (False, 'chr1', False, 'DUP'),
        (False, 'chr2', True, 'DUP'),
        (False, 'chr2', False, 'DUP'),
    ],
)
def test_derived_duplication_subtype(ref_fa, is_tandem, dup_chrom, is_rev, dup_subtype):
    """Tandem and inverted come from the region (inverted on the insertion's reference sequence only)."""
    df = _insdel_frame('INS', None, [_region(100, 140, is_tandem, is_rev, dup_chrom)])

    assert _derive(df, ref_fa).row(0, named=True)['varsubtype'] == dup_subtype

    # The insertion's subtype matches its one duplication
    assert set_ins_dup_subtype(df).collect()['varsubtype'].to_list() == [dup_subtype]


def test_regions_with_different_subtypes(ref_fa):
    """Each region gets its own subtype; the insertion takes the subtype of its longest region."""
    df = _insdel_frame('INS', None, [_region(100, 140, True), _region(300, 360, False, chrom='chr2')])

    out = _derive(df, ref_fa).sort('pos')
    assert out.select('chrom', 'pos', 'varsubtype').rows() == [('chr1', 100, 'DUP:TANDEM'), ('chr2', 300, 'DUP')]

    assert set_ins_dup_subtype(df).collect()['varsubtype'].to_list() == ['DUP']

    # Longest region tandem
    df = _insdel_frame('INS', None, [_region(100, 200, True), _region(300, 360, False, chrom='chr2')])
    assert set_ins_dup_subtype(df).collect()['varsubtype'].to_list() == ['DUP:TANDEM']


@pytest.mark.parametrize(('vartype', 'varsubtype', 'dup', 'expected'), [
    ('INS', None, None, None),
    ('INS', None, [], None),
    ('INS', 'DUP', None, 'DUP'),
    ('DEL', None, [{'chrom': 'chr1', 'pos': 100, 'end': 140, 'is_rev': None, 'is_tandem': True}], None),
])
def test_ins_subtype_without_regions(vartype, varsubtype, dup, expected):
    """Variants other than insertions with regions keep their subtype."""
    assert set_ins_dup_subtype(_insdel_frame(vartype, varsubtype, dup)).collect()['varsubtype'].to_list() == [expected]


def test_derived_duplication_carries_the_reference_sequence(ref_fa):
    """The sequence is the reference over the duplicated region."""
    out = _derive(
        _insdel_frame('INS', 'DUP:TANDEM', [_region(100, 140, True)]), ref_fa
    )

    assert out.row(0, named=True)['seq'] == REF_SEQ[100:140]


def test_query_coordinates_are_left_null(ref_fa):
    """The duplicated region has no query interval to report."""
    row = _derive(_insdel_frame('INS', 'DUP:TANDEM', [_region(100, 140, True)]),
                  ref_fa).row(0, named=True)

    assert row['qry_pos'] is None
    assert row['qry_end'] is None


def test_multiple_duplicated_regions_derive_one_each(ref_fa):
    """Each duplicated region becomes its own call."""
    out = _derive(_insdel_frame('INS', None, [
        _region(100, 140, False),
        _region(300, 360, False),
    ]), ref_fa)

    assert out.height == 2
    assert sorted(out['varlen'].to_list()) == [40, 60]


@pytest.mark.parametrize(
    ('vartype', 'dup'),
    [
        ('INS', None),
        ('INS', []),
        ('DEL', [_region(100, 140, True)]),
    ],
)
def test_nothing_derived_without_an_insertion_and_regions(ref_fa, vartype, dup):
    """Only insertions annotated with duplicated regions derive a duplication."""
    assert _derive(_insdel_frame(vartype, None, dup), ref_fa).height == 0


def test_derived_duplication_writes_no_info_seq():
    """The sequence stays in the variant tables but is kept out of the VCF."""
    df = pl.LazyFrame({
        'vartype': ['DUP', 'DUP'],
        'call_source': ['DERIVED', 'INTER'],
        'varsubtype': ['DUP:TANDEM', 'DUP:TANDEM'],
        'pos': [100, 100], 'end': [140, 140], 'varlen': [40, 40],
        'seq': ['acgt', 'acgt'],
    }, schema_overrides={'varlen': pl.Int64}).with_columns(pl.lit(True).alias('_is_sym_alt'))

    info = [';'.join(rec) for rec in standard_info_fields(df).collect()['_vcf_info'].to_list()]

    assert 'SEQ=' not in info[0]
    assert 'SEQ=ACGT' in info[1]
