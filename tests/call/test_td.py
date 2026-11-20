"""Tests for tandem duplication annotation of remapped insertions (pav3.call.td)."""
from __future__ import annotations

import numpy as np
import polars as pl
import pysam
import pytest

from pav3.call import td
from pav3.call.integrate import add_ins_derived
from pav3.seq import rev_compl

SITE = 10_000
"""Insertion site of the test insertions (reference position)."""

QRY_POS = 5_000
"""Query start of the test insertions."""


def _insdel(rows: list[dict]) -> pl.DataFrame:
    """Intra INS/DEL table."""
    return pl.DataFrame(
        [
            {
                'var_index': row.get('var_index', 1000 + i),  # Deletions and other rows without an index
                'chrom': row.get('chrom', 'chr1'), 'pos': row['pos'], 'end': row.get('end', row['pos'] + 1),
                'id': row['id'], 'vartype': row.get('vartype', 'INS'), 'varlen': row['varlen'],
                'filter': [], 'qry_id': 'q1', 'qry_pos': row['qry_pos'], 'qry_end': row['qry_end'],
                'qry_rev': row.get('qry_rev', False), 'align_source': [row.get('align_index', 1)],
                'seq': row.get('seq'),
            }
            for i, row in enumerate(rows)
        ],
        schema_overrides={
            'var_index': pl.UInt32, 'filter': pl.List(pl.String), 'align_source': pl.List(pl.Int32), 'seq': pl.String,
        },
    )


def _ins(
        var_id: str = 'ins', varlen: int = 200, qry_rev: bool = False, align_index: int = 1, pos: int = SITE,
        seq: str | None = None,
) -> dict:
    """Insertion at `pos` with query bases [QRY_POS, QRY_POS + varlen) (variant index `align_index`)."""
    return {
        'var_index': align_index, 'id': var_id, 'pos': pos, 'varlen': varlen, 'qry_pos': QRY_POS,
        'qry_end': QRY_POS + varlen, 'qry_rev': qry_rev, 'align_index': align_index, 'seq': seq,
    }


def _rec(
        pos: int, end: int, qry_pos: int, qry_end: int, is_rev: bool = False, chrom: str = 'chr1',
        ins: dict | None = None, is_filtered: bool = False,
) -> dict:
    """Remapped record of an insertion (query coordinates relative to the insertion start)."""
    ins = ins or _ins()

    return {
        'chrom': chrom, 'pos': pos, 'end': end, 'is_rev': is_rev, 'filter': ['MAPQ'] if is_filtered else [],
        'qry_pos': ins['qry_pos'] + qry_pos, 'qry_end': ins['qry_pos'] + qry_end,
        'var_index': ins['var_index'], 'var_id': ins['id'], 'var_align_index': ins['align_index'],
        'var_qry_pos': ins['qry_pos'], 'var_qry_end': ins['qry_end'],
    }


def _dup(pos: int, end: int, is_rev: bool) -> dict:
    """Duplicated region of a TD."""
    return {'chrom': 'chr1', 'pos': pos, 'end': end, 'is_rev': is_rev, 'is_tandem': True}


def _test(
        rec_list: list[dict], ins: dict | None = None, del_list: list[dict] | None = None, ref_fa: str | None = None,
) -> dict:
    """Run the test for one insertion and return its row."""
    ins = ins or _ins()

    df = td.annotate_td(
        _insdel([ins] + (del_list or [])),
        pl.DataFrame(rec_list, schema_overrides={'var_align_index': pl.Int32, 'filter': pl.List(pl.String)}),
        ref_fa_filename=ref_fa,
    )

    assert df.schema == pl.Schema(td.TD_SCHEMA)
    assert df.height == 1

    return df.row(0, named=True)


#
# One fragment
#

@pytest.mark.parametrize('pos, end', [
    (SITE - 200, SITE),  # Ends at the site (right-aligned TD)
    (SITE, SITE + 200),  # Starts at the site (left-aligned TD)
    (SITE - 180, SITE + 20),  # Crosses the site, ends 20 bp right of it (tolerance 10% of 200 bp)
    (SITE + 20, SITE + 220),  # 20 bp from the site
])
def test_one_fragment_td(pos, end):
    """One fragment starting or ending near the site is a TD of the fragment's reference region."""
    row = _test([_rec(pos, end, 0, 200)])

    assert row['td_status'] == td.TD_STATUS_TD
    assert row['dup'] == [{'chrom': 'chr1', 'pos': pos, 'end': end, 'is_rev': False, 'is_tandem': True}]
    assert row['n_frag'] == 1 and row['is_inv'] is False
    assert (row['gap_x'], row['gap_y'], row['gap_d']) == (0, 0, 0)


def test_one_fragment_far():
    """A fragment beyond the tolerance (10% of the insertion length) is not a TD."""
    row = _test([_rec(SITE + 21, SITE + 221, 0, 200)])

    assert row['td_status'] == td.TD_STATUS_SITE
    assert row['site_dist'] == 21
    assert row['dup'] is None


def test_one_fragment_contains_site():
    """A fragment containing the site must have an end within 50 bp of it."""
    # 40 bp: beyond the tolerance (20 bp), within 50 bp
    row = _test([_rec(SITE - 160, SITE + 40, 0, 200)])
    assert row['td_status'] == td.TD_STATUS_TD
    assert row['site_dist'] == 40

    # Both ends more than 50 bp away. In unique sequence, inserting R1 R2 between R1 and R2 gives R1 R1 R2 R2 (two
    # adjacent copies), not R R.
    row = _test([_rec(SITE - 120, SITE + 80, 0, 200)])
    assert row['td_status'] == td.TD_STATUS_SITE
    assert row['site_dist'] == 80

    # The 50 bp limit does not depend on the insertion length
    ins = _ins(varlen=1000)
    assert _test([_rec(SITE - 950, SITE + 50, 0, 1000, ins=ins)], ins=ins)['td_status'] == td.TD_STATUS_TD
    assert _test([_rec(SITE - 949, SITE + 51, 0, 1000, ins=ins)], ins=ins)['td_status'] == td.TD_STATUS_SITE


def test_one_fragment_tolerance_cap():
    """The tolerance is at most 50 bp."""
    ins = _ins(varlen=1000)

    assert _test([_rec(SITE + 50, SITE + 1050, 0, 1000, ins=ins)], ins=ins)['td_status'] == td.TD_STATUS_TD
    assert _test([_rec(SITE + 51, SITE + 1051, 0, 1000, ins=ins)], ins=ins)['td_status'] == td.TD_STATUS_SITE


def test_one_fragment_inverted():
    """A fragment in the opposite orientation from the anchoring record is an inverted TD."""
    row = _test([_rec(SITE - 200, SITE, 0, 200, is_rev=True)])

    assert row['td_status'] == td.TD_STATUS_TD
    assert row['is_inv'] is True
    assert row['dup'] == [{'chrom': 'chr1', 'pos': SITE - 200, 'end': SITE, 'is_rev': True, 'is_tandem': True}]

    # Reverse-complemented fragment on a reverse-complemented anchoring record: not inverted
    ins = _ins(qry_rev=True)
    row = _test([_rec(SITE - 200, SITE, 0, 200, is_rev=True, ins=ins)], ins=ins)

    assert row['td_status'] == td.TD_STATUS_TD
    assert row['is_inv'] is False


def test_other_chrom():
    """A fragment on another chromosome is not a TD."""
    assert _test([_rec(SITE - 200, SITE, 0, 200, chrom='chr2')])['td_status'] == td.TD_STATUS_CHROM


def test_three_fragments():
    """More than two fragments is not a TD."""
    row = _test([
        _rec(SITE, SITE + 60, 0, 60), _rec(SITE - 140, SITE - 70, 60, 130), _rec(SITE - 70, SITE, 130, 200),
    ])

    assert row['td_status'] == td.TD_STATUS_N_FRAG
    assert row['n_frag'] == 3


#
# Flank gaps
#

def test_flank_gap():
    """Unaligned inserted bases at the ends are scored against one 50 bp gap."""
    # 20 bp at one end: gap(20) = -44 >= gap(50) = -74
    row = _test([_rec(SITE - 180, SITE, 20, 200)])

    assert row['td_status'] == td.TD_STATUS_TD
    assert (row['gap_x'], row['gap_y']) == (20, 0)
    assert row['flank_score'] == -44.0

    # 20 bp at both ends: -88
    row = _test([_rec(SITE - 160, SITE, 20, 180)])

    assert row['td_status'] == td.TD_STATUS_FLANK_GAP
    assert (row['gap_x'], row['gap_y']) == (20, 20)


def _deletion(pos: int, end: int, align_index: int = 1) -> dict:
    """Deletion row for the intra INS/DEL table."""
    return {
        'id': f'del-{pos}', 'vartype': 'DEL', 'pos': pos, 'end': end, 'varlen': end - pos,
        'qry_pos': QRY_POS + 200, 'qry_end': QRY_POS + 201, 'align_index': align_index,
    }


def test_adjacent_deletion():
    """A deletion adjacent to the insertion (same record, touching the site) is limited to the tolerance."""
    rec = [_rec(SITE - 200, SITE, 0, 200)]

    # 20 bp deletion ending at the site: 10% of the 200 bp insertion
    row = _test(rec, del_list=[_deletion(SITE - 20, SITE)])
    assert row['td_status'] == td.TD_STATUS_TD
    assert row['gap_d'] == 20

    # 21 bp deletion starting at the site
    row = _test(rec, del_list=[_deletion(SITE, SITE + 21)])
    assert row['td_status'] == td.TD_STATUS_DEL
    assert row['gap_d'] == 21
    assert row['dup'] is None

    # Deletions on both sides are summed
    row = _test(rec, del_list=[_deletion(SITE - 12, SITE), _deletion(SITE, SITE + 12)])
    assert row['td_status'] == td.TD_STATUS_DEL
    assert row['gap_d'] == 24

    # Not adjacent: another record, or not touching the site
    assert _test(rec, del_list=[_deletion(SITE, SITE + 60, align_index=2)])['gap_d'] == 0
    assert _test(rec, del_list=[_deletion(SITE + 1, SITE + 61)])['gap_d'] == 0


def test_adjacent_deletion_cap():
    """The deletion limit is capped at 50 bp, and the deletion still counts against the flank gaps."""
    ins = _ins(varlen=1000)
    rec = [_rec(SITE - 1000, SITE, 0, 1000, ins=ins)]

    assert _test(rec, ins=ins, del_list=[_deletion(SITE, SITE + 50)])['td_status'] == td.TD_STATUS_TD
    assert _test(rec, ins=ins, del_list=[_deletion(SITE, SITE + 51)])['td_status'] == td.TD_STATUS_DEL

    # 40 bp deletion and 20 unaligned inserted bases: gap(40) + gap(20) = -64 - 44 < gap(50) = -74
    rec = [_rec(SITE - 980, SITE, 20, 1000, ins=ins)]
    row = _test(rec, ins=ins, del_list=[_deletion(SITE, SITE + 40)])
    assert row['td_status'] == td.TD_STATUS_FLANK_GAP
    assert row['flank_score'] == -108.0


#
# Two fragments
#

def test_two_fragments_split_td():
    """A rotated copy maps in two pieces: the insertion head right of the site and the tail left of it."""
    # Insertion of 200 bp: head (70 bp) maps to [SITE, SITE + 70), tail (130 bp) to [SITE - 130, SITE)
    row = _test([_rec(SITE, SITE + 70, 0, 70), _rec(SITE - 130, SITE, 70, 200)])

    assert row['td_status'] == td.TD_STATUS_TD
    assert row['dup'] == [{'chrom': 'chr1', 'pos': SITE - 130, 'end': SITE + 70, 'is_rev': False, 'is_tandem': True}]
    assert (row['n_frag'], row['site_dist'], row['gap_zq'], row['gap_zr']) == (2, 0, 0, 0)
    assert row['frag_score'] == 0.0


def test_two_fragments_reverse_anchor():
    """On a reverse-complemented anchoring record, the insertion head is last in query coordinates."""
    ins = _ins(qry_rev=True)

    # Query order: tail (reverse complement of [SITE - 130, SITE)), then head ([SITE, SITE + 70))
    rec = [_rec(SITE - 130, SITE, 0, 130, is_rev=True, ins=ins), _rec(SITE, SITE + 70, 130, 200, is_rev=True, ins=ins)]
    row = _test(rec, ins=ins)

    assert row['td_status'] == td.TD_STATUS_TD
    assert row['is_inv'] is False
    assert row['dup'] == [{'chrom': 'chr1', 'pos': SITE - 130, 'end': SITE + 70, 'is_rev': False, 'is_tandem': True}]

    # The same records on a forward anchoring record are inverted and in the wrong order
    assert _test([{**r, 'var_align_index': 1} for r in rec])['td_status'] == td.TD_STATUS_ORDER


def test_two_fragments_order():
    """Two fragments in query order on the reference (A then B) are not a TD."""
    row = _test([_rec(SITE - 130, SITE, 0, 130), _rec(SITE, SITE + 70, 130, 200)])

    assert row['td_status'] == td.TD_STATUS_ORDER


def test_two_fragments_orientation():
    """Two fragments must have the same orientation."""
    row = _test([_rec(SITE, SITE + 70, 0, 70), _rec(SITE - 130, SITE, 70, 200, is_rev=True)])

    assert row['td_status'] == td.TD_STATUS_ORIENT
    assert row['is_inv'] is None


def test_two_fragments_junction():
    """The junction between the fragments must be near the site."""
    # Junction 25 bp right of the site (tolerance 20 bp)
    row = _test([_rec(SITE + 25, SITE + 95, 0, 70), _rec(SITE - 105, SITE + 25, 70, 200)])

    assert row['td_status'] == td.TD_STATUS_SITE
    assert row['site_dist'] == 25


def test_two_fragments_gap():
    """Query and reference gaps between fragments are scored against one 50 bp gap."""
    # Fragments overlap by 10 bp on the reference and are 10 bp apart on the query: gap(10) * 2 = -48
    row = _test([_rec(SITE - 5, SITE + 65, 0, 70), _rec(SITE - 125, SITE + 5, 80, 200)])

    assert row['td_status'] == td.TD_STATUS_TD
    assert (row['gap_zq'], row['gap_zr']) == (10, 10)
    assert row['frag_score'] == -48.0
    assert row['dup'] == [{'chrom': 'chr1', 'pos': SITE - 125, 'end': SITE + 65, 'is_rev': False, 'is_tandem': True}]

    # Overlap of 20 bp and query gap of 20 bp: -88
    row = _test([_rec(SITE - 10, SITE + 50, 0, 60), _rec(SITE - 130, SITE + 10, 80, 200)])

    assert row['td_status'] == td.TD_STATUS_FRAG_GAP
    assert (row['gap_zq'], row['gap_zr']) == (20, 20)


def test_two_fragments_inverted():
    """Two inverted fragments follow the same order rule (inverted copy of a region crossing the site)."""
    row = _test([_rec(SITE, SITE + 70, 0, 70, is_rev=True), _rec(SITE - 130, SITE, 70, 200, is_rev=True)])

    assert row['td_status'] == td.TD_STATUS_TD
    assert row['is_inv'] is True
    assert row['dup'] == [{'chrom': 'chr1', 'pos': SITE - 130, 'end': SITE + 70, 'is_rev': True, 'is_tandem': True}]


#
# Copies containing the site: abutting copy test
#

UNIQ_SITE = 15_000
"""Insertion site in unique sequence of the abutting copy test reference."""

ARRAY_POS = SITE - 525
"""Start of a tandem repeat array (50 bp unit) in the abutting copy test reference. SITE is 25 bp into a unit."""


@pytest.fixture(scope='module')
def abut_ref(tmp_path_factory) -> tuple[str, str]:
    """Reference with a tandem repeat array (40 copies of a 50 bp unit) around SITE, unique elsewhere."""
    rng = np.random.default_rng(11)
    bases = np.array(list('ACGT'))
    unit = ''.join(rng.choice(bases, 50))

    seq = ''.join(rng.choice(bases, 20_000))
    seq = seq[:ARRAY_POS] + unit * 40 + seq[ARRAY_POS + 2_000:]

    path = tmp_path_factory.mktemp('abut') / 'ref.fa'
    path.write_text(f'>chr1\n{seq}\n')
    pysam.faidx(str(path))

    return str(path), seq


def test_contains_site_tandem_repeat(abut_ref):
    """A copy containing the site in a tandem repeat is a TD of the abutting copy."""
    ref_fa, ref_seq = abut_ref

    # Expansion of 4 units at the site; remapping chose the copy 100 bp on each side of the site
    ins = _ins(seq=ref_seq[SITE:SITE + 200])
    rec = [_rec(SITE - 100, SITE + 100, 0, 200, ins=ins)]

    row = _test(rec, ins=ins, ref_fa=ref_fa)
    assert row['td_status'] == td.TD_STATUS_TD
    assert row['site_dist'] == 100
    assert row['abut_score'] == row['copy_score'] == 400.0
    assert row['dup'] == [_dup(SITE, SITE + 200, False)]  # Copy starting at the site (tied with the one ending there)

    # Without the reference, the site test fails
    row = _test(rec, ins=ins)
    assert row['td_status'] == td.TD_STATUS_SITE
    assert row['copy_score'] is None and row['abut_score'] is None

    # Inverted copy
    ins = _ins(seq=rev_compl(ref_seq[SITE:SITE + 200]))
    row = _test([_rec(SITE - 100, SITE + 100, 0, 200, is_rev=True, ins=ins)], ins=ins, ref_fa=ref_fa)
    assert row['td_status'] == td.TD_STATUS_TD
    assert row['dup'] == [_dup(SITE, SITE + 200, True)]


def test_contains_site_unique(abut_ref):
    """A copy of unique sequence containing the site is not a TD (two adjacent copies, R1 R1 R2 R2)."""
    ref_fa, ref_seq = abut_ref

    ins = _ins(pos=UNIQ_SITE, seq=ref_seq[UNIQ_SITE - 120:UNIQ_SITE + 80])
    row = _test([_rec(UNIQ_SITE - 120, UNIQ_SITE + 80, 0, 200, ins=ins)], ins=ins, ref_fa=ref_fa)

    assert row['td_status'] == td.TD_STATUS_SITE
    assert row['copy_score'] == 400.0
    assert row['abut_score'] < row['copy_score'] - 74
    assert row['dup'] is None


#
# Duplicated region length
#

def test_dup_len():
    """The duplicated region must match the aligned inserted bases within the tolerance."""
    # One fragment with a 15 bp deletion inside the copy: 215 bp region for 200 inserted bases
    row = _test([_rec(SITE - 215, SITE, 0, 200)])
    assert row['td_status'] == td.TD_STATUS_TD
    assert row['dup_diff'] == 15

    # 30 bp deletion inside the copy (tolerance 20 bp)
    row = _test([_rec(SITE - 230, SITE, 0, 200)])
    assert row['td_status'] == td.TD_STATUS_DUP_LEN
    assert row['dup_diff'] == 30
    assert row['dup'] is None

    # Two fragments 30 bp apart on the reference: gap(30) = -54 passes the fragment gap check, but the region spans the
    # 30 bp between them
    row = _test([_rec(SITE + 15, SITE + 85, 0, 70), _rec(SITE - 145, SITE - 15, 70, 200)])
    assert row['frag_score'] == -54.0
    assert row['td_status'] == td.TD_STATUS_DUP_LEN
    assert row['dup_diff'] == 30


#
# Stray records
#

def test_stray_filtered_record():
    """A filtered record far from the site is left out if the rest of the insertion is a TD."""
    # Rotated 200 bp TD: the 170 bp head maps at the site, and the 30 bp tail lands on another chromosome
    head = _rec(SITE, SITE + 170, 0, 170)

    row = _test([head, _rec(5_000, 5_030, 170, 200, chrom='chr3', is_filtered=True)])
    assert row['td_status'] == td.TD_STATUS_TD
    assert (row['n_frag'], row['n_drop']) == (2, 1)
    assert (row['gap_x'], row['gap_y']) == (0, 30)
    assert row['dup'] == [{'chrom': 'chr1', 'pos': SITE, 'end': SITE + 170, 'is_rev': False, 'is_tandem': True}]

    # Far on the same chromosome
    row = _test([head, _rec(SITE + 5_000, SITE + 5_030, 170, 200, is_filtered=True)])
    assert row['td_status'] == td.TD_STATUS_TD
    assert row['n_drop'] == 1

    # Not filtered: evidence that part of the insertion is from elsewhere
    row = _test([head, _rec(5_000, 5_030, 170, 200, chrom='chr3')])
    assert row['td_status'] == td.TD_STATUS_CHROM
    assert (row['n_drop'], row['dup']) == (0, None)

    # A third, stray record of a two-fragment TD
    row = _test([
        _rec(SITE, SITE + 70, 0, 70), _rec(SITE + 9_000, SITE + 9_030, 70, 100, is_filtered=True),
        _rec(SITE - 100, SITE, 100, 200),
    ])
    assert row['td_status'] == td.TD_STATUS_TD
    assert (row['n_frag'], row['n_drop'], row['gap_zq']) == (3, 1, 30)

    # The rest still fails: the first result is reported
    row = _test([_rec(SITE + 100, SITE + 270, 0, 170), _rec(5_000, 5_030, 170, 200, chrom='chr3', is_filtered=True)])
    assert row['td_status'] == td.TD_STATUS_CHROM
    assert row['n_drop'] == 0


#
# Tables
#

def test_no_records():
    """No records gives an empty table."""
    df = td.annotate_td(_insdel([_ins()]), pl.DataFrame([], schema={
        'chrom': pl.String, 'pos': pl.Int64, 'end': pl.Int64, 'is_rev': pl.Boolean, 'filter': pl.List(pl.String),
        'qry_pos': pl.Int64,
        'qry_end': pl.Int64, 'var_index': pl.UInt32, 'var_id': pl.String, 'var_align_index': pl.Int32,
        'var_qry_pos': pl.Int64,
        'var_qry_end': pl.Int64,
    }))

    assert df.height == 0 and df.schema == pl.Schema(td.TD_SCHEMA)


def test_records_without_insertion():
    """Records must belong to an insertion in the table."""
    with pytest.raises(ValueError, match='do not match an insertion'):
        td.annotate_td(_insdel([_ins()]), pl.DataFrame([_rec(SITE - 200, SITE, 0, 200, ins=_ins(align_index=7))]))


def test_apply_td(tmp_path):
    """TDs are annotated on the insertion; other variants are unchanged, and the duplication can be derived."""
    ins_td = _ins('ins-td')
    ins_inv = _ins('ins-inv', align_index=2)
    ins_far = _ins('ins-far', align_index=3)

    df_insdel = _insdel([
        ins_td, ins_inv, ins_far,
        {'id': 'del', 'vartype': 'DEL', 'pos': SITE, 'end': SITE + 10, 'varlen': 10, 'qry_pos': QRY_POS,
         'qry_end': QRY_POS + 1, 'align_index': 1},
    ])

    df_td = td.annotate_td(df_insdel, pl.DataFrame([
        _rec(SITE - 200, SITE, 0, 200, ins=ins_td),
        _rec(SITE - 200, SITE, 0, 200, is_rev=True, ins=ins_inv),
        _rec(SITE + 500, SITE + 700, 0, 200, ins=ins_far),
    ], schema_overrides={'var_align_index': pl.Int32}))

    df = td.apply_td(df_insdel.lazy(), df_td).collect()

    assert df.columns == df_insdel.columns + ['varsubtype', 'dup']
    assert df['id'].to_list() == df_insdel['id'].to_list()
    assert df.select('id', 'varsubtype', 'dup').rows() == [
        ('ins-td', 'DUP:TANDEM', [_dup(SITE - 200, SITE, False)]),
        ('ins-inv', 'DUP:TANDEM:INV', [_dup(SITE - 200, SITE, True)]),
        ('ins-far', None, None),
        ('del', None, None),
    ]

    # Derived duplications have the insertion's subtype
    ref_fa = tmp_path / 'ref.fa'
    ref_fa.write_text('>chr1\n' + 'ACGT' * 5_000 + '\n')
    pysam.faidx(str(ref_fa))

    collect_list = {'dup': []}
    add_ins_derived(
        df=df.with_columns(pl.lit(1.0).alias('var_score')).lazy(), collect_list=collect_list, ref_fa=ref_fa
    )

    df_dup = pl.concat(collect_list['dup']).collect()

    assert df_dup.select('derived', 'vartype', 'varsubtype', 'pos', 'end').rows() == [
        ('ins-td', 'DUP', 'DUP:TANDEM', SITE - 200, SITE),
        ('ins-inv', 'DUP', 'DUP:TANDEM:INV', SITE - 200, SITE),
    ]
