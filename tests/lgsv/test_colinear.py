"""Tests for anchoring variants on records inside colinear ranges (pav3.lgsv.chain, pav3.lgsv.call).

Records A..E of one query that are colinear on the reference, where A and E anchor a supported variant, make B, C and D
anchors for variants between records of A..E.
"""

from pathlib import Path
from types import SimpleNamespace

from agglovar.align.score import get_score_model
import numpy as np
import polars as pl
import pysam
import pytest

from pav3.align.tables import sam_to_align_table
from pav3.align.trim import trim_alignments_qry
from pav3.const import DEFAULT_LG_GAP_SCALE
from pav3.lgsv.call import call_from_align
from pav3.lgsv.chain import ColinearRanges, get_chain_set, is_colinear
from pav3.lgsv.resources import CallerResources
from pav3.seq import rev_compl

MIN_ANCHOR_SCORE = 100.0


def _row(pos: int, end: int, chrom: str = 'chr1', is_rev: bool = False, **cols) -> dict:
    return {'chrom': chrom, 'pos': pos, 'end': end, 'is_rev': is_rev, **cols}


@pytest.mark.parametrize('row_a, row_b, expected', [
    (_row(0, 100), _row(200, 300), True),  # Gap
    (_row(0, 100), _row(50, 300), True),  # Overlap
    (_row(0, 100), _row(100, 300), True),  # Abutting
    (_row(0, 300), _row(100, 200), False),  # b inside a
    (_row(100, 200), _row(0, 300), False),  # a inside b
    (_row(0, 100), _row(0, 300), False),  # Same start
    (_row(200, 300), _row(0, 100), False),  # Reference order reversed
    (_row(200, 300, is_rev=True), _row(0, 100, is_rev=True), True),  # Reverse-complemented query: right to left
    (_row(0, 100, is_rev=True), _row(200, 300, is_rev=True), False),
    (_row(0, 100), _row(200, 300, is_rev=True), False),  # Strand
    (_row(0, 100), _row(200, 300, chrom='chr2'), False),  # Chromosome
])
def test_is_colinear(row_a, row_b, expected):
    """Colinear: same chromosome and strand, reference order by strand, neither record contains the other."""
    assert is_colinear(row_a, row_b) == expected


def _df_align(rows: list[dict]) -> pl.DataFrame:
    """Build records of query q1 in query order, each 100 query bases after the previous one (unless set in a row)."""
    return pl.DataFrame([
        {
            'qry_id': 'q1', 'qry_pos': index * 200, 'qry_end': index * 200 + 100, 'align_index': index,
            'in_qryref': True, 'filter': [], **row
        } for index, row in enumerate(rows)
    ])


def test_colinear_ranges():
    """Records between the anchors of a supported pair in one colinear range are supported by the lesser anchor."""
    ranges = ColinearRanges(_df_align([
        _row(0, 100, score=1_000.0),
        _row(200, 300, score=10.0),
        _row(400, 500, score=20.0, filter=['LCALIGN']),
        _row(600, 700, score=30.0),
        _row(800, 900, score=800.0),
        _row(1_000, 1_100, chrom='chr2', score=500.0),
        _row(1_200, 1_300, chrom='chr2', score=40.0),
        _row(1_400, 1_500, chrom='chr2', score=600.0),
    ]), [(0, 4), (0, 5), (4, 7), (5, 6), (5, 7)])  # (0, 5) and (4, 7) cross runs, (5, 6) has nothing between

    assert ranges.anchor_score(1, 3) == 800.0
    assert ranges.anchor_score(0, 1) == 800.0  # The range end keeps its own score
    assert ranges.anchor_score(1, 2) == 20.0  # Records failing filters keep their own score
    assert ranges.anchor_score(5, 6) == 500.0

    # Not raised above the records' own scores
    assert ranges.anchor_score(2, 3) is None
    assert ranges.anchor_score(3, 5) is None  # No range contains both
    assert ranges.anchor_score(4, 5) is None


def test_colinear_ranges_filtered_border():
    """Records failing filters do not border a range: they cannot lend their score to passing records."""
    ranges = ColinearRanges(_df_align([
        _row(0, 100, score=5_000.0, filter=['MAPQ']),
        _row(200, 300, score=30.0),
        _row(400, 500, score=30.0),
        _row(600, 700, score=5_000.0, filter=['MAPQ']),
    ]), [(0, 3)])

    assert ranges.anchor_score(1, 2) is None


def test_colinear_ranges_nested():
    """Two records inside different inner ranges are supported only by a range containing both."""
    ranges = ColinearRanges(
        _df_align([_row(index * 200, index * 200 + 100, score=score) for index, score in enumerate(
            [100.0, 1_000.0, 10.0, 1_000.0, 1_000.0, 10.0, 1_000.0, 100.0]
        )]),
        [(0, 7), (1, 3), (4, 6)]
    )

    assert ranges.anchor_score(2, 5) == 100.0
    assert ranges.anchor_score(1, 2) == 1_000.0


def test_chain_set_ranges():
    """Records in a range chain with range anchor scores: adjacent records always, others within their own reach."""
    df_align = _df_align([
        _row(0, 1_000, qry_pos=0, qry_end=1_000, score=2_000.0),
        _row(1_100, 1_130, qry_pos=1_100, qry_end=1_130, score=60.0),
        _row(1_300, 1_330, qry_pos=1_200, qry_end=1_230, score=60.0),
        _row(3_000, 4_000, qry_pos=1_300, qry_end=2_300, score=2_000.0),
    ])

    caller_resources = SimpleNamespace(
        score_model=get_score_model(), pav_params=SimpleNamespace(lg_gap_scale=DEFAULT_LG_GAP_SCALE)
    )

    assert get_chain_set(df_align, caller_resources, MIN_ANCHOR_SCORE) == {(0, 3)}

    assert get_chain_set(
        df_align, caller_resources, MIN_ANCHOR_SCORE, ranges=ColinearRanges(df_align, [(0, 3)])
    ) == {(0, 1), (0, 2), (0, 3), (1, 2), (2, 3)}  # Record 1 (score 60) cannot reach record 3


class _Data:
    """A query with two deletions around a short piece aligned between them.

    * q1: chr1:0-30,000, chr1:50,000-50,300, chr1:65,000-95,000. The 300 bp piece is too short to anchor either
      deletion on its own.
    * q2: as q1 with the piece inverted (not colinear).
    * q3: as q1 with the piece failing filters (MAPQ).
    """

    def __init__(self, path: Path):
        rng = np.random.default_rng(7)
        c1 = ''.join(rng.choice(np.array(list('ACGT')), 100_000))
        piece = c1[50_000:50_300]

        qry = {
            'q1': c1[:30_000] + piece + c1[65_000:95_000],
            'q2': c1[:30_000] + rev_compl(piece) + c1[65_000:95_000],
            'q3': c1[:30_000] + piece + c1[65_000:95_000],
        }

        sam_lines = []

        for qry_id, flag_piece, mapq_piece in (('q1', 2048, 60), ('q2', 2064, 60), ('q3', 2048, 10)):
            sam_lines += [
                f'{qry_id}\t0\tchr1\t1\t60\t30000=30300H\t*\t0\t0\t*\t*\n',
                f'{qry_id}\t{flag_piece}\tchr1\t50001\t{mapq_piece}\t30000H300=30000H\t*\t0\t0\t*\t*\n',
                f'{qry_id}\t2048\tchr1\t65001\t60\t30300H30000=\t*\t0\t0\t*\t*\n',
            ]

        ref_fa, qry_fa, sam_path = str(path / 'ref.fa'), str(path / 'qry.fa'), path / 'align.sam'

        with open(ref_fa, 'w') as out_file:
            out_file.write(f'>chr1\n{c1}\n')

        with open(qry_fa, 'w') as out_file:
            out_file.write(''.join(f'>{qry_id}\n{seq}\n' for qry_id, seq in qry.items()))

        with open(sam_path, 'w') as out_file:
            out_file.write(f'@HD\tVN:1.6\n@SQ\tSN:chr1\tLN:{len(c1)}\n' + ''.join(sam_lines))

        pysam.faidx(ref_fa)
        pysam.faidx(qry_fa)

        df_qry_fai = pl.DataFrame({'qry_id': list(qry), 'len': [len(seq) for seq in qry.values()]})
        df_none = sam_to_align_table(sam_path=sam_path, df_qry_fai=df_qry_fai, min_mapq=20)
        df_qry = trim_alignments_qry(df_none, df_qry_fai)

        self.caller_resources = CallerResources(
            df_align_qry=df_qry,
            df_align_qryref=df_qry,
            df_align_none=df_none,
            ref_fa_filename=ref_fa,
            qry_fa_filename=qry_fa,
            log_file=None,
            verbose=False,
        )

        self.calls = {
            (var.qry_id, var.vartype, var.pos, var.end): var
            for var in call_from_align(self.caller_resources, min_anchor_score='50bp')
        }


@pytest.fixture(scope='module')
def data(tmp_path_factory) -> _Data:
    """Alignments and calls shared by the tests."""
    return _Data(tmp_path_factory.mktemp('colinear'))


def test_colinear_deletions(data):
    """The anchors around a colinear piece support two deletions instead of one complex variant."""
    assert sorted(key for key in data.calls if key[0] == 'q1') == [
        ('q1', 'DEL', 30_000, 50_000),
        ('q1', 'DEL', 50_300, 65_000),
    ]


def test_inverted_piece_not_colinear(data):
    """An inverted piece is not colinear with the anchors: the event stays one complex variant."""
    (key, var), = [(key, var) for key, var in data.calls.items() if key[0] == 'q2']

    var.complete_anno()

    assert key == ('q2', 'CPX', 30_000, 65_000)
    assert var.varsubtype == 'DEL:INV:DEL'


def test_filtered_piece_not_anchor(data):
    """A piece failing filters does not anchor by range support: the event stays one passing complex variant."""
    (key, var), = [(key, var) for key, var in data.calls.items() if key[0] == 'q3']

    var.complete_anno()

    assert key == ('q3', 'CPX', 30_000, 65_000)
    assert var.is_pass
    assert var.trace_ref == 'DEL[35,000]'
    assert var.trace_qry == 'INS[300(.)]:TS[35,000(+)]'
