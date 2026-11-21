"""Tests for alignment operation utilities (pav3.align.op).

The clipping normalization cases cover GitHub issue #17:

* Bug A: the right-end index was computed before the left end was rewritten, so a left end with two or more clipping
  or indel operations duplicated the right hard-clip (crash in ``check_record``) or kept right-end operations (silent).
* Bug B: terminal deletions were folded into the hard-clip, so they were counted as query bases, and a leading
  deletion did not move the reference start.
"""

import numpy as np
import pytest

from pav3.align import op
from pav3.align.records import count_ops

NORMALIZE_CASES = [
    # Unchanged behavior
    pytest.param('20=', '20=', 0, id='no-clip'),
    pytest.param('10H20=15H', '10H20=15H', 0, id='hard-clip'),
    pytest.param('10S20=15S', '10H20=15H', 0, id='soft-to-hard'),
    pytest.param('10H20=3X15H', '10H20=3X15H', 0, id='terminal-mismatch-kept'),
    pytest.param('10H20=5I15H', '10H20=20H', 0, id='trailing-ins'),
    pytest.param('10H20=3S', '10H20=3H', 0, id='trailing-soft'),
    pytest.param('10H20=5I', '10H20=5H', 0, id='trailing-ins-no-clip'),
    pytest.param('5I20=', '5H20=', 0, id='leading-ins-no-clip'),

    # Bug A: left run of two or more operations (crashed in check_record before the fix)
    pytest.param('144783H7D241=243333H', '144783H241=243333H', 7, id='issue-17-record'),
    pytest.param('8H2S20=15H', '10H20=15H', 0, id='hard-soft-left'),
    pytest.param('10H5I20=15H', '15H20=15H', 0, id='hard-ins-left'),
    pytest.param('10S5I20=15H', '15H20=15H', 0, id='soft-ins-left'),
    pytest.param('10H3S5I20=15H', '18H20=15H', 0, id='left-run-3'),
    pytest.param('10H3S5D20=15H', '13H20=15H', 5, id='left-run-3-del'),

    # Bug A: left and right runs of two or more operations (silently wrong before the fix)
    pytest.param('8H2S20=3S15H', '10H20=18H', 0, id='hard-soft-both'),
    pytest.param('10H7D20=7D15H', '10H20=15H', 7, id='del-both'),
    pytest.param('10H5D20=7I3D15H', '10H20=22H', 5, id='right-run-3'),

    # Bug B: terminal deletions are reference bases, not query clipping
    pytest.param('10H7D20=', '10H20=', 7, id='leading-del'),
    pytest.param('7D20=15H', '20=15H', 7, id='leading-del-no-clip'),
    pytest.param('10H20=7D15H', '10H20=15H', 0, id='trailing-del'),
    pytest.param('10H5I3D20=', '15H20=', 3, id='leading-ins-del'),
    pytest.param('10H3D5I20=', '15H20=', 3, id='leading-del-ins'),
]


@pytest.mark.parametrize('cigar_in,cigar_out,ref_offset', NORMALIZE_CASES)
def test_normalize_clipping(cigar_in: str, cigar_out: str, ref_offset: int) -> None:
    """Terminal clipping and indel runs become one hard-clip, and leading deletions are returned as an offset."""
    op_arr = op.cigar_to_arr(cigar_in)

    norm_arr, norm_offset = op.normalize_clipping(op_arr)

    assert op.arr_to_cigar(norm_arr) == cigar_out
    assert norm_offset == ref_offset

    count_ops({'align_ops': op.arr_to_row(norm_arr)})  # The check that failed in issue #17


def test_normalize_clipping_dtype() -> None:
    """The output keeps the input dtype."""
    op_arr = op.cigar_to_arr('10H7D20=7D15H').astype(np.int32)

    norm_arr, _ = op.normalize_clipping(op_arr)

    assert norm_arr.dtype == np.int32


@pytest.mark.parametrize('cigar', ['10H15S', '10H7D15H', '5I'])
def test_normalize_clipping_only_removed(cigar: str) -> None:
    """An alignment with only clipping and indel operations is an error."""
    with pytest.raises(ValueError, match='only of removed bases'):
        op.normalize_clipping(op.cigar_to_arr(cigar))


def test_normalize_clipping_empty() -> None:
    """An empty operation array is returned unchanged."""
    op_arr = np.zeros((0, 2), dtype=np.int64)

    norm_arr, ref_offset = op.normalize_clipping(op_arr)

    assert norm_arr.shape == (0, 2)
    assert ref_offset == 0


def _rand_end(rng: np.random.Generator) -> list[tuple[int, int]]:
    """Generate a SAM-valid left end run: hard-clip outermost, then soft-clip, then indels next to the aligned core.

    Reverse the run for the right end.
    """
    run = []

    if rng.random() < 0.5:
        run.append((op.H, int(rng.integers(1, 50))))

    if rng.random() < 0.5:
        run.append((op.S, int(rng.integers(1, 50))))

    for _ in range(rng.integers(0, 3)):
        run.append((int(rng.choice([op.I, op.D])), int(rng.integers(1, 50))))

    return run


def _rand_core(rng: np.random.Generator) -> list[tuple[int, int]]:
    """Generate aligned core operations that start and end with a match or mismatch."""
    core = [(int(rng.choice([op.EQ, op.X])), int(rng.integers(1, 50)))]

    for _ in range(rng.integers(0, 4)):
        core.append((int(rng.choice([op.EQ, op.X, op.I, op.D])), int(rng.integers(1, 50))))

    if core[-1][0] not in op.EQX_SET:
        core.append((op.EQ, int(rng.integers(1, 50))))

    return core


def test_normalize_clipping_invariants() -> None:
    """Random SAM-valid CIGARs keep their aligned core with query bases at each end folded into one hard-clip."""
    rng = np.random.default_rng(17)

    for _ in range(500):
        op_l, core, op_r = _rand_end(rng), _rand_core(rng), _rand_end(rng)[::-1]
        op_arr = np.array(op_l + core + op_r, dtype=np.int64)
        cigar = op.arr_to_cigar(op_arr)

        norm_arr, ref_offset = op.normalize_clipping(op_arr)

        clip_l = sum(op_len for op_code, op_len in op_l if op_code != op.D)
        clip_r = sum(op_len for op_code, op_len in op_r if op_code != op.D)
        expected = [(op.H, clip_l)] * (clip_l > 0) + core + [(op.H, clip_r)] * (clip_r > 0)

        assert np.array_equal(norm_arr, np.array(expected)), cigar
        assert ref_offset == sum(op_len for op_code, op_len in op_l if op_code == op.D), cigar

        count_ops({'align_ops': op.arr_to_row(norm_arr)})
