"""Tests for alignment lift utilities (pav3.align.lift)."""

from agglovar.align import op

from pav3.align.lift import LiftRange


def test_lift_range_op_char():
    """A lift range reports the character of its operation code, or None if the code is unknown."""
    assert LiftRange(0, 10, op.EQ).op_char == '='
    assert LiftRange(0, 10, op.D).op_char == 'D'
    assert LiftRange(0, 10, 99).op_char is None
