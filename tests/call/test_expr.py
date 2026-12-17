"""Tests for variant calling expressions (pav3.call.expr)."""
from __future__ import annotations

import polars as pl
import pytest

from pav3.call.expr import dup_subtype_expr
from pav3.const import DUP_SUBTYPE_DISPERSED, DUP_SUBTYPE_INV, DUP_SUBTYPE_TANDEM, DUP_SUBTYPE_TANDEM_INV


@pytest.mark.parametrize('tandem, inv, subtype', [
    (True, True, DUP_SUBTYPE_TANDEM_INV),
    (True, False, DUP_SUBTYPE_TANDEM),
    (True, None, DUP_SUBTYPE_TANDEM),
    (False, True, DUP_SUBTYPE_INV),
    (None, True, DUP_SUBTYPE_INV),
    (False, False, DUP_SUBTYPE_DISPERSED),
    (None, None, DUP_SUBTYPE_DISPERSED),
])
def test_dup_subtype(tandem, inv, subtype):
    """Each combination of tandem and inverted gives its subtype, and null reads as False."""
    df = pl.DataFrame({'tandem': [tandem], 'inv': [inv]}, schema={'tandem': pl.Boolean, 'inv': pl.Boolean})

    assert df.select(dup_subtype_expr(pl.col('tandem'), pl.col('inv'))).item() == subtype


@pytest.mark.parametrize('tandem, subtypes', [
    (True, [DUP_SUBTYPE_TANDEM_INV, DUP_SUBTYPE_TANDEM, DUP_SUBTYPE_TANDEM]),
    (False, [DUP_SUBTYPE_INV, DUP_SUBTYPE_DISPERSED, DUP_SUBTYPE_DISPERSED]),
])
def test_dup_subtype_literal_on_chunked_frame(tandem, subtypes):
    """A literal argument works on a frame with more than one chunk (CPX-derived duplications pass one).

    In Polars 1.42.1, a function of literals only used more than once in a projection (the subtype expression once
    applied "fill_null" to its arguments) fails on such a frame with a ShapeError, depending on how the frame is
    chunked.
    """
    df = pl.concat(
        [pl.DataFrame({'inv': [inv]}, schema={'inv': pl.Boolean}) for inv in (True, False, None)],
        rechunk=False,
    )

    assert df.n_chunks() > 1

    df = df.lazy().with_columns(dup_subtype_expr(pl.lit(tandem), pl.col('inv')).alias('varsubtype')).collect()

    assert df['varsubtype'].to_list() == subtypes
