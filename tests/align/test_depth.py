"""Tests for alignment depth tables (pav3.align.tables.align_depth_table)."""

import polars as pl
import pytest

from pav3.align.tables import align_depth_table

DF_FAI = pl.DataFrame({'chrom': ['chr1'], 'len': [1_000]})


def _align(*intervals: tuple[int, int]) -> pl.DataFrame:
    """Alignment table with records on chr1 at the given (pos, end) intervals."""
    return pl.DataFrame(
        {
            'chrom': ['chr1'] * len(intervals),
            'pos': [pos for pos, _ in intervals],
            'end': [end for _, end in intervals],
        },
        schema={'chrom': pl.String, 'pos': pl.Int64, 'end': pl.Int64},
    )


def _rows(df: pl.DataFrame) -> list[tuple[int, int, int]]:
    return df.select('pos', 'end', 'depth').rows()


@pytest.mark.parametrize('first_pos', [0, 100])
def test_depth_zero_with_fai(first_pos):
    """With a FASTA index, the chromosome is covered end to end, including depth-0 intervals between records.

    The first record may start at position 0 (common with T2T references), which must not remove the depth-0 interval
    between the records (a deletion in a complex variant's reference trace).
    """
    expected = [(first_pos, 300, 1), (300, 500, 0), (500, 800, 1), (800, 1_000, 0)]

    if first_pos > 0:
        expected = [(0, first_pos, 0)] + expected

    assert _rows(align_depth_table(_align((first_pos, 300), (500, 800)), df_fai=DF_FAI)) == expected


def test_depth_without_fai():
    """Without a FASTA index, only intervals with alignments are reported."""
    assert _rows(align_depth_table(_align((0, 300), (200, 400), (500, 800)))) == [
        (0, 200, 1), (200, 300, 2), (300, 400, 1), (500, 800, 1)
    ]
