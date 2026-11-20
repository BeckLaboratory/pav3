"""Variant calling utilities."""

__all__ = [
    'COMPL_TR_FROM',
    'COMPL_TR_TO',
    'var_index_start',
    'add_var_index',
    'sort_total',
    'var_index_source_expr',
]

from typing import TypeVar

import polars as pl

from .. import schema
from ..const import VAR_INDEX_SOURCE, VAR_INDEX_SOURCE_SHIFT

_FrameT = TypeVar('_FrameT', pl.DataFrame, pl.LazyFrame)

COMPL_TR_FROM = [
    'a', 'A', 'c', 'C', 'g', 'G', 't', 'T',  # 1-base
    'r', 'R', 'm', 'M', 'w', 'W', 's', 'S', 'y', 'Y', 'k', 'K',  # 2-base
    'v', 'V', 'h', 'H', 'd', 'D', 'b', 'B',  # 3-base
    'n', 'N',  # 4-base
    'u', 'U',  # U to T
]
"""Base complement table on IUPAC notation, source base. Complement is in `COMPL_TR_TO` at the same index."""

COMPL_TR_TO = [
    't', 'T', 'g', 'G', 'c', 'C', 'a', 'A',  # 1-base
    'y', 'Y', 'k', 'K', 'w', 'W', 's', 'S', 'r', 'R', 'm', 'M',  # 2-base
    'b', 'B', 'd', 'D', 'h', 'H', 'v', 'V',  # 3-base
    'n', 'N',  # 4-base
    't', 'T',  # U to T
]
"""Base complement table on IUPAC notation, complement base. Source base is in `COMPL_TR_FROM` at the same index."""

# # Code for generating base complement table:
#
# base_to_code = {
#     ('a',): 'a',
#     ('c',): 'c',
#     ('g',): 'g',
#     ('t',): 't',
#
#     ('a', 'g',): 'r',
#     ('a', 'c',): 'm',
#     ('a', 't',): 'w',
#     ('c', 'g',): 's',
#     ('c', 't',): 'y',
#     ('g', 't',): 'k',
#
#     ('a', 'c', 'g',): 'v',
#     ('a', 'c', 't',): 'h',
#     ('a', 'g', 't',): 'd',
#     ('c', 'g', 't',): 'b',
#
#     ('a', 'c', 'g', 't',): 'n',
# }
#
# compl_tr = {
#     'a': 't',
#     't': 'a',
#     'c': 'g',
#     'g': 'c',
# }
#
# tr_list = []
#
# for key, value in base_to_code.items():
#     compl = base_to_code[
#         tuple(sorted((compl_tr[b] for b in key)))
#     ]
#
#     tr_list.append((value, compl))
#     tr_list.append((value.upper(), compl.upper()))
#
# tr_list.append(('u', 't'))
# tr_list.append(('U', 'T'))
#
# tr_from = [v[0] for v in tr_list]
# tr_to = [v[1] for v in tr_list]


def var_index_start(
        source: str,
) -> int:
    """Get the first "var_index" of a variant source.

    :param source: Variant source (a key of :const:`pav3.const.VAR_INDEX_SOURCE`).

    :returns: First "var_index" of the source.

    :raises ValueError: If `source` is not a known source.
    """
    if source not in VAR_INDEX_SOURCE:
        raise ValueError(
            f'Unknown variant index source: "{source}" (expected one of {", ".join(VAR_INDEX_SOURCE.keys())})'
        )

    return VAR_INDEX_SOURCE[source] << VAR_INDEX_SOURCE_SHIFT


def add_var_index(
        df: _FrameT,
        source: str,
        offset: int = 0,
) -> _FrameT:
    """Number variants in table order ("var_index").

    The first variant gets the first index of the source (:func:`var_index_start`) plus `offset`. The table must be
    in a deterministic order, so a variant gets the same index when it is called again from the same alignments.

    :param df: Variant table. An existing "var_index" column is replaced.
    :param source: Variant source (a key of :const:`pav3.const.VAR_INDEX_SOURCE`).
    :param offset: Number of variants of the source numbered before this table.

    :returns: `df` with "var_index" (the first column).

    :raises ValueError: If the source would number more variants than its range holds.
    """
    n = df.height if isinstance(df, pl.DataFrame) else df.select(pl.len()).collect().item()

    if offset < 0 or offset + n > (1 << VAR_INDEX_SOURCE_SHIFT):
        raise ValueError(
            f'Too many variants for the variant index range of source "{source}": {offset + n:,d} '
            f'(maximum {1 << VAR_INDEX_SOURCE_SHIFT:,d})'
        )

    return (
        df
        .drop('var_index', strict=False)
        .with_row_index('var_index', offset=var_index_start(source) + offset)
        .with_columns(pl.col('var_index').cast(schema.VARIANT['var_index']))
    )


def sort_total(
        df: pl.DataFrame,
        *by: str | pl.Expr,
        **kwargs,
) -> pl.DataFrame:
    """Sort a table in a deterministic order before numbering its rows (:func:`add_var_index`).

    Rows are sorted by `by`, and rows tied on `by` by a hash of the whole row, so only identical rows are left in an
    arbitrary order (and numbering them in either order gives the same table).

    :param df: Table.
    :param by: Sort columns or expressions.
    :param kwargs: Other arguments to :meth:`polars.DataFrame.sort` (e.g. "nulls_last").

    :returns: Sorted table.
    """
    return df.sort(*by, pl.struct(pl.all()).hash().alias('_row_hash'), **kwargs)


def var_index_source_expr(
        col: str = 'var_index',
) -> pl.Expr:
    """Get the variant source of "var_index" values (a key of :const:`pav3.const.VAR_INDEX_SOURCE`).

    :param col: Variant index column.

    :returns: Expression for the source name (String), named "var_index_source".
    """
    return (
        (pl.col(col).cast(pl.UInt32) // (1 << VAR_INDEX_SOURCE_SHIFT))
        .replace_strict({code: name for name, code in VAR_INDEX_SOURCE.items()}, default=None, return_dtype=pl.String)
        .alias('var_index_source')
    )
