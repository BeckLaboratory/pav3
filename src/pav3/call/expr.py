"""Polars expressions used by variant calling routines."""

# TODO: Switch to agglovar expressions

__all__ = [
    'id_snv',
    'id_nonsnv',
    'sort_expr',
    'qry_region_expr',
    'id_expr',
    'id_base_expr',
    'id_version_expr',
    'dup_subtype_expr',
    'dup_region_subtype_expr',
    'ins_dup_subtype_expr',
]

from typing import Optional

import polars as pl

from ..const import DUP_SUBTYPE_DISPERSED, DUP_SUBTYPE_INV, DUP_SUBTYPE_TANDEM, DUP_SUBTYPE_TANDEM_INV


def id_snv() -> pl.Expr:
    """Generate SNV IDs.

    :return: Expression for generating the ID column.
    """
    return (
        pl.concat_str(
            pl.col('chrom'),
            pl.lit('-'),
            pl.col('pos') + 1,
            pl.lit('-SNV-'),
            pl.col('ref').str.to_uppercase(),
            pl.col('alt').str.to_uppercase(),
        )
        .alias('id')
    )


def id_nonsnv() -> pl.Expr:
    """Generate non-SNV IDs.

    :return: Expression for generating the ID column.
    """
    return (
        pl.concat_str(
            pl.col('chrom'),
            pl.lit('-'),
            (pl.col('pos') + 1).cast(pl.String),
            pl.lit('-'),
            pl.col('vartype').str.to_uppercase(),
            pl.lit('-'),
            pl.col('varlen').cast(pl.String)
        )
        .alias('id')
    )


def sort_expr(has_id: bool = True) -> list[pl.Expr]:
    """Arguments to `sort()` for variant tables.

    :return: Sort expression.
    """
    return [
        pl.col('chrom'),
        pl.col('pos'),
        pl.col('end'),
        pl.col('filter').list.len(),
    ] + (
        [pl.col('id')] if has_id else []
    )


def qry_region_expr() -> pl.Expr:
    """Get query region string from `qry_id`, `qry_pos`, and `qry_end` columns.

    :return: Query region expression.
    """
    return pl.concat_str(
        'qry_id', pl.lit(':'), pl.col('qry_pos') + 1, pl.lit('-'), pl.col('qry_end')
    ).alias('qry_region')


def id_expr() -> pl.Expr:
    """Generate variant IDs for any variant type.

    :return: ID expression.
    """
    id_snv_expr = id_snv()
    id_nonsnv_expr = id_nonsnv()

    return (
        pl.when(pl.col('vartype').str.to_uppercase() == 'SNV')
        .then(id_snv_expr)
        .otherwise(id_nonsnv_expr)
        .alias('id')
    )


def id_base_expr(
        col: str = 'id',
) -> pl.Expr:
    """Get IDs without a version (".N" suffix).

    :param col: ID column.

    :return: Base ID expression (String, not named).
    """
    return pl.col(col).str.replace(r'\.[0-9]+$', '')


def id_version_expr(
        base_id: pl.Expr,
        order_by: list[pl.Expr],
        offset: Optional[pl.Expr] = None,
) -> pl.Expr:
    """Version IDs.

    Variants sharing a base ID are numbered in `order_by` order, starting from `offset` (0 if not set). Number 0 keeps
    the base ID, and other numbers are appended (".1", ".2", ...). Versions do not depend on table order if `order_by`
    is unique within each base ID.

    :param base_id: Base ID (unversioned).
    :param order_by: Order of variants sharing a base ID (e.g. filter count, then a unique variant index).
    :param offset: First version for each variant (e.g. one more than the highest version of IDs already used).

    :return: Versioned ID expression, named "id".
    """
    version = pl.int_range(pl.len(), dtype=pl.Int64).over(base_id, order_by=order_by)

    if offset is not None:
        version = version + offset

    return (
        pl.when(version > 0)
        .then(pl.concat_str(base_id, pl.lit('.'), version.cast(pl.String)))
        .otherwise(base_id)
        .alias('id')
    )


def dup_subtype_expr(
        tandem: pl.Expr,
        inv: pl.Expr,
) -> pl.Expr:
    """Get the duplication subtype ("varsubtype") from whether a copy is tandem and whether it is inverted.

    Null values are read as False. Callers decide what "inverted" means for a copy on another reference sequence (see
    `pav3.const.DUP_SUBTYPE_DISPERSED`).

    Either argument may be a plain literal (e.g. ``pl.lit(True)``) because no function is applied to the arguments.
    Polars 1.42.1 fails on a frame with more than one chunk when a function of literals only that it does not fold to a
    constant (e.g. ``pl.lit(True).fill_null(False)``) appears more than once in a projection: common subexpression
    elimination factors it out ("ShapeError: unable to add a column of length 0 to a DataFrame of height 1", or
    "cannot evaluate two Series of different lengths").

    :param tandem: Boolean expression, True if the copy is adjacent to the duplicated region.
    :param inv: Boolean expression, True if the copy is in the opposite orientation of the duplicated region.

    :returns: String expression with one of the `pav3.const.DUP_SUBTYPES` values.
    """
    # A null condition selects "otherwise", so nulls read as False without fill_null
    return (
        pl.when(tandem)
        .then(pl.when(inv).then(pl.lit(DUP_SUBTYPE_TANDEM_INV)).otherwise(pl.lit(DUP_SUBTYPE_TANDEM)))
        .otherwise(pl.when(inv).then(pl.lit(DUP_SUBTYPE_INV)).otherwise(pl.lit(DUP_SUBTYPE_DISPERSED)))
        .cast(pl.String)
    )


def dup_region_subtype_expr(
        dup: pl.Expr,
        chrom: pl.Expr,
) -> pl.Expr:
    """Get the subtype of one duplicated region copied by a variant.

    Tandem comes from the region ("is_tandem": the copy is adjacent to the region, set where the region is found), and
    inverted from the region's orientation ("is_rev") on the variant's reference sequence only.

    :param dup: Struct expression, one element of a "dup" column (:const:`pav3.schema.VARIANT`).
    :param chrom: Reference sequence of the variant carrying the copy.

    :returns: String expression with one of the `pav3.const.DUP_SUBTYPES` values.
    """
    return dup_subtype_expr(
        dup.struct.field('is_tandem'),
        dup.struct.field('is_rev') & (dup.struct.field('chrom') == chrom),
    )


def ins_dup_subtype_expr() -> pl.Expr:
    """Get the subtype of an insertion from its duplicated regions ("dup").

    An insertion with one region has the subtype of that region, so it matches the duplication derived from it
    (:func:`pav3.call.integrate.add_ins_derived`). With several regions, the longest one decides (the first in "dup"
    if tied): the insertion is mostly a copy of that region.

    :returns: String expression with one of the `pav3.const.DUP_SUBTYPES` values, or null without regions. Uses
        columns "dup" and "chrom".
    """
    longest = pl.col('dup').list.eval(
        pl.element().sort_by(
            pl.element().struct.field('end') - pl.element().struct.field('pos'),
            descending=True, maintain_order=True,
        )
    ).list.first()

    return (
        pl.when((pl.col('dup').list.len() > 0).fill_null(False))
        .then(dup_region_subtype_expr(longest, pl.col('chrom')))
        .otherwise(pl.lit(None, dtype=pl.String))
    )
