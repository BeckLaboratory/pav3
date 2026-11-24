"""Constants for figure generation."""

ALIGN_COLORMAP: str = 'plasma'
"""Color map for alignment tracks."""

COLOR_VARTYPE: dict[str, tuple[float, float, float]] = {
    'INS': (0.25, 0.25, 1.0),
    'DEL': (1.0, 0.25, 0.25),
    'INV': (0.375, 1.0, 0.375),
    'DUP': (1.0, 0.25, 1.0),
    'SNV': (0.0, 0.0, 0.0),
    'RGN': (0.0, 0.0, 0.0),
    'SUB': (0.0, 0.0, 0.0),
    'CPX': (0.0, 0.0, 0.0),

    'CPX_INS': (0.2510, 0.2510, 1.0000),
    'CPX_DEL': (1.0000, 0.2510, 0.2510),
    'CPX_INV': (0.3765, 1.0000, 0.3765),

    'CPX_DUP': (1.0000, 0.2510, 1.0000),
    'CPX_TRP': (0.8510, 0.2118, 0.8510),
    'CPX_QUAD': (0.7020, 0.1765, 0.7020),
    'CPX_HDUP': (0.3765, 0.1255, 0.3765),

    'CPX_INVDUP': (0.3216, 0.8510, 0.3686),
    'CPX_INVTRP': (0.2745, 0.7020, 0.2745),
    'CPX_INVQUAD': (0.2157, 0.5490, 0.2157),
    'CPX_INVHDUP': (0.1569, 0.4000, 0.1569),

    'CPX_MIXDUP': (0.8510, 0.5216, 0.1451),
    'CPX_MIXTRP': (0.7020, 0.4275, 0.1176),
    'CPX_MIXQUAD': (0.5451, 0.3333, 0.0941),
    'CPX_MIXHDUP': (0.4000, 0.2471, 0.0706),

    'CPX_NML': (0.2000, 0.2000, 0.2000),

    'CPX_UNMAPPED': (0.4510, 0.4510, 0.4510),
}
"""Variant type colors."""

FILTER_LIGHTEN: float = 0.25
"""Lighten colors of filtered records by this amount (see :func:`pav3.fig.util.lighten_color`)."""

ALIGN_FILL_DIM_QRY: float = 0.6
"""Tint of colors of filled loci complete in query-trimmed but not query-reference-trimmed alignments (see
:func:`pav3.fig.util.tint_color`, 1.0 is the haplotype color). Lightening dark colors instead brightens them."""

ALIGN_FILL_DIM_NONE: float = FILTER_LIGHTEN
"""Lighten colors of filled loci not complete in query-trimmed alignments (the level of filtered records)."""

CPX_STRUCT_COLOR: dict[str, tuple[float, float, float]] = {
    'DEL': (1.0, 0.6, 0.6),
    'NML': (0.8, 0.8, 0.8),
    'DUP': (0.0, 0.2, 0.9),
    'INV': (0.0, 0.55, 0.1),
    'MIX': (0.45, 0.05, 0.6),
}
"""Complex variant structure track colors by structure type. DEL and NML are fixed, others are tinted by copy number
(:const:`CPX_STRUCT_INTENSITY`)."""

CPX_STRUCT_MAX_LEVEL: int = 4
"""Copy number of the darkest complex variant structure color. Higher copy numbers share it."""

CPX_STRUCT_INTENSITY: dict[int, float] = {
    1: 0.35,
    2: 0.55,
    3: 0.8,
    4: 1.0,
}
"""Tint of complex variant structure colors (DUP, INV, MIX) by copy number, from pale for one copy to the base color in
:const:`CPX_STRUCT_COLOR` for :const:`CPX_STRUCT_MAX_LEVEL` or more copies (see :func:`pav3.fig.util.tint_color`)."""
