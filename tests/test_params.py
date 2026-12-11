"""Tests for configuration defaults (filters, merging, and score models)."""
from __future__ import annotations

from agglovar.align.score import AffineScoreModel
import polars as pl
import pytest

from pav3 import const
from pav3.align.lcmodel import get_model
from pav3.align.lcmodel._lcmodel_null import LCAlignModelNull
from pav3.params import PavParams, get_score_model
from pav3.pipeline import get_override_config
from pav3.workflow.call import get_merge_params


def test_filter_defaults():
    """LC filtering is off and MAPQ filtering is on by default."""
    params = PavParams('asm', {})

    assert params.lc_model == 'none'
    assert isinstance(get_model(params.lc_model), LCAlignModelNull)
    assert params.min_mapq == 20


def test_lc_model_named():
    """The packaged default model is still available by name."""
    assert not isinstance(get_model('default'), LCAlignModelNull)
    assert isinstance(get_model('null'), LCAlignModelNull)


def test_lc_model_unknown_raises():
    """An unknown LC model name is an error, not a silent null model."""
    with pytest.raises(ValueError, match='not found'):
        get_model('no_such_lc_model_name')


def test_min_mapq_config():
    assert PavParams('asm', {'min_mapq': '0'}).min_mapq == 0

    with pytest.raises(ValueError):
        _ = PavParams('asm', {'min_mapq': -1}).min_mapq


def test_merge_params_default():
    """Without an override, merge parameters are the defaults (copies, so callers cannot modify the defaults)."""
    params = get_merge_params('insdel')

    assert params == const.DEFAULT_MERGE_PARAMS['insdel']
    assert params[0] is not const.DEFAULT_MERGE_PARAMS['insdel'][0]
    assert get_merge_params('ins') == get_merge_params('del') == params


def test_merge_params_override():
    """An override replaces the stages for listed variant types only."""
    override = {'insdel': {'ro_min': 0.5}, 'snv': [{'offset_max': 0, 'match_alt': True}]}

    assert get_merge_params('insdel', override) == [{'ro_min': 0.5}]
    assert get_merge_params('snv', override) == [{'offset_max': 0, 'match_alt': True}]
    assert get_merge_params('cpx', override) == const.DEFAULT_MERGE_PARAMS['cpx']


def test_merge_params_config_json():
    """The config parameter accepts a JSON object or a JSON string (assembly table config column)."""
    assert PavParams('asm', {'merge_params': {'inv': {'ro_min': 0.5}}}).merge_params == {'inv': {'ro_min': 0.5}}
    assert PavParams('asm', {'merge_params': '{"inv": {"ro_min": 0.5}}'}).merge_params == {'inv': {'ro_min': 0.5}}
    assert PavParams('asm', {}).merge_params is None

    with pytest.raises(ValueError):
        _ = PavParams('asm', {'merge_params': '[1, 2]'}).merge_params


@pytest.mark.parametrize('override', [{'indel': [{'ro_min': 0.5}]}, {'insdel': []}, {'insdel': [0.5]}])
def test_merge_params_invalid(override):
    with pytest.raises(ValueError):
        get_merge_params('insdel', override)


def test_lg_ref_match_prop():
    """Default comes from the constant, values are limited to [0, 1] (0 disables, 1 requires exact matches)."""
    assert PavParams('asm', {}).lg_ref_match_prop == const.DEFAULT_LG_REF_MATCH_PROP
    assert PavParams('asm', {'lg_ref_match_prop': '0'}).lg_ref_match_prop == 0.0
    assert PavParams('asm', {'lg_ref_match_prop': 1}).lg_ref_match_prop == 1.0

    for val in (-0.1, 1.1):
        with pytest.raises(ValueError):
            _ = PavParams('asm', {'lg_ref_match_prop': val}).lg_ref_match_prop


def test_align_params_default():
    """minimap2 aligns with the "asm20" preset by default, and explicit or named parameters override it."""
    assert PavParams('asm', {}).align_params == '-x asm20'
    assert PavParams('asm', {'align_params': '-x asm5'}).align_params == '-x asm5'
    assert PavParams('asm', {'align_params': 'pav2'}).align_params.startswith('-x asm20 ')


def test_ref_mmi_params():
    """Reference index parameters have defaults, are range-checked, and cannot be set per assembly."""
    params = PavParams(None, {})

    assert params.ref_mmi is None
    assert params.ref_mmi_k == const.DEFAULT_REF_MMI_K
    assert params.ref_mmi_w == const.DEFAULT_REF_MMI_W

    params = PavParams(None, {'ref_mmi': 'ref/hs1.mmi', 'ref_mmi_k': '15', 'ref_mmi_w': 19})
    assert (params.ref_mmi, params.ref_mmi_k, params.ref_mmi_w) == ('ref/hs1.mmi', 15, 19)

    for key, val in (('ref_mmi_k', 0), ('ref_mmi_k', 29), ('ref_mmi_w', 0), ('ref_mmi_w', 256)):
        with pytest.raises(ValueError):
            _ = getattr(PavParams(None, {key: val}), key)

    asm_table = pl.DataFrame({'name': ['asm'], 'config': ['ref_mmi=other.mmi']})

    with pytest.raises(RuntimeError, match='"ref_mmi" applies to all assemblies'):
        PavParams('asm', {}, asm_table)

    with pytest.raises(ValueError, match='"ref_mmi_w" configuration parameter cannot be defined per sample'):
        get_override_config({}, 'asm', pl.DataFrame({'name': ['asm'], 'config': ['ref_mmi_w=5']}))

    # Other parameters may still be set per assembly
    assert PavParams('asm', {}, pl.DataFrame({'name': ['asm'], 'config': ['min_mapq=5']})).min_mapq == 5


def test_align_merge_params():
    """Alignment merging is on by default with defaults from constants, and parameters are range-checked."""
    params = PavParams('asm', {})

    assert params.align_merge is True
    assert params.align_merge_max_gap == const.DEFAULT_ALIGN_MERGE_MAX_GAP
    assert params.align_merge_flank == const.DEFAULT_ALIGN_MERGE_FLANK
    assert params.align_merge_zdrop == const.DEFAULT_ALIGN_MERGE_ZDROP
    assert params.align_merge_zdrop_model == const.DEFAULT_ALIGN_MERGE_ZDROP_MODEL

    assert PavParams('asm', {'align_merge': 'false'}).align_merge is False
    assert PavParams('asm', {'align_merge_zdrop': 0}).align_merge_zdrop == 0.0

    for key, val in (('align_merge_max_gap', -1), ('align_merge_flank', 0), ('align_merge_zdrop', -1.0)):
        with pytest.raises(ValueError):
            _ = getattr(PavParams('asm', {key: val}), key)


def test_score_model_default():
    """The default score model is built from PAV's constants and is used when no model is given."""
    model = get_score_model()

    assert model == get_score_model('') == get_score_model(const.DEFAULT_ALIGN_SCORE_MODEL)
    assert get_score_model(model) is model
    assert PavParams('asm', {}).align_score_model == const.DEFAULT_ALIGN_SCORE_MODEL

    assert model.score_match == const.DEFAULT_ALIGN_SCORE_MATCH
    assert model.score_mismatch == -const.DEFAULT_ALIGN_SCORE_MISMATCH
    assert model.score_affine_gap == tuple(
        (-gap_open, -gap_extend) for gap_open, gap_extend in const.DEFAULT_ALIGN_SCORE_GAP
    )
    assert model.score_template_switch == const.DEFAULT_ALIGN_SCORE_TS[0] * model.gap(const.DEFAULT_ALIGN_SCORE_TS[1])
    assert model.mul_off_variant == const.DEFAULT_ALIGN_SCORE_OFF_VARIANT


def test_score_model_params_complete():
    """The default parameters cover every agglovar score model parameter, so agglovar's defaults never fill one in."""
    # Model attributes are its constructor arguments (the @immutable decorator hides the constructor signature)
    assert set(const.DEFAULT_ALIGN_SCORE_PARAMS) == set(vars(AffineScoreModel()))


def test_score_model_partial_string():
    """Parameters a model string leaves out take PAV's defaults, and the template switch follows the string's gap."""
    model = get_score_model('affine::match=1,mismatch=4,gap=6:2;26:1')
    default_model = get_score_model()

    assert model.score_match == 1.0
    assert model.score_affine_gap == ((-6.0, -2.0), (-26.0, -1.0))
    assert model.score_template_switch == const.DEFAULT_ALIGN_SCORE_TS[0] * model.gap(const.DEFAULT_ALIGN_SCORE_TS[1])
    assert model.mul_off_variant == const.DEFAULT_ALIGN_SCORE_OFF_VARIANT

    assert get_score_model('affine::match=3').score_mismatch == default_model.score_mismatch
    assert get_score_model('affine::match=3').score_affine_gap == default_model.score_affine_gap


def test_score_model_pav_defaults_over_agglovar(monkeypatch):
    """Missing parameters take PAV's defaults, not agglovar's (defaults set here differ from agglovar's)."""
    pav_defaults = {
        'score_match': 3.0,
        'score_mismatch': 7.0,
        'score_affine_gap': ((5.0, 3.0),),
        'score_template_switch': (2.0, 10),
        'mul_off_variant': 4.0,
    }

    expected = AffineScoreModel(**pav_defaults)
    assert expected != AffineScoreModel()

    monkeypatch.setattr(const, 'DEFAULT_ALIGN_SCORE_PARAMS', pav_defaults)

    assert get_score_model() == get_score_model('') == get_score_model('affine::') == expected

    model = get_score_model('affine::match=1')

    assert model.score_match == 1.0
    assert model.score_mismatch == -7.0
    assert model.score_affine_gap == ((-5.0, -3.0),)
    assert model.score_template_switch == 2.0 * model.gap(10)
    assert model.mul_off_variant == 4.0
