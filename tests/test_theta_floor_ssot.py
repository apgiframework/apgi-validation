"""SSOT §8.2 / §10.1: θ_floor = 0 in every canonical model; a positive floor is a prohibited shortcut."""

import pytest

from apgi_core import reference_v12 as ref
from apgi_core.full_model import APGIParameters
from apgi_core.ssot_core import SSoTConfigError, SSoTCoreConfig
from apgi_core.v12 import CanonicalModel


@pytest.mark.parametrize("floor", [0.1, 0.25, 1e-9])
def test_positive_floor_rejected_everywhere(floor):
    with pytest.raises(ValueError, match="10.1"):
        CanonicalModel({"theta_floor": floor})
    with pytest.raises(ValueError, match="10.1"):
        APGIParameters(theta_floor=floor)
    with pytest.raises(SSoTConfigError, match="10.1"):
        SSoTCoreConfig(theta_floor=floor)
    with pytest.raises(ValueError, match="10.1"):
        ref.core_step(ref.core_state(), 0.0, 0.0, {"theta_floor": floor})


def test_zero_floor_is_the_default_and_accepted():
    assert ref.CORE_DEFAULTS["theta_floor"] == ref.THETA_FLOOR == 0.0
    assert APGIParameters().theta_floor == 0.0 and SSoTCoreConfig().theta_floor == 0.0
    model = CanonicalModel({})
    assert model.params["theta_floor"] == 0.0
    state, log = ref.core_step(ref.core_state(), 0.3, -0.2, {"theta_floor": 0.0})
    assert state["theta"] >= 0.0


def test_negative_floor_rejected_by_named_models():
    with pytest.raises(ValueError):
        CanonicalModel({"theta_floor": -0.1})
    with pytest.raises(ValueError):
        APGIParameters(theta_floor=-0.1)
