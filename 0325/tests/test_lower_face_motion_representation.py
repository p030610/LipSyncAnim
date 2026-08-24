import numpy as np

from lower_face_generator.geometry import LOWER_FACE_INDICES
from lower_face_generator.motion_representation import (
    FLESH_REGIONAL_LOCAL_INDICES,
    JAW_REGIONAL_LOCAL_INDICES,
    REGIONAL_LOCAL_INDICES,
    fit_geometry_ridge,
    fit_regional_pca,
)


def test_regional_pca_reconstructs_low_rank_motion() -> None:
    rng = np.random.default_rng(325)
    samples = 120
    dimensions = len(REGIONAL_LOCAL_INDICES) * 3
    basis = rng.normal(size=(4, dimensions)).astype(np.float32)
    coefficients = rng.normal(size=(samples, 4)).astype(np.float32)
    values = (coefficients @ basis).reshape(samples, len(REGIONAL_LOCAL_INDICES), 3)
    pca = fit_regional_pca(values, components=4)
    reconstructed = pca.decode(pca.encode(values))
    assert float(np.sqrt(np.mean((values - reconstructed) ** 2))) < 1e-4


def test_geometry_ridge_learns_linear_regional_motion() -> None:
    rng = np.random.default_rng(326)
    geometry = rng.normal(size=(200, 81)).astype(np.float32)
    target_weights = rng.normal(size=(81, len(REGIONAL_LOCAL_INDICES) * 3)).astype(np.float32)
    target = (geometry @ target_weights).reshape(200, len(REGIONAL_LOCAL_INDICES), 3)
    model = fit_geometry_ridge(geometry, target, regularization=1e-5)
    prediction = model.predict(geometry)
    assert float(np.sqrt(np.mean((target - prediction) ** 2))) < 1e-3


def test_regional_contract_excludes_all_explicit_lip_points() -> None:
    assert len(LOWER_FACE_INDICES) == 93
    assert len(REGIONAL_LOCAL_INDICES) == 53
    assert len(JAW_REGIONAL_LOCAL_INDICES) == 21
    assert len(FLESH_REGIONAL_LOCAL_INDICES) == 32
