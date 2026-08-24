import numpy as np

from perioral_alignment.inference import build_dilated_square_alpha


def test_dilated_square_alpha_is_square_and_soft() -> None:
    alpha = np.zeros((192, 192), dtype=np.float32)
    alpha[80:100, 65:125] = 1.0

    result, box = build_dilated_square_alpha(alpha, dilation_px=8, feather_px=5)

    x, y, width, height = box
    assert width == height == 76
    assert x <= 65 and y <= 80
    assert result.shape == alpha.shape
    assert float(result.max()) > 0.99
    assert 0.0 < float(result[y, x]) < 1.0
    assert float(result[0, 0]) == 0.0


def test_dilated_square_alpha_temporally_smooths_box() -> None:
    alpha = np.zeros((192, 192), dtype=np.float32)
    alpha[80:100, 85:105] = 1.0

    _, box = build_dilated_square_alpha(
        alpha,
        dilation_px=0,
        feather_px=0,
        previous_box=(60, 70, 20, 20),
        temporal_ema=0.5,
    )

    assert box == (72, 75, 20, 20)
