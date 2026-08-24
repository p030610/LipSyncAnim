import numpy as np

from lipsync_postprocess.mouth_removal_diagnostic import (
    build_roi_gated_erase_mask,
    keep_components_touching_anchor,
)


def test_roi_gate_removes_parsing_outside_rectangle() -> None:
    parsed = np.zeros((32, 32), dtype=np.float32)
    parsed[12:17, 11:21] = 1.0
    parsed[2:6, 2:6] = 1.0
    gate = np.zeros_like(parsed)
    gate[9:23, 8:24] = 1.0

    gated, erase = build_roi_gated_erase_mask(
        parsed,
        gate,
        close_radius=1,
        erase_dilate=1,
        min_parse_pixels=4,
    )

    assert gated[3, 3] == 0.0
    assert gated[14, 15] == 1.0
    assert erase[3, 3] == 0.0
    assert erase[14, 15] == 1.0
    assert np.all(erase[gate == 0] == 0.0)


def test_empty_parsing_does_not_erase_roi_rectangle() -> None:
    parsed = np.zeros((24, 24), dtype=np.float32)
    gate = np.zeros_like(parsed)
    gate[8:18, 6:19] = 1.0

    gated, erase = build_roi_gated_erase_mask(
        parsed,
        gate,
        close_radius=2,
        erase_dilate=2,
        min_parse_pixels=4,
    )

    assert not np.any(gated)
    assert not np.any(erase)


def test_anchor_filter_removes_separate_nose_false_positive() -> None:
    parsed = np.zeros((40, 40), dtype=np.uint8)
    parsed[24:31, 12:29] = 1
    parsed[14:17, 19:23] = 1
    lip_anchor = np.zeros_like(parsed, dtype=np.float32)
    lip_anchor[23:32, 11:30] = 1.0

    filtered = keep_components_touching_anchor(parsed, lip_anchor, radius=1)

    assert np.any(filtered[24:31, 12:29])
    assert not np.any(filtered[14:17, 19:23])
