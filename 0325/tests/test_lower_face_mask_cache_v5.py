from __future__ import annotations

import numpy as np

from lower_face_generator_v2.mask_cache_v5 import (
    MASK_CACHE_V5_BINARY_NAMES,
    decode_mask_chunk_v5,
    encode_mask_chunk_v5,
)


def test_v5_mask_chunk_round_trip() -> None:
    height, width = 13, 19
    frames = []
    for frame in range(3):
        masks = {}
        for index, name in enumerate(MASK_CACHE_V5_BINARY_NAMES):
            value = np.zeros((height, width), dtype=np.float32)
            value[(frame + index) % height, (2 * frame + index) % width] = 1
            masks[name] = value
        masks["alpha_target"] = np.linspace(0, 1, height * width, dtype=np.float32).reshape(height, width)
        frames.append(masks)

    packed, alpha = encode_mask_chunk_v5(frames)
    decoded = decode_mask_chunk_v5(packed, alpha, image_width=width)

    assert packed.shape == (3, len(MASK_CACHE_V5_BINARY_NAMES), height, 3)
    for name in MASK_CACHE_V5_BINARY_NAMES:
        np.testing.assert_array_equal(decoded[name], np.stack([frame[name] for frame in frames]))
    expected_alpha = np.uint8(frames[0]["alpha_target"] * 255.0 + 0.5).astype(np.float32) / 255.0
    np.testing.assert_allclose(decoded["alpha_target"][0], expected_alpha, atol=0, rtol=0)


def test_v5_mask_chunk_rejects_empty_input() -> None:
    try:
        encode_mask_chunk_v5([])
    except ValueError as error:
        assert "empty" in str(error)
    else:
        raise AssertionError("Empty V5 chunks must be rejected")
