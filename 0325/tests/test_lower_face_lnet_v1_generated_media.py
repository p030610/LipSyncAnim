from __future__ import annotations

import numpy as np

from lower_face_generator_v2.generated_media_lnet_v1 import neutral_generated_rgb


def test_generated_only_surface_is_raw_pre_alpha_on_neutral_context() -> None:
    # Given
    completed = np.full((3, 4, 4), 0.8, dtype=np.float32)
    edit = np.zeros((1, 4, 4), dtype=np.float32)
    edit[:, 1:3, 1:3] = 1
    alpha = edit * 0.25

    # When
    generated = neutral_generated_rgb(completed, edit)

    # Then
    assert np.all(generated[:, 1:3, 1:3] == 0.8)
    assert np.all(generated[:, 0, 0] == 0.5)
    assert not np.array_equal(generated, completed * alpha)
