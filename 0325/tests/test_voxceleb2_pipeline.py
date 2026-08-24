from pathlib import Path

import numpy as np

from voxceleb2_pipeline.prepare import (
    aspect_preserving_roi_affine,
    parse_track,
)


def test_parse_track(tmp_path: Path) -> None:
    path = tmp_path / "track.txt"
    path.write_text(
        "Identity: id00001\n"
        "ASD Conf: 4.5\n"
        "\n"
        "FRAME X Y W H\n"
        "000010 0.1 0.2 0.3 0.4\n"
        "000011 0.2 0.3 0.4 0.5\n",
        encoding="utf-8",
    )
    result = parse_track(path)
    assert result["identity"] == "id00001"
    assert result["asd_conf"] == "4.5"
    assert len(result["frames"]) == 2
    assert result["frames"][0][0] == 10


def test_aspect_preserving_roi_affine() -> None:
    box = np.asarray([10.0, 20.0, 100.0, 50.0], dtype=np.float32)
    affine = aspect_preserving_roi_affine(box, roi_size=192, padding=2)
    corners = np.asarray([[10.0, 20.0], [110.0, 70.0]], dtype=np.float32)
    transformed = corners @ affine[:, :2].T + affine[:, 2]
    size = transformed[1] - transformed[0]
    assert np.isclose(size[0] / size[1], 2.0)
    assert np.isclose(size[0], 188.0)
    assert np.isclose(transformed[:, 0].mean(), 96.0)
    assert np.isclose(transformed[:, 1].mean(), 96.0)
