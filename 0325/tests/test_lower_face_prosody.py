import numpy as np

from lower_face_generator.prosody import extract_prosody, resample_feature_sequence


def test_resample_feature_sequence_matches_requested_length() -> None:
    values = np.arange(20, dtype=np.float32).reshape(10, 2)
    output = resample_feature_sequence(values, 17)
    assert output.shape == (17, 2)
    np.testing.assert_allclose(output[0], values[0])
    np.testing.assert_allclose(output[-1], values[-1])


def test_extract_prosody_is_finite_and_normalized() -> None:
    sample_rate = 16000
    time = np.arange(sample_rate, dtype=np.float32) / sample_rate
    waveform = 0.2 * np.sin(2.0 * np.pi * 220.0 * time)
    features, report = extract_prosody(waveform, target_frames=50)
    assert features.shape == (50, 4)
    assert np.isfinite(features).all()
    assert float(np.mean(features[:, 1])) > 0.8
    assert abs(float(np.median(features[features[:, 1] > 0.5, 0]))) < 0.05
    assert report["output_frames"] == 50
