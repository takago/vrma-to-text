from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from make_sample import sample
from vrma_to_text.features import convert, features, positions
from vrma_to_text.model import clean, prompt, segments
from vrma_to_text.vrma import _sample, read_motion

WAVE = Path(__file__).resolve().parents[1] / "wave.vrma"


def test_generated(tmp_path):
    path = tmp_path / "test.vrma"
    path.write_bytes(sample())
    x = convert(path)
    assert x.shape == (80, 263)
    assert np.isfinite(x).all()
    np.testing.assert_allclose(convert(WAVE), x, atol=1e-5)
    assert x[:, -4:].min() == 1
    xyz = x[:, 4:67].reshape(-1, 21, 3)
    assert np.ptp(xyz[:, 20, 1]) > 0.4
    assert np.ptp(xyz[:, 19, 1]) < 1e-6
    rot = x[:, 67:193].reshape(-1, 21, 2, 3)
    np.testing.assert_allclose(np.linalg.norm(rot, axis=3), 1, atol=1e-6)
    np.testing.assert_allclose((rot[:, :, 0] * rot[:, :, 1]).sum(2), 0, atol=1e-6)


def test_facing_and_translation():
    p = positions(*read_motion(WAVE))
    p[:, :, 2] += np.arange(len(p))[:, None] * 0.04
    x = features(p)
    np.testing.assert_allclose(x[:, 2], 0.04, atol=1e-7)
    q = Rotation.from_euler("y", 1.25).as_matrix()
    np.testing.assert_allclose(x, features(p @ q.T + [8, 3, -4]), atol=1e-6)


def test_interpolation():
    t = np.arange(2)
    grid = np.array([0, 0.5, 1])
    v = np.array([[0.0], [2.0]])
    np.testing.assert_allclose(_sample(t, v, "STEP", grid, False).ravel(), [0, 0, 2])
    np.testing.assert_allclose(_sample(t, v, "LINEAR", grid, False).ravel(), [0, 1, 2])
    vals = np.array([0.0, 0, 0, 0, 2, 0])[:, None]
    np.testing.assert_allclose(
        _sample(t, vals, "CUBICSPLINE", grid, False).ravel(), [0, 1, 2]
    )
    q = np.array([[0, 0, 0, 1], [0, 0, 0, -1]])
    np.testing.assert_allclose(_sample(t, q, "LINEAR", grid, True)[:, 3], 1)


@pytest.mark.parametrize("size", [1, 4, 195, 196, 197, 395, 12000])
def test_segments(size):
    x = np.arange(size)[:, None]
    rows = list(segments(x))
    assert all(len(y) % 4 == 0 and len(y) <= 196 for _, _, y in rows)
    np.testing.assert_array_equal(np.concatenate([y[: b - a] for a, b, y in rows]), x)


def test_invalid(tmp_path):
    bad = tmp_path / "bad.vrma"
    bad.write_bytes(sample()[:-1])
    with pytest.raises(ValueError):
        convert(bad)
    for x in (np.zeros((2, 264)), np.full((2, 263), np.nan), np.empty((0, 263))):
        np.save(tmp_path / "bad.npy", x)
        with pytest.raises(ValueError):
            convert(tmp_path / "bad.npy")


def test_format():
    assert (
        prompt([4, 1], False) == "Generate text: <Motion Tokens><4><1></Motion Tokens>"
    )
    assert prompt([1], True).startswith("Generate the motion script: ")
    assert clean("intro ### Motion Script ### up <SEP> down", True) == "up\ndown"
    assert clean('"test"', False) == "test"
    with pytest.raises(ValueError):
        clean("", True)
