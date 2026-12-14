import os
from pathlib import Path

import pytest

from vrma_to_text.features import convert
from vrma_to_text.model import Captioner
from vrma_to_text.weights import ensure


@pytest.mark.parametrize("mode", ["m2t", "m2dt"])
def test_real_models(mode):
    if not os.environ.get("TEST_MODELS"):
        pytest.skip("set TEST_MODELS to the local model folder")
    folder = Path(os.environ["TEST_MODELS"])
    ensure(folder, mode, check=True)
    engine = Captioner(folder, mode == "m2dt", "cpu")
    x = convert(Path(__file__).resolve().parents[1] / "wave.vrma")
    (row,) = engine.run(x)
    assert row["tokens"] == [
        349,
        304,
        139,
        138,
        139,
        231,
        366,
        139,
        231,
        231,
        464,
        231,
        231,
        139,
        231,
        231,
        139,
        366,
        349,
        312,
    ]
    assert row["text"] and not row["truncated"]
    if mode == "m2t":
        assert "right" in row["text"] and "wav" in row["text"]
