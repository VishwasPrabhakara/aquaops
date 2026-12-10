import numpy as np
import pytest

pytest.importorskip("torch")

from aquaops.models.torch_mlp import TorchMLPRegressor  # noqa: E402


def test_torch_mlp_learns_a_linear_signal_and_is_reproducible() -> None:
    rng = np.random.default_rng(0)
    X = rng.normal(size=(400, 3)).astype(np.float32)
    y = 2 * X[:, 0] - X[:, 1] + 0.05 * rng.normal(size=400)

    first = TorchMLPRegressor(epochs=200, random_state=7).fit(X, y).predict(X)
    second = TorchMLPRegressor(epochs=200, random_state=7).fit(X, y).predict(X)

    assert np.mean(np.abs(first - y)) < 0.3
    np.testing.assert_allclose(first, second, rtol=1e-5)


def test_torch_mlp_handles_a_large_target_offset() -> None:
    rng = np.random.default_rng(1)
    X = rng.normal(size=(400, 2)).astype(np.float32)
    y = 17.0 + 0.5 * X[:, 0]  # like log demand: far from zero

    predictions = TorchMLPRegressor(epochs=150, random_state=3).fit(X, y).predict(X)

    assert np.mean(np.abs(predictions - y)) < 0.1
