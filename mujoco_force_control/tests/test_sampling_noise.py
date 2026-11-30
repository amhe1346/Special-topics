import numpy as np
import pytest

from measure_sampling_noise import CHUNK, summarize


def _teacher(frames=6):
    rng = np.random.default_rng(0)
    teacher = np.zeros((frames, CHUNK, 8))
    teacher[..., :7] = rng.normal(0.0, 0.01, (frames, CHUNK, 7))
    return teacher


def test_pure_noise_shrinks_when_samples_are_averaged():
    teacher = _teacher()
    rng = np.random.default_rng(1)
    samples = teacher[:, None] + rng.normal(0.0, 0.01, (6, 8, CHUNK, 8))
    result = summarize(samples, teacher, horizon=8)
    errors = result["error_of_k_sample_average"]
    assert set(errors) == {"1", "2", "4", "8"}
    # Independent zero-mean noise: error falls roughly with sqrt(k).
    assert errors["8"]["chunk_joint_mae"] < 0.5 * errors["1"]["chunk_joint_mae"]
    assert result["samples_identical"] is False
    assert result["sample_scatter_std_mean"] == pytest.approx(0.01, rel=0.15)


def test_constant_bias_is_not_reduced_by_averaging():
    teacher = _teacher()
    samples = np.repeat((teacher + 0.02)[:, None], 4, axis=1)
    result = summarize(samples, teacher, horizon=8)
    errors = result["error_of_k_sample_average"]
    assert errors["1"]["chunk_joint_mae"] == pytest.approx(errors["4"]["chunk_joint_mae"])
    assert errors["4"]["chunk_joint_mae"] > 0.0
    assert result["samples_identical"] is True


def test_window_error_uses_the_executed_horizon_mean():
    teacher = _teacher()
    samples = teacher[:, None].copy()
    # Alternating-sign error cancels over an even window but not step by step.
    samples[:, 0, 0::2, 0] += 0.05
    samples[:, 0, 1::2, 0] -= 0.05
    result = summarize(samples, teacher, horizon=8)
    assert result["error_of_k_sample_average"]["1"]["window_joint_mae"] == pytest.approx(0.0, abs=1e-12)
    assert result["error_of_k_sample_average"]["1"]["chunk_joint_mae"] > 0.0


def test_rejects_bad_shapes():
    teacher = _teacher()
    with pytest.raises(ValueError):
        summarize(teacher, teacher, horizon=8)
    with pytest.raises(ValueError):
        summarize(teacher[:, None], teacher[:, :5], horizon=8)
    with pytest.raises(ValueError):
        summarize(teacher[:, None], teacher, horizon=0)
