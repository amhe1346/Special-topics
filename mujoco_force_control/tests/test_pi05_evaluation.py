import json
import sys

import mujoco
import numpy as np
import pytest

import evaluate_pi05
from collect_scripted_teacher import _set_fixture_tilt
from envs.peg_in_hole import PegInHoleEnv
from integrations.rollout import RolloutConfig


class Renderer:
    def __init__(self, *args, **kwargs):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    def update_scene(self, data, camera):
        pass

    def render(self):
        return np.zeros((224, 224, 3), dtype=np.uint8)


class Policy:
    metadata = {"checkpoint": "mock"}

    def infer(self, observation):
        actions = np.zeros((15, 8))
        actions[:, 7] = 1
        return {"actions": actions}


def source_manifest(tmp_path):
    source = {
        "schema": "stage-c-oracle-v2",
        "status": "complete",
        "splits": {"train": [0], "validation": [100, 101], "test": [200]},
        "randomization": {
            "lateral_offset_range_m": [-0.00005, 0.00005],
            "fixture_tilt_xy_range_deg": [-0.03, 0.03],
        },
    }
    path = tmp_path / "source.json"
    path.write_text(json.dumps(source))
    return path


def test_evaluation_matches_oracle_randomization_and_records_outcomes(tmp_path, monkeypatch):
    monkeypatch.setattr(evaluate_pi05.mujoco, "Renderer", Renderer)
    config = RolloutConfig(timeout_s=0.1, no_contact=False, open_loop_horizon=1)
    report = evaluate_pi05.evaluate(Policy(), source_manifest(tmp_path), tmp_path / "run", config=config)
    assert report["status"] == "complete"
    assert report["seeds"] == [100, 101]
    assert report["summary"]["trials"] == 2
    assert report["summary"]["successes"] == 0
    assert report["summary"]["outcomes"] == {"timeout": 2}
    assert report["warmup"]["inference_wall_s"] >= 0
    for trial in report["trials"]:
        env = PegInHoleEnv()
        env.reset(seed=trial["seed"], lateral_range=0.00005)
        _set_fixture_tilt(env, trial["seed"], 0.03)
        np.testing.assert_array_equal(trial["fixture_position"], env.data.mocap_pos[env.fixture_mocap_id])
        np.testing.assert_array_equal(trial["fixture_quaternion"], env.data.mocap_quat[env.fixture_mocap_id])
        assert trial["result"]["inference_timing"]["calls"] > 0
        force = trial["result"]["force_summary"]
        assert force["sample_count"] == trial["result"]["steps"]
        assert 0 <= force["mean_n"] <= force["peak_n"]
        assert 0 <= force["time_above_reference_s"] <= trial["result"]["sim_time_s"] + 1e-9
    saved = json.loads((tmp_path / "run/report.json").read_text())
    assert saved == report


def test_repeated_evaluation_preserves_fixture_conditions(tmp_path, monkeypatch):
    monkeypatch.setattr(evaluate_pi05.mujoco, "Renderer", Renderer)
    config = RolloutConfig(timeout_s=0.1, no_contact=False, open_loop_horizon=1)
    report = evaluate_pi05.evaluate(
        Policy(), source_manifest(tmp_path), tmp_path / "run", config=config, repeats=2,
    )
    assert [(t["repeat"], t["seed"]) for t in report["trials"]] == [
        (0, 100), (0, 101), (1, 100), (1, 101),
    ]
    assert report["trials"][0]["fixture_position"] == report["trials"][2]["fixture_position"]
    assert report["trials"][0]["fixture_quaternion"] == report["trials"][2]["fixture_quaternion"]
    assert report["summary"]["per_seed"][0]["outcomes"] == ["timeout", "timeout"]
    assert len(report["summary"]["per_seed"][0]["peak_forces_n"]) == 2


def test_trajectory_records_initial_and_all_scored_steps_without_changing_rollout(tmp_path, monkeypatch):
    monkeypatch.setattr(evaluate_pi05.mujoco, "Renderer", Renderer)
    source = source_manifest(tmp_path)
    config = RolloutConfig(timeout_s=0.1, no_contact=False, open_loop_horizon=1)
    plain = evaluate_pi05.evaluate(Policy(), source, tmp_path / "plain", config=config, warmup=False)
    recorded = evaluate_pi05.evaluate(
        Policy(), source, tmp_path / "recorded", config=config, warmup=False,
        record_trajectories=True,
    )
    assert recorded["record_trajectories"] is True
    for ordinary, trial in zip(plain["trials"], recorded["trials"]):
        assert trial["result"]["reason"] == ordinary["result"]["reason"]
        assert trial["lateral_error_m"] == pytest.approx(ordinary["lateral_error_m"], abs=1e-12)
        assert trial["result"]["peak_force_n"] == pytest.approx(ordinary["result"]["peak_force_n"], abs=1e-12)
        assert trial["trajectory_samples"] == trial["result"]["steps"] + 1
        with np.load(tmp_path / "recorded" / trial["trajectory_file"], allow_pickle=False) as trace:
            assert len(trace["time_s"]) == trial["trajectory_samples"]
            assert np.allclose(np.diff(trace["time_s"]), 0.002)
            assert trace["peg_hand_displacement_m"][0] == 0
            assert trace["no_finger_contact_s"][0] == 0
            assert trace["finger_contact"][0]
            assert trace["lateral_error_m"][-1] == pytest.approx(trial["lateral_error_m"])
            assert trace["depth_m"][-1] == pytest.approx(trial["result"]["depth_m"])
            restored = PegInHoleEnv()
            spec = mujoco.mjtState.mjSTATE_INTEGRATION
            assert trace["integration_state"].shape == (
                trial["trajectory_samples"], mujoco.mj_stateSize(restored.model, spec),
            )
            for index in (0, len(trace["time_s"]) // 2, -1):
                mujoco.mj_setState(restored.model, restored.data, trace["integration_state"][index], spec)
                mujoco.mj_forward(restored.model, restored.data)
                assert restored.data.time == pytest.approx(trace["time_s"][index])
                np.testing.assert_allclose(restored.data.site_xpos[restored.peg_tip_id],
                                           trace["peg_tip_world_m"][index], atol=1e-12)
                np.testing.assert_allclose(restored.data.site_xpos[restored.hole_site_id],
                                           trace["hole_entrance_world_m"][index], atol=1e-12)
                np.testing.assert_allclose(restored.data.xpos[restored.hand_id],
                                           trace["hand_position_world_m"][index], atol=1e-12)
                assert restored.measure_geometry().lateral_error == pytest.approx(
                    trace["lateral_error_m"][index], abs=1e-12,
                )
    assert recorded["trajectory_state_spec"] == "mjSTATE_INTEGRATION"


def test_initial_release_still_records_settled_state(tmp_path, monkeypatch):
    monkeypatch.setattr(evaluate_pi05.mujoco, "Renderer", Renderer)

    class Release(Policy):
        def infer(self, observation):
            return {"actions": np.zeros((15, 8))}

    report = evaluate_pi05.evaluate(
        Release(), source_manifest(tmp_path), tmp_path / "run",
        warmup=False, record_trajectories=True,
    )
    for trial in report["trials"]:
        assert trial["result"]["reason"] == "release_requested"
        assert trial["result"]["steps"] == 0
        with np.load(tmp_path / "run" / trial["trajectory_file"], allow_pickle=False) as trace:
            assert len(trace["time_s"]) == 1
            assert trace["depth_m"][0] == pytest.approx(trial["result"]["depth_m"])
            env = PegInHoleEnv()
            mujoco.mj_setState(env.model, env.data, trace["integration_state"][0],
                               mujoco.mjtState.mjSTATE_INTEGRATION)
            mujoco.mj_forward(env.model, env.data)
            assert env.measure_geometry().depth == pytest.approx(trace["depth_m"][0])


def test_trajectory_tracks_both_drop_indicators(tmp_path, monkeypatch):
    env = PegInHoleEnv()
    recorder = evaluate_pi05.TrajectoryRecorder(env)
    recorder.on_observation(evaluate_pi05.capture_observation(env, Renderer(), prompt=evaluate_pi05.PROMPT))
    monkeypatch.setattr(recorder.episode, "_touching_finger", lambda: False)
    env.data.qpos[env.peg_qpos_address] += 0.021
    evaluate_pi05.mujoco.mj_forward(env.model, env.data)
    for _ in range(50):
        recorder.on_step(env)
    recorder.save(tmp_path / "trace.npz")
    with np.load(tmp_path / "trace.npz", allow_pickle=False) as trace:
        assert trace["peg_hand_displacement_m"][-1] > 0.02
        assert not trace["finger_contact"][-1]
        assert trace["no_finger_contact_s"][-1] == pytest.approx(0.1)


def test_trajectory_captures_finger_contact_drop(tmp_path, monkeypatch):
    monkeypatch.setattr(evaluate_pi05.mujoco, "Renderer", Renderer)
    original = evaluate_pi05.PegEpisode._touching_finger
    monkeypatch.setattr(
        evaluate_pi05.PegEpisode, "_touching_finger",
        lambda episode: original(episode) if episode.env.data.time < 0.55 else False,
    )
    report = evaluate_pi05.evaluate(
        Policy(), source_manifest(tmp_path), tmp_path / "run",
        config=RolloutConfig(timeout_s=0.3, no_contact=False),
        warmup=False, record_trajectories=True,
    )
    for trial in report["trials"]:
        assert trial["result"]["reason"] == "dropped_peg"
        with np.load(tmp_path / "run" / trial["trajectory_file"], allow_pickle=False) as trace:
            assert trace["no_finger_contact_s"][-1] == pytest.approx(0.1)
            assert trace["peg_hand_displacement_m"][-1] < 0.02


def test_evaluation_records_errors_and_refuses_to_overwrite(tmp_path, monkeypatch):
    monkeypatch.setattr(evaluate_pi05.mujoco, "Renderer", Renderer)

    class Broken(Policy):
        def infer(self, observation):
            raise RuntimeError("model unavailable")

    source = source_manifest(tmp_path)
    output = tmp_path / "run"
    with pytest.raises(RuntimeError, match="model unavailable"):
        evaluate_pi05.evaluate(Broken(), source, output)
    report = json.loads((output / "report.json").read_text())
    assert report["status"] == "error"
    assert report["error"]["message"] == "model unavailable"
    with pytest.raises(FileExistsError):
        evaluate_pi05.evaluate(Policy(), source, output)


def test_evaluation_rejects_overlapping_seeds(tmp_path):
    source = source_manifest(tmp_path)
    manifest = json.loads(source.read_text())
    manifest["splits"]["test"] = [100]
    source.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="disjoint"):
        evaluate_pi05.evaluate(Policy(), source, tmp_path / "run")
    assert not (tmp_path / "run").exists()


@pytest.mark.parametrize(("horizon_args", "expected"), [([], 8), (["--open-loop-horizon", "1"], 1)])
def test_evaluation_cli_uses_requested_horizon(tmp_path, monkeypatch, horizon_args, expected):
    class Client(Policy):
        metadata = {"evaluation_server": "stage-c-policy-server-v1"}

        def __init__(self, port, response_timeout):
            self.response_timeout = response_timeout

        def close(self):
            pass

    horizons = []

    def rollout(env, renderer, policy, config, *, prompt):
        horizons.append(config.open_loop_horizon)
        return {"reason": "timeout", "peak_force_n": 0.0}

    monkeypatch.setattr(evaluate_pi05, "LocalOpenPiPolicy", Client)
    monkeypatch.setattr(evaluate_pi05.mujoco, "Renderer", Renderer)
    monkeypatch.setattr(evaluate_pi05, "run_rollout", rollout)
    output = tmp_path / "run"
    monkeypatch.setattr(sys, "argv", [
        "evaluate_pi05.py", "--source-manifest", str(source_manifest(tmp_path)),
        "--output", str(output), *horizon_args,
    ])
    evaluate_pi05.main()

    report = json.loads((output / "report.json").read_text())
    assert report["status"] == "complete"
    assert report["rollout_config"]["open_loop_horizon"] == expected
    assert horizons == [expected, expected]
    assert report["rollout_config"]["timeout_s"] == 12.0
    assert report["rollout_config"]["no_contact"] is False


def test_evaluation_cli_passes_recording_option(tmp_path, monkeypatch):
    class Client:
        metadata = {"evaluation_server": "stage-c-policy-server-v1"}

        def __init__(self, port, response_timeout):
            pass

        def close(self):
            pass

    def evaluate(*args, **kwargs):
        assert kwargs["record_trajectories"] is True
        return {"summary": {}}

    monkeypatch.setattr(evaluate_pi05, "LocalOpenPiPolicy", Client)
    monkeypatch.setattr(evaluate_pi05, "evaluate", evaluate)
    monkeypatch.setattr(sys, "argv", ["evaluate_pi05.py", "--output", str(tmp_path / "run"),
                                      "--record-trajectories"])
    evaluate_pi05.main()


@pytest.mark.parametrize("horizon", ["0", "16"])
def test_evaluation_cli_rejects_invalid_horizon_before_connecting(monkeypatch, horizon):
    def unexpected_connection(*args, **kwargs):
        pytest.fail("invalid horizon must not connect to a server")

    monkeypatch.setattr(evaluate_pi05, "LocalOpenPiPolicy", unexpected_connection)
    monkeypatch.setattr(sys, "argv", ["evaluate_pi05.py", "--output", "unused", "--open-loop-horizon", horizon])
    with pytest.raises(SystemExit) as error:
        evaluate_pi05.main()
    assert error.value.code == 2


def test_finetuned_horizon_adapter_checks_and_truncates_actions():
    pytest.importorskip("openpi")
    from run_openpi_local_server import HorizonAdapter

    class FineTuned:
        def __init__(self, actions):
            self.actions = actions

        def infer(self, observation):
            return {"actions": self.actions, "other": 1}

    actions = np.arange(16 * 8).reshape(16, 8)
    result = HorizonAdapter(FineTuned(actions)).infer({})
    np.testing.assert_array_equal(result["actions"], actions[:15])
    assert result["other"] == 1
    with pytest.raises(ValueError, match=r"\(16, 8\)"):
        HorizonAdapter(FineTuned(np.zeros((15, 8)))).infer({})
    invalid = actions.astype(float)
    invalid[-1, -1] = np.nan
    with pytest.raises(ValueError, match=r"\(16, 8\)"):
        HorizonAdapter(FineTuned(invalid)).infer({})


FAST_DIRECTION = np.array([0.8, 0.4, 0.2, 0.0, -0.2, -0.4, -0.8])


class FastPolicy:
    metadata = {"checkpoint": "mock"}

    def infer(self, observation):
        actions = np.zeros((15, 8))
        actions[:, :7] = FAST_DIRECTION
        actions[:, 7] = 1
        return {"actions": actions}


def first_executed_velocity(tmp_path, monkeypatch, mode):
    monkeypatch.setattr(evaluate_pi05.mujoco, "Renderer", Renderer)
    config = RolloutConfig(timeout_s=0.1, no_contact=False, open_loop_horizon=1,
                           max_joint_speed_rad_s=0.035, speed_limit_mode=mode)
    report = evaluate_pi05.evaluate(FastPolicy(), source_manifest(tmp_path), tmp_path / "run", config=config)
    assert report["rollout_config"]["speed_limit_mode"] == mode
    decision = report["trials"][0]["result"]["decisions"][0]
    return np.array(decision["executed_actions"][0]["normalized_velocity"])


def test_scale_mode_limits_speed_and_preserves_direction(tmp_path, monkeypatch):
    executed = first_executed_velocity(tmp_path, monkeypatch, "scale")
    limit = 0.035 / 15 / 0.2
    assert np.max(np.abs(executed)) == pytest.approx(limit, rel=1e-6)
    np.testing.assert_allclose(executed, FAST_DIRECTION * limit / 0.8, atol=1e-9)


def test_clip_mode_limits_each_joint_separately(tmp_path, monkeypatch):
    executed = first_executed_velocity(tmp_path, monkeypatch, "clip")
    limit = 0.035 / 15 / 0.2
    np.testing.assert_allclose(executed, np.clip(FAST_DIRECTION, -limit, limit), atol=1e-9)


def test_rollout_config_rejects_unknown_speed_limit_mode():
    with pytest.raises(ValueError, match="speed_limit_mode"):
        RolloutConfig(speed_limit_mode="other")


def test_evaluation_cli_passes_speed_options(tmp_path, monkeypatch):
    class Client:
        metadata = {"evaluation_server": "stage-c-policy-server-v1"}

        def __init__(self, port, response_timeout):
            pass

        def close(self):
            pass

    seen = {}

    def evaluate(*args, **kwargs):
        seen["config"] = kwargs["config"]
        return {"summary": {}}

    monkeypatch.setattr(evaluate_pi05, "LocalOpenPiPolicy", Client)
    monkeypatch.setattr(evaluate_pi05, "evaluate", evaluate)
    monkeypatch.setattr(sys, "argv", ["evaluate_pi05.py", "--output", str(tmp_path / "run"),
                                      "--max-joint-speed-rad-s", "0.05", "--speed-limit-mode", "scale"])
    evaluate_pi05.main()
    assert seen["config"].max_joint_speed_rad_s == 0.05
    assert seen["config"].speed_limit_mode == "scale"
