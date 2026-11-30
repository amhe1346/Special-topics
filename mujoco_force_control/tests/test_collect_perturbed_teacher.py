import mujoco
import numpy as np
import pytest

from collect_perturbed_teacher import PerturbedTeacher, TEACHER_CONFIG, TipTrackingTeacher
from envs.peg_in_hole import PegInHoleEnv
from integrations.scripted_teacher import ScriptedInsertionTeacher


@pytest.fixture(scope="module")
def env():
    environment = PegInHoleEnv()
    environment.reset(seed=0)
    mujoco.mj_forward(environment.model, environment.data)
    return environment


def _wrapper(env, **kwargs):
    teacher = ScriptedInsertionTeacher(env, **TEACHER_CONFIG)
    defaults = dict(step_m=0.002, start_tick=2, end_tick=6, hold_ticks=2)
    defaults.update(kwargs)
    return teacher, PerturbedTeacher(teacher, 0, **defaults)


def test_disturbance_is_lateral_only(env):
    teacher, policy = _wrapper(env)
    action = policy._disturbance(2)
    delta_q = np.zeros(env.model.nv)
    delta_q[teacher.dof_indices] = action * teacher.action_delta_scale_rad
    hand = np.zeros(3)
    mujoco.mj_jacSite(env.model, env.data, teacher.jac_position, teacher.jac_rotation, teacher.site_id)
    hand = teacher.jac_position @ delta_q
    rotation = teacher.jac_rotation @ delta_q
    assert np.hypot(hand[0], hand[1]) == pytest.approx(0.002, rel=0.1)
    assert abs(hand[2]) < 2e-4
    assert np.linalg.norm(rotation) < 5e-3


def test_disturbance_is_zero_outside_the_window_and_never_applied_when_step_is_zero(env):
    _, policy = _wrapper(env)
    assert not np.any(policy._disturbance(0))
    assert not np.any(policy._disturbance(6))
    _, quiet = _wrapper(env, step_m=0.0)
    assert not np.any(quiet._disturbance(3))


def test_label_is_the_clean_teacher_action_and_executed_differs_in_window(env):
    teacher, policy = _wrapper(env, start_tick=0, end_tick=3, hold_ticks=1)
    reference = ScriptedInsertionTeacher(env, **TEACHER_CONFIG)
    # The reference teacher is stateless across calls only through its own targets, so the first
    # clean action must match what the wrapper recorded for the same state.
    clean = reference.infer({})["actions"][0]
    response = policy.infer({})["actions"]
    assert np.allclose(policy.labels[0], clean, atol=1e-9)
    assert response.shape[1] == 8
    assert not np.allclose(policy.executed[0][:7], policy.labels[0][:7])
    assert policy.executed[0][7] == policy.labels[0][7] == 1.0


def test_tip_tracking_teacher_matches_base_teacher_on_a_clean_start(env):
    base = ScriptedInsertionTeacher(env, **TEACHER_CONFIG)
    tracking = TipTrackingTeacher(env, **TEACHER_CONFIG)
    # With no disturbance the tip is already where the base teacher aims, so the first actions agree
    # to within the small difference between the two lateral error definitions.
    assert np.allclose(base._action()[:7], tracking._action()[:7], atol=2e-3)


def test_rejects_invalid_parameters(env):
    teacher = ScriptedInsertionTeacher(env, **TEACHER_CONFIG)
    with pytest.raises(ValueError):
        PerturbedTeacher(teacher, 0, step_m=-1.0, start_tick=0, end_tick=1, hold_ticks=1)
    with pytest.raises(ValueError):
        PerturbedTeacher(teacher, 0, step_m=0.001, start_tick=5, end_tick=2, hold_ticks=1)
    with pytest.raises(ValueError):
        TipTrackingTeacher(env, hold_threshold_m=0.0, **TEACHER_CONFIG)
