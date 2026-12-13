from vla_audit.conditions import build, episode_seed
from vla_audit.rollout import classify_outcome

T0 = [False] * 10


def hits(**kw):
    h = [None] * 10
    for k, v in kw.items():
        h[int(k[1:])] = v
    return h


def test_instructed_wins_even_if_others_reached():
    assert classify_outcome(hits(t1=50, t8=20), 1, T0) == "instructed"


def test_wrong_task_and_multiple_and_none():
    assert classify_outcome(hits(t8=20), 1, T0) == "task_8"
    assert classify_outcome(hits(t8=20, t4=30), 1, T0) == "multiple"
    assert classify_outcome(hits(), 1, T0) == "none"


def test_empty_instruction():
    assert classify_outcome(hits(t7=10), None, T0) == "task_7"


def test_goal_true_at_t0_ignored():
    t0 = [False] * 10
    t0[8] = True
    assert classify_outcome(hits(t8=1), 1, t0) == "none"


def test_condition_sizes_match_preregistration():
    lang = [f"task {i}" for i in range(10)]
    assert len(build("standard", lang)) == 500
    assert len(build("swap", lang)) == 900
    assert len(build("empty", lang)) == 500
    assert len(build("noise", lang)) == 150


def test_seeds_are_paired_across_conditions():
    lang = [f"task {i}" for i in range(10)]
    std = {(e.init_task, e.init_idx): e.seed for e in build("standard", lang)}
    for e in build("swap", lang):
        assert e.seed == std[(e.init_task, e.init_idx)]
    assert episode_seed(3, 7) != episode_seed(3, 7, noise_id=1)
