"""Every constant of the pipeline, in one place.

Three kinds, kept apart on purpose:

* WORLD   properties of the robot and the objects, given by the simulator
          (object shapes in bep.world.objects, gripper range, reachable table area).
* LEARNED quantities measured from data (probe statistics, demonstrated rates,
          descent slopes); they are not set here, only how they are measured.
* ALGORITHM generic hyperparameters of the methods.  Geometric ones are written
  in the objects' own units (see bep.world.relations) or in physical units
  supplied by the robot model.

No constant below names a relation, a mode or a task.
"""
from __future__ import annotations

import numpy as np

from .world.env import GRIPPER_MAX_WIDTH

GRIP_MAX = GRIPPER_MAX_WIDTH
REACH = (0.25, 0.80)
TABLE_RHO = (0.36, 0.68)
TABLE_ANGLE = 0.75
ANGLE_CODE_RANGE = 0.25
AXIS_CODE_RANGE = 0.5

HAND = "hand"
TABLE = "table"
CONTROL_DT, SUBSTEPS = 0.01, 2

PROBE = dict(
    near_frac=0.6,
    near_xy=1.5, near_z=1.8,
    hand_near_frac=0.7,
    hand_near_sd=1.0, hand_near_z=(-0.4, 2.4),
    joint_limit_frac=0.5,
    settle_s=0.4,
    segments=4, segment=0.8,
    joint_motion_min=0.1,
    rest_speed=0.4,
    tilt_margin=0.01,
)


PRIMS = dict(
    min_members=15,
    min_persistence=0.3,
)

EXPLORE = dict(
    eps=0.5,
    novelty=1.2,
    ops=("XY", "EX", "rot", "grip", "rel", "joint", "swap", "dir", "fwd"),
    fwd_commands=4,
    fwd_settle_s=0.3,
    arm_floor=0.04, arm_window=60, arm_prior=(1.0, 4.0),
    realize_cost_s=0.3,
    joint_step=0.25,
    rot_step=0.6,
    precheck_tries=10,
    step0={"XY": 1.2, "EX": 1.6},
    step_bounds=(0.4, 6.0),
    target_rate=(0.35, 0.6),
    step_gain=1.2, window=40, min_window=12,
    goal_hold_s=0.2,
    goal_select_weight=0.1,
    n_goal_seeds=6, directed_top=5,
    robust_trials=4, robust_tilt=0.15, robust_settle_s=0.5,
    chain_p=1.0,
    composed_p=0.5,
    table_p=0.4,
    max_steps=150,
    goal_share=0.33,
    settle_s=0.3,
    knock_factor=3.0,
    stall_s=0.5, stall_rel=0.02,
    inflight_per_worker=2,
    prefilter=0.5,
    revalidate_p=0.1,
    metric_clip=(0.5, 2.0),
    node_cap=500,
    node_budget=1500,
    edges_per_node=8,
)

FIELD = dict(
    rate_quantile=75.0, min_pairs=50,
    kappa_quantile=0.1, kappa_default=1.0,
    tau=0.05, k=16, cap_margin=3.0, min_samples=20,
    unexplored_s=1.5,
)

EXEC = dict(
    phi_weight=10.0, terminal_weight=5.0,
    timeout_s=15.0, hold_s=0.2, watch_s=0.1,
    settle_max_s=1.0,
    recoveries=2,
    stall_s=1.5, stall_rel=0.02,
    hop_mode_penalty=0.05, hop_terminal=3.0,
    hop_stall=3.0,
    hop_join=2.0,
    barrier_weight=0.5,
    barrier_sigma=0.002,
    barrier_tau=0.02,
    grip_switch=0.05,
    arm_stiffness=0.1,
    contact_free=0.1,
    arm_horizon=50,
    arm_replan=10,
    arm_drift=0.005,
    arm_substeps=2,
    arm_rollouts=128,
    goal_reward=0.05,
    keep_min=5,
    # tasks only (bep.brain.solve, never learning): a call whose target relation is made with an extra contact (a
    # learned refinement of it, e.g. the palm on top of a grasped body) counts as made, and the refinement is read
    # as its target until the episode ends or a call's outcome is not what the brain expected
    # (bep.world.relations.RelationSet.absorb)
    inclusion=True,
)

HOG = dict(
    v_max=0.25,
    w_max=1.5,
    grip_s=0.3,
    max_reentries=4,
    horizon=50,
    replan=10,
    drift=0.005,
    substeps=1,
)

TRANSIT = dict(
    tol=0.002,
    clear=0.01,
    step=0.005,
    rot_step=0.05,
    margin=0.15,
    iters=600,
    extend=0.05,
)

PLAY = dict(
    chain_max=8,
    timeout_s=12.0,
    random_frac=0.3,
    scene_p=0.5,
    min_fit=10,
    effect_merge_z=2.5,
    effect_merge_n=8.0,
    effect_backoff=2.0,
    exclusive_min=20,
    exclusive_max=0.02,
    min_move=0.2,
    min_per_prim=20,
    min_per_context=4,
    rare_p=0.7,
    history_cap=1500,
)

MIND = dict(
    weight=dict(dreamed=0.5, relabeled=0.5),
    cap=1500,
    compose_tries=12,
    compose_settle_s=0.5,
    compose_scenes=16,           # scenes each worker composes per sleep (starts, persistence labels)
    dream_states=2,
    dream_fail_share=0.5,
    dream_half_life=1.0,
    dream_alternatives=3,
    scenes_cap=200,
    max_age=3,
)

GOALQ = dict(
    labels_cap=3000,
    min_labels=40,
    folds=5,
    l2=1.0,
    settle_s=0.5,
    directions=3,
    tilts=(0.15, 0.3, 0.45, 0.6),
    pushes=(0.25, 0.5, 1.0, 1.5),
)


BABBLE = dict(
    commands=6,
    down_p=0.75,
    move_len=(0.4, 1.6),
    move_up_bias=10.0,
    move_s=0.4,
    ucb_c=0.5,
    grip_s=0.3,
    settle_s=0.3,
    release_s=0.25, retract=1.2, rest_s=0.4,
    restart_p=0.5,
    dream_p=0.8,
    cell_states=2,
    cells_max=5000,
    cell_clip=3,
    cell_open=(0.5, 1.1),
    schema_p=0.3,
    block=512,
    gate_novelty=0.05,
    gate_min=0.25,
    max_probes=30000,
    min_probes=1024,
)
EVENTS = dict(
    follow_frac=0.5,
    moved=0.25,
    tipped=0.15,
    min_members=15,
    min_context=20,
    min_in_context=5,
    lift=3.0,
    alpha=1e-3,
    precision=0.01,
    keep_frac=0.5,
    jaccard=0.5,
    same_states=0.9,
    constant=0.95,
)

LOOP = dict(
    epoch_s=30.0,
    snapshots=3,
    explore_rounds=20,
    exec_tests=16,
    ends_per_block=16,
    fail_starts=200,
    fail_p=0.35,
)
ARBITER = dict(
    window=2,
    floor=0.08,
    optimism=1.0,
    temperature=0.15,
)

QMAP = dict(
    hidden=128, embed=32,
    ensemble=3,
    steps=900, warm_steps=500,
    batch=1024, lr=2e-3,
    goals=32,
    tau=0.05,
    traj_w=0.5,
    spread_w=0.05,
    threads=12,
    uncertainty=1.0,
    holdout=0.15,
    held_min=60,
    holdout_max=0.4,
    max_samples=60000,
    support_q=0.005,
    rel_c=0.5,                   # the labels' weight 1 / (L + rel_c) (s), normalised: accuracy where the goal is near
    trace_s=1.0, trace_every=5,  # executed calls: their states of the last trace_s before the goal held, every
    trace_w=1.0,                 # trace_every control steps, as upper bounds Phi <= time left (weight trace_w)
    trace_max=20000,             # the latest trace samples per schema
)

SCHEMA = dict(
    min_calls=24,
    split_gain=0.08,
    split_min=8,
    split_perms=50,
    split_alpha=0.05,
    merge_overlap=0.8,
    refit_growth=0.25,
)

BRAIN = dict(
    real_prior=2.0,
    real_weight=5.0,
    max_states=20000,
    h_stop=0.5,
    goal_weight_s=40.0,
    min_p=0.05,
    h_expectile=0.3,
    h_hidden=64, h_steps=500,
    bw_pre=0.9,
    bw_min=10,
    bw_never=0.05,
)

GOAL = dict(
    samples=8,
    jitter=0.1,
    yaw_jitter=0.1,
    joint_jitter=0.05,
    tries=10,
    settle_s=0.3,
    robust=0.75,
    near=0.5,
    seed=0,
)


def progress(done, total, msg: str = "") -> None:
    """One machine-readable progress line (read by bep.learn)."""
    import json
    print("@progress " + json.dumps({"done": done, "total": total, "msg": msg}), flush=True)


def z_scale() -> np.ndarray:
    """Normalisation of the 14-D relational state z: positions, opening and joint values are already in
    object units; the yaw code is divided by its range, the closing-axis code (unit-vector components) by
    AXIS_CODE_RANGE."""
    return np.array([1.0] * 3 + [ANGLE_CODE_RANGE] * 2 + [1.0] * 3 + [AXIS_CODE_RANGE] * 3 + [1.0, 1.0, 1.0])


def table_spot(rng) -> tuple[float, float]:
    r, a = rng.uniform(*TABLE_RHO), rng.uniform(-TABLE_ANGLE, TABLE_ANGLE)
    return float(r * np.cos(a)), float(r * np.sin(a))


def task_seed(*parts: int) -> int:
    """A reproducible per-task seed from integers (workers must not seed from their process id)."""
    return int(np.random.SeedSequence([int(p) for p in parts]).generate_state(1)[0])
