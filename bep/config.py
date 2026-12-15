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

import os

import numpy as np

from .world.env import GRIPPER_MAX_WIDTH

# ------------------------------------------------------------------ WORLD
GRIP_MAX = GRIPPER_MAX_WIDTH         # finger opening range (m)
REACH = (0.25, 0.80)                 # radial reach of the arm on the table (m)
TABLE_RHO = (0.36, 0.68)             # comfortable radial band for placing objects (m)
TABLE_ANGLE = 0.75                   # half-angle of the table area in front of the robot (rad)
ANGLE_CODE_RANGE = 0.25              # |angle code| <= 1/4 (see relations.sym_code)
AXIS_CODE_RANGE = 0.5                # closing-axis code: a 0.5 change (~30 degrees) counts as one object unit

HAND = "hand"            # name of the robot hand in relation instances (never a body name)
TABLE = "table"          # name of the table in relation instances (never a body name): (r, X, TABLE) holds when the
                         # object-object relation r holds between X and the table spot under it (bep.world.graph)
CONTROL_DT, SUBSTEPS = 0.01, 2       # 100 Hz control, 2 physics steps each (bep.motor.mppi.MPPIConfig defaults)

# ------------------------------------------------------------------ ALGORITHM: babble (probe -> relations)
# Relative positions in object units: X relative to Y in (Y extent + X radius, sum of half heights),
# the hand relative to X in X's half extents.
PROBE = dict(
    near_frac=0.6,                   # fraction of probes with X close to Y (contact-rich sampling)
    near_xy=1.5, near_z=1.8,
    # otherwise X stands apart from Y, but never farther than one probe sweep (segments x segment) beyond
    # contact, and the hand starts within one sweep of X: every probe can make contact
    hand_near_frac=0.7,
    hand_near_sd=1.0, hand_near_z=(-0.4, 2.4),
    part_frac=0.5,                   # with fixtures: fraction of probes whose X is a moving part
    joint_limit_frac=0.5,            # fraction of moving parts started at an end of their joint range
    settle_s=0.4,
    segments=4, segment=0.8,         # one probe sweep: segments x segment lengths of the subject
    joint_motion_min=0.1,           # minimum movement as a share of joint range
    rest_speed=0.4,                  # characteristic lengths per second below which the body is at rest
    tilt_margin=0.01,                # tolerance in the tilt measure (1 - cos) beyond observed members
)


# ------------------------------------------------------------------ ALGORITHM: which relations get a primitive
PRIMS = dict(
    min_members=15,                  # object-object relations need this much probe support (contact-face patterns at
                                     # rest are discrete, not noisy clusters: the events' own minimum, EVENTS)
    min_persistence=0.3,             # hand-object relations must persist while the hand moves X: share of babble's
                                     # moves, from states where the relation holds, after which it still holds and X changed
)

# ------------------------------------------------------------------ ALGORITHM: reverse Go-Explore
EXPLORE = dict(
    eps=0.5,                         # epsilon-ball radius in the normalised metric (object units)
    novelty=1.2,                     # candidate is redundant within novelty * eps of a solved node
    # proposal arms: the backward operators, plus "dir" (step the solved node closest to a start state toward
    # it).  Arms are chosen by a bandit on their yield: new solved nodes per simulated second (+ realisation
    # cost), with a floor so that every arm keeps being tried.
    ops=("XY", "EX", "rot", "grip", "rel", "joint", "swap", "dir", "fwd"),
    fwd_commands=4,                  # forward arm: babble commands from a start state (the scene settles after each)
    fwd_settle_s=0.3,                # ... for this long
    arm_floor=0.04, arm_window=60, arm_prior=(1.0, 4.0),   # floor probability; recent tests per arm; prior
                                     # (successes, cost in seconds) of every arm
    realize_cost_s=0.3,              # charged per test for the Hand-of-God realisation (seconds of simulation)
    joint_step=0.25,                 # joint operator: step in normalised joint units
    rot_step=0.6,                    # rot operator: rotation of the hand (rad, per axis); directed: max turn
    precheck_tries=10,               # resample a proposal until the Hand of God's geometric checks pass
    step0={"XY": 1.2, "EX": 1.6},    # steps measured in characteristic lengths of the active roles
    step_bounds=(0.4, 6.0),
    target_rate=(0.35, 0.6),         # adapt steps to keep validation success in this band
    step_gain=1.2, window=40, min_window=12,
    goal_hold_s=0.2,                 # goal must hold this long
    goal_select_weight=0.1,          # goal nodes need little expansion
    n_goal_seeds=6, directed_top=5,
    # a goal state is kept only if it stays: gravity tilted by robust_tilt (rad) toward robust_trials directions
    # (the table tilted a little), the scene left to settle with the commands held; the goal must still hold
    # with what the hand leaves alone at rest in every trial (a body balanced near an edge tips over; bodies
    # resting flat or side by side, and a firm grip, stay)
    robust_trials=4, robust_tilt=0.15, robust_settle_s=0.5,
    chain_p=1.0,                     # a chained primitive starts where the earlier ones end (composition)
    composed_p=0.25,                 # ... or (before that) from one of the dream's states (its composed scenes, the
                                     # starts it replayed: bep.brain.mind), its bodies in random roles
    table_goal=True,                 # object-object relations that can hold with the table are also explored with the
    table_p=0.4,                     # table as Y, from X resting on another body (a share table_p of the starts)
    max_steps=150,                   # control steps of one forward validation (a hop, or a replayed command)
    goal_share=0.33,                 # new goal states are added only while goals are < this share of the rest
    settle_s=0.3,
    knock_factor=3.0,                # Y counts as knocked over beyond this multiple of the resting tilt
    stall_s=0.5, stall_rel=0.02,     # abort a validation whose distance to its target has not improved by
                                     # stall_rel for stall_s seconds
    inflight_per_worker=2,           # asynchronous queue depth (candidates in flight per worker)
    prefilter=0.5,                   # skip a proposal whose predicted state lies within prefilter * novelty * eps
                                     # of a solved node (checked before simulating)
    revalidate_p=0.1,                # share of tests that re-run a validated edge: edges keep a success count
                                     # and Dijkstra prices them by expected time c / p
    metric_clip=(0.5, 2.0),          # learned metric: per mode, the fixed weights times the field's relative
                                     # rates, clipped to this range (eps keeps its meaning)
    node_cap=500,                    # beyond this many nodes, a new node must lie farther from the solved nodes of its
                                     # mode, by sqrt(nodes / node_cap) (0: no cap)
    node_budget=1500,                # most nodes a schema's graph keeps: beyond it, after each explore block, the most
                                     # redundant nodes no shortest path runs through are removed (0: no budget)
    edges_per_node=8,                # most outgoing edges a node keeps (the cheapest to the goal; 0: no cap)
)

# ------------------------------------------------------------------ ALGORITHM: field Phi
FIELD = dict(
    rate_quantile=75.0, min_pairs=50,
    kappa_quantile=0.5, kappa_default=1.0,   # slope of Phi off the samples: the median demonstrated descent
    tau=0.05, k=16, cap_margin=3.0, min_samples=20,
    compact=True,          # prune samples the envelope already predicts (within the soft-min's resolution tau ln k)
    unexplored_s=1.5,      # a mode without samples of its own: pooled estimate + this (seconds), so the
                           # controller never prefers an unexplored mode (e.g. dropping a carried body)
    metric="exploration",  # Phi's distances: "exploration" (the learned, clipped metric) or "rate" (1 / rates)
)
FIELD_LEARN = dict(        # the field exploration builds for itself (stop rule, executor tests)
    kappa_quantile=0.1, compact=True, metric="rate",
)

# ------------------------------------------------------------------ ALGORITHM: primitive execution (Spike-MPPI cost)
EXEC = dict(
    phi_weight=10.0, terminal_weight=5.0,     # same cost shape as the baseline field cost
    side_effect_weight=1.0,                   # weight of every "leave the rest of the world alone" term
    timeout_s=15.0, hold_s=0.2, watch_s=0.1,     # done once the goal held 0.2 s (still controlled: a confirmation, not a wait)
                                     # (persistence: a watched relation is broken once it stayed broken hold_s, and
                                     # after a call the graph is read once it stayed the same hold_s ...)
    settle_max_s=1.0,                # ... or after this long at most (the commands held while the world settles)
    recoveries=2,                    # floating hand: re-entries into the primitive's graph after a stall
    stall_s=1.5, stall_rel=0.02,     # abort a call whose field value has not improved for stall_s seconds
    roadmap=True,                    # execute by hops along the validated graph (else: descend the field)
    hop_mode_penalty=0.05, hop_terminal=3.0,   # the hop cost = exploration's validation cost (LocalTargetCost)
    hop_stall=3.0,                   # a hop not completed within hop_stall x (typical edge time + 0.5 s) stalls
    hop_join=2.0,                    # farther than this many typical hops from the graph: descend the field
    barrier_weight=0.5,              # the barrier at contact, per pair and control step, in units of Phi's largest term
                                     # spread over the horizon (PrimitiveCost.phi_max / H: a pair touching throughout
                                     # costs half as much as being as far from the goal as the field can express)
    barrier_sigma=0.002,             # the barrier: barrier_weight * exp(-distance / sigma) per pair and step, from the
                                     # signed distance of the pair (contact: the full weight). Small: a grasp next to a
                                     # support, or a placement on the target, has the fingers ~1 cm from it (0.005 with
                                     # barrier_tau 0.1 made that cost as much as the goal reward: suspected cause of
                                     # releases from high)
    barrier_sigma_table=0.002,       # the table's barrier: barrier_weight * exp(-height / sigma) per part of the moving
                                     # body and step, its height above the table (short: grasps go near the table)
    barrier_tau=0.02,                # the barrier's range in time: per pair, sigma = max(barrier_sigma, closing speed x
                                     # barrier_tau) (a time to contact of 2 control steps of 10 ms costs like the
                                     # distance barrier_sigma: slow approaches may come close, a fast one pays from
                                     # farther); and a barrier pair coming into contact during a rollout
                                     # costs once as much as Phi at the field's cap over the whole rollout
    grip_switch=0.05,                # each gripper change in a sampled schedule that earns no goal reward costs this
                                     # share of Phi's largest term (PrimitiveCost.phi_max; costs without it:
                                     # HOG['grip_switch_cost']); a schedule the goal reward is given in switches freely
    arm_stiffness=0.1,               # the arm's joint servos: stiffness x this, damping x its square root (same damping
                                     # ratio; gravity is compensated by the model): a compliant joint impedance, so a
                                     # target inside a body or the table presses ~10x less (bep.world.env.soften_arm)
    contact_free=0.1,                # the hand may touch a call's target (no barrier between them) when at least this
                                     # share of the schema's solved nodes (and EXEC['keep_min'] of them) show it
    side_effects=False,              # task execution: Y's tilt and speed, kept relations, leave-alone
    arm_horizon=50,                  # the arm's Spike-MPPI horizon in tasks (control steps; the floating hand's: HOG)
    arm_replan=10,                   # the arm's Spike-MPPI updates at most this many control steps apart (between them it
                                     # follows its plan) ...
    arm_drift=0.005,                 # ... and as soon as the pinch point or a body is this far (m) from what the plan
                                     # predicted (bep.motor.mppi.PlanWatch)
    arm_substeps=1,                  # the arm's rollouts: physics steps per 10 ms control step (the real simulation: 2)
    arm_rollouts=128,                # the arm's Spike-MPPI rollouts per control step in tasks: with 32 only a few carry
                                     # weight and the averaged command mostly cancels (transport ~0.06 m/s; 128: ~0.18 m/s)
    goal_reward=0.2,                 # the goal reward, in units of Phi's largest term (PrimitiveCost.phi_max), times
                                     # the share of rollout steps in the primitive's goal state, at rest (0.2: the
                                     # former 20 at r0's cap; 0.1 and 0 did not change the drops from high); below,
                                     # values of the former absolute scale
                                     # (50 made letting go above the goal pay: tested 50 / 20 / 10, 20 keeps grasps closing)
    # the task cost's terms (environment variable BEP_COST_TERMS, comma-separated; "full": the full cost above),
    # by default phi, goal and barrier, of: phi (the schema's Phi at the rollout's last state, as the field or map gives it: no
    # blending across mode edges, no ensemble spread or out-of-range penalty), goal (goal_reward), keep (every
    # relation holding at the call's start costs while broken, until the goal holds, except those the schema's
    # validated paths break before reaching the goal: bep.motor.costs.free_patterns), barrier (bodies), table
    # (the table's barrier)
    cost_terms=(None if os.environ.get("BEP_COST_TERMS") == "full" else
                tuple(t for t in (os.environ.get("BEP_COST_TERMS") or "phi,goal,barrier").split(",") if t)),
    keep_free=0.5,                   # keep: a relation pattern is free when at least this share of the solved nodes it
    keep_min=5,                      # holds in (and at least this many) break it on their path before the goal
)

# ------------------------------------------------------------------ the Hand-of-God motor (learning's body)
HOG = dict(
    v_max=0.25,                      # m/s of the pinch point
    w_max=1.5,                       # rad/s of the hand
    grip_s=0.3,                      # a hop ends this long after the gripper is actuated
    grip_switch_cost=1.0,            # Spike-MPPI: cost of each gripper change in a sampled schedule (where the gripper
                                     # does not matter it is kept, not switched at random; the goal reward outweighs it)
    max_reentries=4,                 # a call stalls after this many failed graph entries (a failed node also excludes
                                     # the nodes sharing its successor: retries try another way to the same place)
    horizon=50,                      # the floating hand's planner (bep.motor.hand_mppi): control steps ahead
    replan=10,                       # ... updated at most this many control steps apart (following its plan in between)
    drift=0.005,                     # ... and as soon as the hand or a body is this far (m) from what its plan predicted
    substeps=1,                      # ... physics steps per control step in its rollouts (the real simulation keeps 2)
)

# the Hand-of-God motor's graph entries: a path around the bodies (bep.motor.transit)
TRANSIT = dict(
    tol=0.002,            # m: penetration allowed between bodies not touching at the start (contact solver slack)
    clear=0.01,           # m: clearance kept from them away from the target (narrowing to tol at the target)
    step=0.005,           # m: spacing of the poses checked along a segment (well below a body's size)
    rot_step=0.05,        # rad: ... and of the rotations
    margin=0.15,          # m: the sampling box around the start and the target
    iters=600,            # RRT-Connect extensions before giving up (then the straight hop)
    extend=0.05,          # m: longest extension of a tree toward a sample
)

# ------------------------------------------------------------------ ALGORITHM: play (executed calls only)
PLAY = dict(
    chain_max=8,                     # executed calls chained per episode (each from where the previous ended)
    timeout_s=12.0,
    random_frac=0.3,                 # executed calls chosen uniformly; the rest where the models disagree most
    scene_p=0.3,                     # episodes that start from a scene the dreams composed (bep.brain.mind), not a layout
    min_fit=10,                      # executed calls of a primitive before it has a success model
    effect_merge_z=2.5,              # effect classes: two relations stay apart once a statistic they share differs by this
                                     # many standard errors (bep.play.effect.effect_classes: the same until shown different)
    effect_merge_n=8.0,              # ... a statistic counts only with this much weight of calls behind it on both sides
    effect_backoff=2.0,              # outcomes: weight of the coarser context's distribution in a finer one's (counts)
    min_move=0.2,                    # an object-object relation made while X moved less than this many characteristic
                                     # lengths is not a success: it held but for the hand touching X (bep.play.effect)
    min_per_prim=20,                 # calls of primitives with fewer calls than this come first ...
    min_per_context=4,               # ... and calls in relational contexts (bep.play.play.context) met fewer times
    rare_p=0.7,                      # (calls in rarer contexts are chosen first, this often)
    pre_filter=0.1,                  # calls the schema's precondition predicts below this success are not tried
    pre_bypass=0.1,                  # ... except in this share of the play steps (a precondition learned while a schema
                                     # failed would otherwise keep it from ever being tried again)
    history_cap=1500,                # per primitive: the most recent executed calls of each schema the effect models and
                                     # the schemas' preconditions at sleep (bep.play.schemas) are fitted on
)

# ------------------------------------------------------------------ ALGORITHM: dream (bep.brain.mind)
# Calls run in a simulated copy rather than in play's world, at sleep, from remembered starts.  Their records
# (mind.jsonl) are tagged by source and weighted below play's executed calls in every model fit; competences and
# held-out checks use executed calls only.
MIND = dict(
    enabled=True,                    # learn --mind off: no dream
    weight=dict(dreamed=0.5, relabeled=0.5),    # a simulated call counts as this share of a real one
    cap=1500,                        # per primitive: the most recent simulated records fitted on (as PLAY['history_cap'])
    compose_tries=12,                # compositions tried per scene before falling back to a random layout
    compose_settle_s=0.5,            # a composed scene must keep its relations, at rest, after this long
    dream_states=2,                  # remembered starts replayed per pool worker at each sleep
    dream_fail_share=0.5,            # ... this share of them failed calls' starts, the rest successful ones
    dream_half_life=1.0,             # a remembered call's chance to be replayed halves with each epoch of age
    dream_alternatives=3,            # other calls tried from each remembered start (counterfactuals)
    scenes_cap=200,                  # composed scenes (and replayed starts) kept from dreams: babble's and explore's starts
    max_age=3,                       # simulated records older than this many epochs are dropped (older models dreamed them)
)




# ------------------------------------------------------------------ babble (bep.babble.probe, bep.babble.events)
# Probes are unscripted: from a random relational configuration (bep.babble.probe.sample_config), the hand
# issues ``commands`` motor commands, each a straight move (up, down or flat) or a finger command (close / open):
# the class chosen from the current cell by a bandit (bep.babble.cells), the move's direction and length at random.  After every command the scene is left to settle with the command held (a settle branch,
# not followed): an event is the change between two settled states.  At the end the hand lets go and
# withdraws, and the scene rests (what stays after letting go).
BABBLE = dict(
    commands=6,                  # motor commands per probe
    down_p=0.75,                 # body schema: the hand starts in the robot's working posture (pointing down, random
                                 # yaw) this often, otherwise in a random orientation
    move_len=(0.4, 1.6),         # a move's length, in characteristic lengths of X
    move_up_bias=10.0,           # moves pointing down are flattened: v_z >= -move_up_bias * |v_xy| (10: barely)
    move_s=0.4,                  # seconds per move (speed = length / move_s)
    ucb_c=0.5,                   # exploration constant of the command bandit (novelty rewards are in (0, 1])
    grip_s=0.3,                  # seconds a finger command acts
    settle_s=0.3,                # settle branch after each command
    release_s=0.25, retract=1.2, rest_s=0.4,   # end of a probe: open, withdraw (X lengths), rest
    restart_p=0.5,               # share of probes restarting from an archived state: a cell's (rarely seen, or whose
                                 # returns still lead to new cells) or a schema's
    cell_states=2,               # physical states kept per cell (reservoir over its visits)
    cells_max=5000,              # cells holding states at most (the most seen give theirs up): the archive's memory
    cell_clip=3,                 # cell positions are clipped to +- this many bins
    cell_open=(0.5, 1.1),        # cell: the gripper's opening relative to X's grasp width is cut here
    schema_p=0.3,                # share of the restarts from states the schemas reached (once there are schemas)
    block=512,                   # probes per babble block
    gate_novelty=0.05,           # below this novelty a babble block shrinks in proportion (time for explore)
    gate_min=0.25,               # ... to at least this share of a block
    max_probes=30000,            # probes the event store keeps: the latest half, and the older ones with the rarest events
    min_probes=1024,             # probes before the first relations are read (2 blocks: epoch 0 also explores and plays)
)
EVENTS = dict(
    follow_frac=0.5,             # X follows: it moved >= follow_frac of the hand's displacement, along it
    moved=0.25,                  # X moved: beyond this share of its length
    tipped=0.15,                 # X tipped: its tilt measure changed by more than this
    min_members=15,              # minimum events of a key
    min_context=20,              # minimum events of a precondition context to measure a rate in it
    min_in_context=5,            # ... and at least this many events of the key in that context
    lift=3.0,                    # contingent: in some context the key's odds are this many times its odds outside it
    alpha=1e-3,                  # ... and a one-sided binomial test there rejects chance at this level
    precision=0.01,              # ... and its rate there is at least this
    keep_frac=0.5,               # hysteresis: a key or relation kept before stays with its counts relaxed by this
    jaccard=0.5,                 # a new relation keeps an old one's name when they hold on mostly the same states
    same_states=0.9,             # ... and its identity (records stay valid) when they hold on these same states
    report_chunks=False,         # also report chunks of consecutive keys (report only)
    constant=0.95,               # a contact flag enters a signature when this share of the states agree
    mirror=0.5,                  # two keys are mirrors when this share of one's events are the other's swapped
    chunk_p=0.6,                 # a pair of consecutive keys is a chunk when the second follows the first this often
)

# ------------------------------------------------------------------ the epoch and its activities
LOOP = dict(
    epoch_s=30.0,                # wall-time budget of an epoch's activities (sleep not included)
    snapshots=3,                 # epoch snapshots kept (<out>/epoch_<k>, the latest ones; 0: all)
    explore_rounds=20,           # rounds of reverse Go-Explore per explore block
    exec_tests=16,               # executor tests after an explore block (half from play failures when any)
    ends_per_block=16,           # successful end states kept per explore block (chained schemas start there)
    fail_starts=200,             # failure start states kept per schema
    fail_p=0.35,                 # share of directed proposals aimed at a failure start
    workers=None,                # default: all cores
)
ARBITER = dict(
    window=2,                    # learning progress: |mean of the last window - mean of the window before|
    floor=0.08,                  # each activity keeps this probability (shared)
    optimism=1.0,                # learning progress of an activity tried fewer than 2 * window times
    temperature=0.15,            # softmax over learning progress
)

# ------------------------------------------------------------------ sleep: the temporal-distance map (bep.explore.qmap)
QMAP = dict(
    use="all",                   # schemas whose Phi comes from the map: "all" it has goal states for, or "trusted" (it
                                 # ranked time-to-goal better than the schema's own field on held-out nodes)
    hidden=128, embed=32,        # encoder 2 x hidden -> 2 x embed (symmetric and asymmetric parts, MRN head)
    ensemble=3,
    steps=900, warm_steps=500,   # Adam steps (first fit, warm-started refits)
    batch=1024, lr=2e-3,
    goals=32,                    # goal states per schema kept for Phi (farthest-point subsample)
    tau=0.05,                    # soft minimum over goal states (seconds)
    traj_w=0.5,                  # weight of the trajectory upper bounds d(s_t, s_t') <= t' - t
    hind_w=0.0,                  # weight of hindsight targets d(s_t, s_t') = t' - t along a validated motion (0: off;
                                 # tried on 2 seeds: no better held out)
    hind_max=20000,              # hindsight pairs kept per schema (random subset)
    spread_w=0.05,               # weight of pushing unrelated pairs apart (up to the label cap)
    threads=12,                  # torch threads at sleep (the pool's workers are idle then)
    compile=True,                # torch.compile the training step (falls back to eager when unavailable)
    uncertainty=1.0,             # Phi = mean + uncertainty * std over the ensemble (pessimism where the data is thin)
    bootstrap=True,              # each network fits its own Poisson(1) resample of the labelled samples
    holdout=0.15,                # share of each schema's samples held out to judge the map against its field
    held_min=60,                 # ... raised (up to holdout_max) for a small graph, to hold out about this many samples
    holdout_max=0.4,
    max_samples=60000,           # labelled samples per schema used per fit (subsampled: long runs)
    support_q=0.005,             # the data's extent per mode: the [q, 1 - q] quantiles of each coordinate (0: off);
                                 # outside it Phi is the map at the state clipped into it + kappa x the clipped
                                 # distance (weighted L1), so that Phi never decreases away from the data
)

# ------------------------------------------------------------------ schemas (bep.play.schemas)
SCHEMA = dict(
    min_calls=24,                # calls of a schema before a split is considered
    split_gain=0.08,             # information gain (bits) a discrete indicator needs to split a schema
    split_min=8,                 # calls on each side of a split
    split_perms=50,              # outcome shuffles of a split's permutation test ...
    split_alpha=0.05,            # ... whose p-value it must not exceed (a gain chance would give is not a split)
    hop_clip=10.0,               # the distance to the graph (typical hops) a precondition reads is clipped here
    merge_overlap=0.8,           # schemas whose goal relations fire on mostly the same states are merged
    ensemble=5, hidden=32, steps=300,
    refit_growth=0.25,           # a schema's held-out evaluation and split tests rerun at a sleep only once its records
                                 # grew by this share since they last ran (otherwise their results are kept); its
                                 # precondition network continues from the last fit (a third of the steps)
)

# ------------------------------------------------------------------ decide (bep.brain.brain)
BRAIN = dict(
    real_prior=2.0,              # weight (in calls) of the model's success probability against reality
    real_weight=5.0,             # a real call counts as this many play calls when the effect model is refit
    max_states=20000,            # most scene states expanded per search
    goal_weight_s=40.0,          # planning priority penalty per unmet goal literal (in expected execution seconds)
    min_p=0.05,                  # calls less likely than this to succeed are not considered
    retry_max=2,                 # a call that failed this many times from the same state, never succeeding, is dropped
    habit_trust=3,               # a cached decision is used after this many successes in a row
    heuristic="learned",         # the search's estimate of the time to the goal (bep.brain.heuristic): "learned" literal
                                 # costs from play's records, or "count" (goal_weight_s per unmet literal)
    h_expectile=0.3,             # < 1/2: the learned costs follow the quicker ways play reached a literal, not its detours
    h_hidden=64, h_steps=500,
    h_units="time",              # the learned costs' labels: "time" (seconds along play's chains) or "planner" (the
                                 # effect models' expected time with retries of each successful call: the search's units)
    h_weight=1.0,                # the learned estimate is multiplied by this in the search (> 1: greedier, fewer states)
    search="bidirectional",      # "forward", or "bidirectional": also regress the goal through the schemas read as lifted
                                 # operators (bep.brain.regression) and meet in the middle
    bw_pre=0.9,                  # a role literal present before this share of a schema's successes is a precondition ...
    bw_min=10,                   # ... and one present before at least this many of its calls, with which it succeeded
    bw_never=0.05,               # ... at most this share of the time, is a negative precondition
)

# ------------------------------------------------------------------ goals read from an example (bep.brain.goal)
GOAL = dict(
    samples=8,                   # jittered copies of the example, settled, besides the example itself
    jitter=0.1,                  # horizontal displacement of each body, sd in its own lengths
    yaw_jitter=0.1,              # rotation about the vertical, sd (rad)
    joint_jitter=0.05,           # moving parts' joint values, sd as a share of their range
    tries=10,                    # resamples of a jitter that interpenetrates
    settle_s=0.3,
    robust=0.75,                 # a literal is required when it holds in this share of the samples
    near=0.5,                    # an absent literal within this residual (units of the distance sensors' cutoff, its
                                 # contacts approaching their faces) of holding is forbidden
    seed=0,
)


def _overrides() -> None:
    """Constants overridden for one run (experiments): BEP_CONFIG='{"LOOP": {"epoch_s": 30}}' (inherited by the
    pool's workers)."""
    import json
    import os
    for name, values in json.loads(os.environ.get("BEP_CONFIG", "{}") or "{}").items():
        globals()[name].update(values)


_overrides()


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
