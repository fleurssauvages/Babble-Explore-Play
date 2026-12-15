"""Explore: reverse Go-Explore toward one schema's relation, run in blocks the arbiter schedules.

Loop: choose an arm -> propose an earlier configuration from a solved node -> Hand of God -> forward
validation into any solved epsilon-ball -> archive -> Dijkstra.  The forward validation moves the floating
hand with the Hand-of-God motor (bep.motor.hog_motor).

* goal = the target relation under its grasp or release conditions; seeds are reproduced probe states; a
  validated candidate already in the goal mode extends the goal set,
* contact modes = bitmasks of discovered relations; states in object units, so nodes of every pair of shapes
  share one graph,
* arms: the backward operators (move X, move the hand, turn the hand, change the grip, switch a relation on,
  move a joint, swap shapes) and "dir" (step the solved node closest to a start configuration toward it),
  picked by a bandit on their yield (new solved nodes per simulated second), with a floor,
* the forward arm "fwd" (Go-Explore's own direction, from the other end): from a start state, a few of babble's
  motor commands (bep.babble.probe._command), the scene settling after each; when a settled state is the goal or
  lies in a solved node's epsilon-ball, the start and the settled states before it join the graph, each with the
  edge of its command.  The same bandit weighs it against the backward arms: neither direction is chosen in
  advance (backward suits a narrow goal set, forward a narrow start set and a broad goal set),
* proposals are resampled until the Hand of God's geometric pre-check passes and their relational state is
  not predicted to land on a solved node; step lengths adapt so that validation succeeds in a target band;
  edges are re-validated now and then (Dijkstra prices them by expected time c / p),
* trajectory states that are physical transients (X moving with no relation holding) are stored with mode
  -1 and ignored by the field,
* worlds: the learning scene (the roles are its bodies A and B, every other body a bystander that keeps its
  place in the parent node's state when clear of them, bep.world.hog.lay_bystanders); nodes store scene states.

``Explorer`` makes the search resumable block by block and closes two loops:

* play's failed calls become start states: the directed arm aims, LOOP['fail_p'] of the time, at the
  configuration a failed call started from (first return, then explore), and half of the executor tests
  after a block start there (a schema variant, bep.play.schemas: all of them, from its own context);
* the schema's competence after a block (the executor's success on those tests) is the arbiter's measure of
  its learning progress (bep.arbiter).

Workers keep the schema's primitive between tasks (bep.workers.CACHE), rebuilt when its relations or the end
states it is chained to change.
"""
from __future__ import annotations

import time
import json
import os
import queue
import zlib
from collections import Counter, defaultdict, deque
from pathlib import Path

import mujoco
import numpy as np

from ..config import BABBLE, CONTROL_DT, EXEC, EXPLORE, LOOP, SUBSTEPS, task_seed
from ..world.relations import HC, RelationSet
from .archive import Archive, Node
from .field import ModeField, field_for, learned_metric, save_field
from ..motor.hog_motor import hog_validate
from ..world.objects import TYPES, at_rest, kind_shape
from .primitive import DiscoveredPrimitive, ctx_pair, load_end_states, restore, set_reference

# ------------------------------------------------------------------ the search (worker side and proposals)
TRANSIENT = -1
_W: dict = {}


# ------------------------------------------------------------------ workers
def _with_chain(prim, chain: str):
    """Earlier primitives seeding the start states (``target=dir,...``, their exploration directories): a
    chained primitive starts where their executed calls actually ended (dir/ends.npz)."""
    if chain:
        ends = []
        for item in chain.split(","):
            target, path = item.split("=", 1)
            path = Path(path)
            specs = path.parent / "primitives.json"
            fallback = next((p["kinds"] for p in json.loads(specs.read_text()) if p["target"] == target),
                            prim.kinds) if specs.exists() else prim.kinds
            ends.append(load_end_states(path / "ends.npz", fallback))
        prim.set_chain(ends)
    return prim


def _test(task: dict) -> dict:
    """Realise a backward candidate and validate it forward with the Hand-of-God motor, or (``edge`` set)
    re-run a validated edge from its source node's state."""
    prim = _W["prim"]
    prim.steps.update(task["steps"])
    prim.set_metric(task["metric"])
    out = {"parent": task["parent"], "op": task["op"], "arm": task["arm"], "B_pose": task["ctx"], "sim_steps": 0,
           "edge": task.get("edge")}
    pair = ctx_pair(task["ctx"])
    rng = np.random.default_rng(int(task.get("seed", 0)))
    if task.get("edge") is not None:                     # re-validation of an edge
        env = prim.world(pair)
        restore(env, task["state"], task["ctrl"], task["ctx"])
        rel0 = prim.rel(env, env.sensors())
        return hog_validate(prim, env, rel0, task, out, lambda: env.pair_view(env.sensors(), "A", prim.reference(env)))
    r = prim.realize(None, task["cfg"], task["ctx"], q_hint=task.get("q_hint"), backdrop=task.get("backdrop"), rng=rng)
    if isinstance(r, str):
        out["status"] = "invalid:" + r
        return out
    state, ctrl, rel0 = r
    Zs, Ms, _, _ = task["solved"]
    m0 = int(rel0["mode"])
    same = Ms == m0
    if np.any(same) and prim.distance(rel0["z"], Zs[same], m0).min() < EXPLORE["novelty"] * prim.eps[m0]:
        out["status"] = "redundant"
        return out
    out.update(state=state, ctrl=ctrl)
    if prim.is_goal(rel0):
        if not task.get("keep_goal", True) and int(rel0["raw_mode"]) in task.get("goal_raws", ()):
            out["status"] = "redundant"                      # a goal state the graph would not keep: no robustness test
            return out
        if not prim.robust(state, ctrl, task["ctx"], rng):
            out["status"] = "invalid:fragile"                # a goal that a nudge undoes is not one to aim at
            return out
        out.update(status="goal", z0=rel0["z"], m0=m0, raw0=int(rel0["raw_mode"]))
        return out
    env = prim.world(pair)
    env.set_state(state, ctrl)
    return hog_validate(prim, env, rel0, task, out, lambda: env.pair_view(env.sensors(), "A", prim.reference(env)))


# ------------------------------------------------------------------ proposals
def select(archive: Archive, rng, goal_mode: int) -> int:
    """Mode-balanced selection, favouring nodes far from the goal and rarely tried."""
    D = np.array([nd.D for nd in archive.nodes])
    modes = np.array([nd.mode for nd in archive.nodes])
    tries = np.array([nd.tries for nd in archive.nodes])
    ok = np.isfinite(D)
    present = sorted(set(modes[ok].tolist()))
    pm = np.array([EXPLORE["goal_select_weight"] if m == goal_mode else 1.0 for m in present])
    m = present[rng.choice(len(present), p=pm / pm.sum())]
    idx = np.nonzero(ok & (modes == m))[0]
    dmax = max(D[idx].max(), 1e-6)
    w = (0.3 + D[idx] / dmax) / np.sqrt(1.0 + tries[idx])
    return int(idx[rng.choice(len(idx), p=w / w.sum())])


class NoGoalSeed(ValueError):
    """No observed configuration could be reproduced in the exploration world."""


def seed_goals(archive: Archive, prim, rng, *, limit: int = EXPLORE["n_goal_seeds"]) -> None:
    """Reproduce observed goal configurations in the exploration world."""
    from ..world.hog import GRIP_CLOSE, GRIP_OPEN
    from ..world.geometry import quat_to_mat
    from ..world.objects import SPOT, VIEW_S
    if prim.kind == HC:                    # hand-object targets: the probe events in which they held
        s2 = prim.probes["ev_s"]
        pairs = [prim.probe_pairs[i] for i in prim.probes["ev_probe"]]
    else:
        s2, pairs = prim.oriented()
    holds = prim.R.holds_all(s2, VIEW_S)[prim.goal_rel]
    if prim.kind == "object-state":
        holds = holds & (s2[:, VIEW_S.A_art] > 0)
    cand = np.nonzero(holds)[0]
    rng.shuffle(cand)
    ctrl0 = np.zeros(prim.world().model.nu)
    ctrl0[-1] = 255.0                                  # the gripper open
    per_pair = Counter()
    share = limit                                      # every pair of kinds gets its own goal seeds (a pair seeded
    total = limit * len(prim.training_pairs)           # with few would start its search trapped in the goal basin)
    for i in cand:
        if len(archive.nodes) >= total:
            break
        pair = source = pairs[i]
        if prim.y_spot:                    # a table spot as Y: the observed state re-expressed in the spot's units
            if pair[0] != prim.kinds[0]:
                continue
            pair = prim.kinds
        elif pair not in prim.training_pairs and (prim.kind == "object-object" or pair[0] != prim.kinds[0]):
            continue
        if pair not in prim.training_pairs:
            pair = source = prim.kinds
        if per_pair[pair] >= share:
            continue
        cfg = prim.retarget(prim.cfg_from_view(s2[i], ctrl0, source), pair)
        if prim.kind == HC and not prim.x_is_part:         # X held where it was, above the virtual reference
            cfg.pXY, cfg.yawXY = np.array([0.0, 0.0, float(s2[i][VIEW_S.A_pos][2]) + SPOT.half[2]]), 0.0
        ctx = prim.sample_ctx(rng, pair)
        ctxs = [ctx]
        if prim.kind == HC and not prim.x_is_part:
            # a hand pose only reachable at X's observed workspace pose can still seed the graph there
            rotation = quat_to_mat(s2[i][VIEW_S.A_quat])
            seen = ctx.copy()
            seen[:2] = s2[i][VIEW_S.A_pos][:2]
            seen[2] = np.arctan2(rotation[1, 0], rotation[0, 0])
            ctxs.append(seen)
        # the view does not record the finger command: the commands babble issues (open, close), the first that
        # reproduces the goal
        r = "unreproduced"
        for ctx in ctxs:
            for grip in (GRIP_OPEN, GRIP_CLOSE):
                cfg.grip = grip
                r = prim.realize(None, cfg, ctx, rng=rng)
                if not isinstance(r, str) and bool(prim.is_goal(r[2])):
                    break
            else:
                continue
            break
        if isinstance(r, str) or not bool(prim.is_goal(r[2])):
            continue
        state, ctrl, rel = r
        if not prim.robust(state, ctrl, ctx, rng):          # a goal that a nudge undoes is not one to aim at
            continue
        archive.add_node(Node(rel["z"], int(rel["mode"]), state, ctrl, ctx, "goal", -1, goal=True, D=0.0,
                              raw=int(rel["raw_mode"])))
        per_pair[pair] += 1
    for pair in [p for p in prim.training_pairs if p[1] == "spot" and not prim.y_spot]:
        _seed_table(archive, prim, rng, pair, s2, pairs, cand, share, ctrl0)
    if not any(nd.goal for nd in archive.nodes):
        raise NoGoalSeed(f"{prim.target} has no reproducible goal state in the probe data")
    archive.dijkstra()


def _seed_table(archive, prim, rng, pair, s2, pairs, cand, n, ctrl0) -> None:
    """Goal states with the table as Y: X resting on the table near the spot, the hand where the probe left it
    relative to X after letting go of it (the observed goal states' hand, X moved to the table)."""
    from ..world.hog import GRIP_OPEN
    from ..world.objects import SPOT
    sx = kind_shape(pair[0])
    added = 0
    for i in list(cand) * 3:
        if added >= n:
            break
        if pairs[i][0] != pair[0]:
            continue
        cfg = prim.cfg_from_view(s2[i], ctrl0, pairs[i])
        cfg.pair = pair
        cfg.pXY = np.array([rng.uniform(-0.1, 0.1), rng.uniform(-0.1, 0.1), sx.half[2] + SPOT.half[2]])
        cfg.yawXY, cfg.tilt_x, cfg.tilt_y, cfg.grip = float(rng.uniform(-np.pi, np.pi)), None, None, GRIP_OPEN
        ctx = prim.sample_ctx(rng, pair)
        r = prim.realize(None, cfg, ctx, rng=rng)
        if isinstance(r, str) or not bool(prim.is_goal(r[2])):
            continue
        state, ctrl, rel = r
        if not prim.robust(state, ctrl, ctx, rng):
            continue
        archive.add_node(Node(rel["z"], int(rel["mode"]), state, ctrl, ctx, "goal", -1, goal=True, D=0.0,
                              raw=int(rel["raw_mode"])))
        added += 1


def directed(archive: Archive, prim, rng):
    """Step the solved (non-goal) node closest to a start configuration toward it, re-expressed
    for the start's shapes."""
    start, _, zs, _ = prim.sample_start(rng)
    D = np.array([nd.D for nd in archive.nodes])
    ok = np.nonzero(np.isfinite(D) & np.array([not nd.goal for nd in archive.nodes]))[0]
    if not len(ok):
        ok = np.nonzero(np.isfinite(D))[0]
    if len(prim.training_pairs) > 1:
        matching = np.array([i for i in ok if ctx_pair(archive.nodes[i].B_pose) == start.pair], int)
        if len(matching):
            ok = matching
    Z = np.array([archive.nodes[i].z for i in ok])
    W = prim.metric_of(0)
    gap = (np.abs(Z - zs) * W).sum(1)                  # every coordinate (joints and opening included)
    i = int(rng.choice(ok[np.argsort(gap)[:EXPLORE["directed_top"]]]))
    nd = archive.nodes[i]
    cfg = prim.node_cfg(nd)
    if cfg.pair != start.pair:
        cfg = prim.cfg_from_z(nd.z, start.pair, cfg.grip)
    op, cfg = prim.toward(cfg, start, rng)
    cfg.backdrop, cfg.ctx = start.backdrop, start.ctx      # toward the start in its own scene (and spot)
    return i, op, cfg


def step_key(op: str, pair) -> str:
    """Steps adapt per operator and pair of kinds (a transport toward the table and a nudge on a body differ)."""
    return f"{op}|{'-'.join(pair)}"


def adapt_steps(steps: dict, window: dict) -> None:
    lo, hi = EXPLORE["target_rate"]
    g = EXPLORE["step_gain"]
    for key in list(window):
        op = key.split("|")[0]
        if op not in ("XY", "EX"):
            continue
        w = window[key][-EXPLORE["window"]:]
        if len(w) < EXPLORE["min_window"]:
            continue
        rate = float(np.mean(w))
        cur = steps.get(key, steps[op])
        if rate > hi:
            steps[key] = min(EXPLORE["step_bounds"][1], cur * g)
        elif rate < lo:
            steps[key] = max(EXPLORE["step_bounds"][0], cur / g)
        if rate > hi or rate < lo:
            window[key] = window[key][-6:]


def predicted_redundant(prim, op: str, cfg, parent_mode: int, solved) -> bool:
    """Skip, before simulating, a proposal whose relational state (known from the configuration) lies very
    close to a solved node.  Motion operators keep the parent's mode: compared with its nodes; the others
    usually change the mode, which is unknown until the Hand of God settles: compared with every solved
    node (a state that close to a node almost always settles in that node's mode)."""
    Zs, Ms, _, _ = solved
    z = prim.z_of_cfg(cfg)
    r = EXPLORE["prefilter"] * EXPLORE["novelty"] * prim.eps[parent_mode]
    if op.rstrip("*") in ("XY", "EX"):
        same = Ms == parent_mode
        return bool(np.any(same) and prim.distance(z, Zs[same], parent_mode).min() < r)
    for m in np.unique(Ms):
        if prim.distance(z, Zs[Ms == m], m).min() < r:
            return True
    return False


def solved_for_pair(archive, prim, solved, pair):
    """Only compare with states whose supporting bodies have the same geometry."""
    if len(prim.training_pairs) == 1:
        return solved
    compatible = np.array([ctx_pair(archive.nodes[i].B_pose) == pair for i in solved[3]], bool)
    return tuple(a[compatible] for a in solved)


class Arms:
    """Bandit over proposal arms: probability ∝ yield (new solved nodes per simulated second, smoothed by a
    prior, over the arm's last ``arm_window`` tests), mixed with a floor."""

    def __init__(self, prim):
        hand = True
        ok = {"XY": not prim.x_is_part, "EX": hand, "rot": hand, "grip": hand, "rel": bool(prim.pools) and hand,
              "joint": prim.x_is_part or prim.y_is_part,
              "swap": len(prim.training_pairs) > 1, "dir": True, "fwd": True}
        self.names = [a for a in EXPLORE["ops"] if ok.get(a)]
        self.hist = {a: deque(maxlen=EXPLORE["arm_window"]) for a in self.names}

    def probs(self) -> np.ndarray:
        s0, c0 = EXPLORE["arm_prior"]
        rate = np.array([(s0 + sum(g for g, _ in self.hist[a])) / (c0 + sum(c for _, c in self.hist[a]))
                         for a in self.names])
        f = min(EXPLORE["arm_floor"], 1.0 / len(self.names))
        return f + (1.0 - f * len(self.names)) * rate / rate.sum()

    def pick(self, rng) -> str:
        return self.names[int(rng.choice(len(self.names), p=self.probs()))]

    def update(self, arm: str, gain: float, cost: float) -> None:
        if arm in self.hist:
            self.hist[arm].append((float(gain), float(cost)))

    def summary(self) -> dict:
        return {a: round(float(p), 3) for a, p in zip(self.names, self.probs())}


def proposal(arm: str, prim, rng, archive, solved):
    """A proposal from the arm, resampled until the Hand of God's geometric pre-check passes and it is not
    predicted redundant (or give up and use the last one)."""
    for _ in range(EXPLORE["precheck_tries"]):
        if arm == "dir":
            i, op, cfg = directed(archive, prim, rng)
        else:
            i = select(archive, rng, prim.goal_mode)
            op, cfg = prim.propose(prim.node_cfg(archive.nodes[i]), rng, op=arm)
        ctx = cfg.ctx if cfg.ctx is not None else prim.sample_ctx(rng, cfg.pair)
        if prim.precheck(cfg, ctx) and not predicted_redundant(
                prim, op, cfg, archive.nodes[i].mode, solved_for_pair(archive, prim, solved, cfg.pair)):
            break
    return i, op, cfg, ctx


# ------------------------------------------------------------------ executor test
def call_target(prim, env):
    """The target of a call in the primitive's world: body B, or its table spot (Y = "spot"), or none."""
    if prim.kind != "object-object":
        return None
    return getattr(env, "ref", "B")



# ------------------------------------------------------------------ worker side
def _sig(paths) -> tuple:
    return tuple((str(p), os.path.getmtime(p) if os.path.exists(p) else 0.0) for p in paths)


def worker_prim(spec: dict):
    """The schema's primitive in a worker (cached; rebuilt when its relations or probe change; when only the chained
    schemas' end states change, its chain is updated, not the primitive rebuilt)."""
    from ..workers import CACHE
    folder = Path(spec["folder"])
    key = ("prim", str(folder), _sig([folder / "relations.json", Path(spec["probes"])]))
    if key not in CACHE:
        for k in [k for k in CACHE if isinstance(k, tuple) and k[:2] in (("prim", str(folder)), ("chain", str(folder)))]:
            del CACHE[k]
        CACHE[key] = DiscoveredPrimitive(RelationSet.load(folder / "relations"), spec["target"],
                                         kinds=tuple(spec["kinds"]), probes=spec["probes"], scene=spec.get("scene"))
    prim = CACHE[key]
    composed = Path(spec["composed"]) if spec.get("composed") and prim.scene is not None else None
    skey = ("composed", str(folder), _sig([composed]) if composed else None)
    if composed is not None and skey not in CACHE:        # the dreams' composed scenes: start states
        for k in [k for k in CACHE if isinstance(k, tuple) and k[:2] == ("composed", str(folder))]:
            del CACHE[k]
        if composed.exists():
            import pickle
            with open(composed, "rb") as f:
                prim.composed = list(pickle.load(f))
        CACHE[skey] = True
    chain_files = [Path(p) / "ends.npz" for p in spec["chain"].values()]
    ckey = ("chain", str(folder), _sig(chain_files))
    if ckey not in CACHE:
        for k in [k for k in CACHE if isinstance(k, tuple) and k[:2] == ("chain", str(folder))]:
            del CACHE[k]
        prim.set_chain([])
        _with_chain(prim, ",".join(f"{t}={p}" for t, p in spec["chain"].items() if (Path(p) / "ends.npz").exists()))
        CACHE[ckey] = True
    return prim


def test(task: dict) -> dict:
    """``_test`` (or ``_forward``, the forward arm) with the schema's cached primitive."""
    _W["prim"] = worker_prim(task["spec"])
    return _forward(task) if task.get("op") == "fwd" else _test(task)


def _forward(task: dict) -> dict:
    """The forward arm: from a start state of the schema (``sample_start``), its scene kept and the hand placed
    (Hand of God: Go-Explore's return) as a probe starts it relative to X (bep.babble.probe.sample_config), then up to
    EXPLORE['fwd_commands'] babble commands, the scene settling (EXPLORE['fwd_settle_s']) after each; success when a settled state holds the goal
    at rest or lies within eps of a solved node of its mode.  Returns the start and the settled states before
    the hit (nodes) and each command's cost and trajectory (edges)."""
    from ..babble.probe import _command, _grip_class, sample_config
    from ..world.env import ee_down_rot
    prim = _W["prim"]
    prim.steps.update(task["steps"])
    prim.set_metric(task["metric"])
    rng = np.random.default_rng(int(task.get("seed", 0)))
    out = {"parent": -1, "op": "fwd", "arm": "fwd", "sim_steps": 0, "edge": None, "B_pose": prim.sample_ctx(rng)}
    try:
        if task.get("start") is not None:                # a failed call's start (its scene state when it has one)
            cfg, env = _start_env(prim, task["start"], rng)
            if env is None:
                out["status"] = "invalid:start"
                return out
        else:
            cfg, env, _, _ = prim.sample_start(rng)
    except RuntimeError:                                 # no start state could be set up
        out["status"] = "invalid:start"
        return out
    pair = tuple(cfg.pair)
    ctx = cfg.ctx if cfg.ctx is not None else prim.sample_ctx(rng, pair)
    out["B_pose"] = ctx
    hand = sample_config(rng, [], [], [(pair[0], pair[0])])   # the hand as a probe starts it, relative to X
    c = cfg.copy()
    c.pEX, c.width, c.grip = hand.pEX, hand.width, hand.grip
    c.rEX = ee_down_rot(float(rng.uniform(-np.pi, np.pi))) if rng.random() < BABBLE["down_p"] else hand.rEX
    r = prim.realize(None, c, ctx, backdrop=(env.get_state().copy(), env.data.ctrl.copy()), rng=rng)
    if isinstance(r, str):
        out["status"] = "invalid:" + r
        return out
    env = prim.world_of(ctx)
    restore(env, r[0], r[1], ctx)
    Zs, Ms, Ds, ids = task["solved"].get(pair, (np.zeros((0, 1)), np.zeros(0, int), np.zeros(0), np.zeros(0, int)))
    sens = env.sensors()
    rel = prim.rel(env, sens)
    m = int(rel["mode"])
    if bool(prim.is_goal(rel)) or prim.transient(rel):
        out["status"] = "invalid:start"
        return out
    if len(Zs):                                          # how far the start lies from the graph (every coordinate)
        out["gap"] = float((np.abs(Zs - rel["z"]) * prim.metric_of(0)).sum(1).min())
        same = Ms == m
        if np.any(same) and prim.distance(rel["z"], Zs[same], m).min() < EXPLORE["novelty"] * prim.eps[m]:
            out["status"] = "redundant"
            return out
    L = kind_shape(env.kinds["A"]).length
    dt = CONTROL_DT
    nodes, segs = [], []
    traj_z, traj_m = [], []

    def record():
        r = prim.rel(env, env.sensors())
        traj_z.append(r["z"])
        traj_m.append(TRANSIENT if prim.transient(r) else int(r["mode"]))

    settle = max(1, int(round(EXPLORE["fwd_settle_s"] / dt)))
    cmds = []
    for _ in range(EXPLORE["fwd_commands"]):
        nodes.append((rel["z"], int(rel["mode"]), env.get_state().copy(), env.data.ctrl.copy(), int(rel["raw_mode"])))
        traj_z[:], traj_m[:] = [rel["z"]], [int(rel["mode"])]
        cls = str(rng.choice([_grip_class(env), "move-up", "move-down", "move-flat"]))
        _, yawA = _yaw_of(env, "A")
        info: dict = {}
        _, fn = _command(rng, env, L, cls, on_step=record, info=info)
        if not fn():                                      # out of reach: nothing happened
            nodes.pop()
            continue
        cmds.append(_cmd_vector(info, yawA))
        for _ in range(settle):
            mujoco.mj_step(env.model, env.data, nstep=SUBSTEPS)
            record()
        out["sim_steps"] += len(traj_m) - 1
        sens = env.sensors()
        rel = prim.rel(env, sens)
        m = int(rel["mode"])
        segs.append(((len(traj_m) - 1) * dt, np.array(traj_z), np.array(traj_m)))
        if prim.failed(rel):
            out["status"] = "fail:" + prim.failed(rel)
            return out
        view = env.pair_view(sens, "A", prim.reference(env))
        reached = -1
        if bool(prim.is_goal(rel)) and bool(at_rest(view, in_hand=True)):
            st, ct = env.get_state().copy(), env.data.ctrl.copy()
            if not prim.robust(st, ct, ctx, rng):         # a goal that a nudge undoes is not one to aim at
                out["status"] = "fail:fragile"
                return out
            env.set_state(st, ct)
            mujoco.mj_forward(env.model, env.data)
            out["end"] = (rel["z"], int(rel["mode"]), st, ct, int(rel["raw_mode"]))
            reached = -2
        elif m != prim.goal_mode and not prim.transient(rel):
            sel = np.nonzero(Ms == m)[0]
            if len(sel):
                dd = prim.distance(rel["z"], Zs[sel], m)
                hit = np.flatnonzero(dd < prim.eps[m])
                if len(hit):
                    reached = int(ids[sel[hit[np.argmin(Ds[sel[hit]])]]])
        if reached != -1:
            out.update(status="success", reached=reached, nodes=nodes, segs=segs, cmds=cmds, dt=dt)
            return out
        if prim.transient(rel):                           # still moving after the settle: not a node
            break
    out["status"] = "fail:missed"
    return out


def _yaw_of(env, name: str):
    from ..world.geometry import quat_to_mat
    a = env.cube_qadr[name]
    R = quat_to_mat(np.asarray(env.data.qpos[a + 3:a + 7], float))
    return np.asarray(env.data.qpos[a:a + 3], float), float(np.arctan2(R[1, 0], R[0, 0]))


def _cmd_vector(info: dict, yawA: float) -> np.ndarray:
    """A babble command's parameters as an edge's recorded command (bep.explore.archive.CMD_DIM): a move in X's
    yaw frame (replayed in X's frame wherever X is), or a finger command."""
    from ..world.env import yaw_rot
    from .archive import CMD_DIM
    c = np.zeros(CMD_DIM)
    if "move" in info:
        c[0], c[1:4], c[4] = 1.0, yaw_rot(-yawA) @ np.asarray(info["move"], float), float(info["turn"])
    else:
        c[0], c[5] = 2.0, float(info["grip"])
    return c


def _start_env(prim, start, rng):
    """(configuration, world) set to a failed call's start: its own scene state when it has one, else the
    configuration realised; (cfg, None) when it cannot be."""
    if start.backdrop is not None and prim.scene is not None:
        env = prim.world()
        env.set_state(*start.backdrop)
        set_reference(env, start.ctx if start.ctx is not None else prim.sample_ctx(rng, start.pair))
        mujoco.mj_forward(env.model, env.data)
        return start, env
    r = prim.realize(None, start, prim.sample_ctx(rng, start.pair), rng=rng)
    if isinstance(r, str):
        return start, None
    return start, prim.world(start.pair)


def _worker_field(prim, path: str, metric):
    from ..workers import CACHE
    key = ("field", path, os.path.getmtime(path))
    if CACHE.get("field_key") != key:
        prim.set_metric(metric)
        CACHE["field"] = None                                  # the previous field is freed before the new one is built
        CACHE["field"], CACHE["field_key"] = field_for(path, prim, learning=True), key
        from ..workers import trim
        trim()
    return CACHE["field"]


def exec_test(task: dict) -> dict:
    """The learning's executor (bep.motor.hog_motor.run_primitive_hop) from one start: a fresh start of the
    schema (``start`` None) or a configuration a failed play call started from."""
    from ..motor.hog_motor import run_primitive_hop
    prim = worker_prim(task["spec"])
    prim.set_metric(task["metric"])
    field = _worker_field(prim, task["archive"], task["metric"])
    rng = np.random.default_rng(task["seed"])
    if task.get("start") is None:
        for _ in range(20):                           # a start where the goal already holds tests nothing (as _forward)
            _, env, _, _ = prim.sample_start(rng)
            if env is not None and not prim.is_goal(prim.rel(env, env.sensors())):
                break
        else:
            return {"exec": None}
    else:                                             # a failed call's start (its own scene state when it has one)
        _, env = _start_env(prim, task["start"], rng)
        if env is None or prim.is_goal(prim.rel(env, env.sensors())):
            return {"exec": None}
    out = run_primitive_hop(env, prim.R, prim, field, "A", call_target(prim, env), timeout=task["timeout"])
    ok = out["result"] == "done"
    return {"exec": ok, "time": out["time"], "from_failure": task.get("start") is not None,
            "state": env.get_state() if ok else None, "ctrl": env.data.ctrl.copy() if ok else None,
            "pair": tuple(env.kinds[n] for n in ("A", "B") if n in env.kinds)}


# ------------------------------------------------------------------ main process
class Explorer:
    """One schema's exploration, resumable block by block."""

    def __init__(self, run: Path, spec: dict, chain: dict, seed: int = 0):
        self.run, self.spec_in, self.target = Path(run), dict(spec), spec["target"]
        self.folder = self.run / f"prim_{self.target}"
        self.folder.mkdir(parents=True, exist_ok=True)
        self.chain = dict(chain)                         # earlier schemas: target -> folder (their ends.npz)
        # the run seed and the schema (a stable hash: Python's str hash changes in every process)
        self.seed_base = task_seed(seed, zlib.crc32(self.target.encode()))
        self.rng = np.random.default_rng(self.seed_base)
        self.n_sub = 0
        self.fail_starts: list = []
        self.history: list = []
        self.stats = defaultdict(Counter)
        self.pair_stats = defaultdict(Counter)
        self.window = defaultdict(list)
        self.steps = dict(EXPLORE["step0"])
        self.metric: dict = {}
        self._version, self._dirty = 0, False
        self._solved_cache = (None, None, {})
        self.load()

    # --------------------------------------------------------- state
    def task_spec(self) -> dict:
        return {"folder": str(self.folder), "target": self.target, "kinds": list(self.spec_in["kinds"]),
                "probes": str(self.run / "probes.npz"), "chain": {t: str(p) for t, p in self.chain.items()},
                "scene": self.spec_in.get("scene"), "composed": str(self.run / "dream_states.pkl")}

    def load(self) -> None:
        """The primitive (main process) and the archive (resumed from disk, or seeded from goal states)."""
        self.prim = worker_prim(self.task_spec())
        self.prim.steps.update(self.steps)
        self._wrap_starts()
        path = self.folder / "archive.npz"
        if path.exists():
            self.archive = Archive.load(path)
            if (self.folder / "remode").exists():
                self._remode()
                self.archive.save(path)
                (self.folder / "remode").unlink()
            mt = self.folder / "metric.json"
            if mt.exists():
                self.metric = {int(m): w for m, w in json.loads(mt.read_text()).items()}
                self.prim.set_metric(self.metric)
            st = self.folder / "steps.json"
            if st.exists():
                self.steps.update(json.loads(st.read_text()))
        else:
            self.archive = Archive()
            seed_goals(self.archive, self.prim, self.rng)
        self.arms = Arms(self.prim)
        self.cfgs: dict = {}
        ex = self.folder / "executor.json"
        if ex.exists():
            self.history = json.loads(ex.read_text()).get("history", [])

    def _remode(self) -> None:
        """The vocabulary changed (bep.learn: a relation kept or dropped): every node's mode is read again from its
        stored physical state with the new relations, not only renumbered: a relation new to the vocabulary may
        hold at nodes found before it was kept (e.g. a pinch on the table read as its own relation), and a graph
        without nodes in its mode could not be entered from there.  The field's samples (no stored state) keep
        their renumbered modes until exploration replaces them."""
        changed = 0
        for nd in self.archive.nodes:
            try:
                env = self.prim.world_of(nd.B_pose)
                restore(env, nd.state, nd.ctrl, nd.B_pose)
                rel = self.prim.rel(env, env.sensors())
                m = int(rel["mode"])
            except Exception:                            # (a state that no longer restores keeps its mode)
                continue
            changed += m != int(nd.mode)
            nd.mode, nd.raw = m, int(rel["raw_mode"])
            nd.goal = bool(self.prim.is_goal(rel))        # the goal itself may be read differently now
            if nd.goal:
                nd.D = 0.0
        self.archive.dijkstra()                          # costs-to-go from the goal set as it is now
        self.remoded = changed

    def _wrap_starts(self) -> None:
        """Directed proposals aim at a failed call's start configuration LOOP['fail_p'] of the time."""
        prim, base = self.prim, self.prim.sample_start
        explorer = self

        def sample_start(rng, chain=None):
            pool = explorer.focus_starts()
            if pool and rng.random() < LOOP["fail_p"]:
                cfg = pool[int(rng.integers(len(pool)))]
                return cfg, None, prim.z_of_cfg(cfg), None
            return base(rng, chain)
        prim.sample_start = sample_start

    def focus_starts(self) -> list:
        """The failure starts to aim at: those of the current focus (a schema variant's context), else all."""
        focus = getattr(self, "focus", None)
        if focus is None:
            return self.fail_starts
        infos = getattr(self, "fail_infos", [None] * len(self.fail_starts))
        sel = [c for c, i in zip(self.fail_starts, infos) if focus(i)]
        return sel or self.fail_starts

    def add_failures(self, cfgs: list, infos: list | None = None) -> None:
        """Failed calls' start configurations, re-expressed for the schema's own pair of kinds (``infos``: the
        calls' contexts, kept alongside so a schema variant can practise on its own context's failures; with the
        call's scene state, the start keeps it, its bodies relabelled into the roles: executor tests restore it
        as it was)."""
        out = []
        infos = list(infos) if infos is not None else [None] * len(cfgs)
        for cfg, info in zip(cfgs, infos):
            onto_table = (isinstance(info, dict) and not isinstance(info.get("target"), str)
                          and (self.prim.kinds[0], "spot") in self.prim.training_pairs)
            pair = (self.prim.kinds[0], "spot") if onto_table else tuple(self.prim.kinds)
            c = self.prim.retarget(cfg, pair)
            c.pair = pair
            if isinstance(info, dict) and info.get("state") is not None:
                c.backdrop = self.prim.relabel(info["state"], info["ctrl"], info["x"], info["target"])
                if onto_table and info.get("target") is not None:       # the table spot the call aimed at
                    tx, ty = info["target"][:2]
                    c.ctx = np.r_[tx, ty, 0.0, TYPES.index(pair[0]), TYPES.index("spot")]
            out.append(c)
        self.fail_starts = (self.fail_starts + out)[-LOOP["fail_starts"]:]
        self.fail_infos = (getattr(self, "fail_infos", []) + infos)[-LOOP["fail_starts"]:]

    def node_cfg(self, i: int):
        if i not in self.cfgs:
            self.cfgs[i] = self.prim.node_cfg(self.archive.nodes[i])
        return self.cfgs[i]

    def save(self, archive: bool = True) -> None:
        """The archive (unless ``archive`` is False: rewriting an unchanged archive would invalidate the fields
        cached from it, bep.explore.field.field_for), the metric, the steps and the executor's record."""
        if archive:
            tmp = self.folder / "archive.tmp.npz"
            self.archive.save(tmp)
            tmp.replace(self.folder / "archive.npz")
        (self.folder / "metric.json").write_text(json.dumps({str(m): np.asarray(w).tolist() for m, w in self.metric.items()}))
        (self.folder / "steps.json").write_text(json.dumps(self.steps))
        succ = self.history[-1]["success"] if self.history else 0.0
        (self.folder / "executor.json").write_text(json.dumps({"success": succ, "history": self.history[-50:]}))

    # --------------------------------------------------------- one block
    def _solved(self):
        """The archive's solved arrays, computed once per change of the graph (every task ships them)."""
        key = (len(self.archive.nodes), self._version)
        if self._solved_cache[0] != key:
            self._solved_cache = (key, self.archive.solved_arrays(), {})
        return self._solved_cache[1]

    def _solved_for(self, pair):
        self._solved()
        per = self._solved_cache[2]
        pair = tuple(pair)
        if pair not in per:
            per[pair] = solved_for_pair(self.archive, self.prim, self._solved_cache[1], pair)
        return per[pair]

    def _changed(self) -> None:
        """The graph's costs changed (Dijkstra): cached solved sets are stale."""
        self._version += 1

    def _path_edges(self) -> np.ndarray:
        best = self.archive.best_edges()
        return best[(best >= 0) & np.array([np.isfinite(nd.D) for nd in self.archive.nodes])]

    def _keep_goal(self) -> bool:
        """Whether a new goal state would be kept whatever its contact mode (goals still few)."""
        a = self.archive
        n_goal = sum(nd.goal for nd in a.nodes)
        return n_goal < max(EXPLORE["n_goal_seeds"], EXPLORE["goal_share"] * (len(a.nodes) - n_goal))

    def _task(self):
        archive, prim = self.archive, self.prim
        solved = self._solved()
        prim.steps.update(self.steps)
        base = dict(max_steps=EXPLORE["max_steps"], steps=dict(self.steps), metric=self.metric,
                    seed=task_seed(self.seed_base, 17, self.n_sub), spec=self.task_spec())
        self.n_sub += 1
        if archive.edges and self.rng.random() < EXPLORE["revalidate_p"]:
            # the edges shortest paths run through, where a re-validation teaches most (Beta posterior variance)
            ks = self._path_edges()
            if len(ks):
                w = np.array([archive.uncertainty(k) for k in ks])
                k = int(ks[int(self.rng.choice(len(ks), p=w / w.sum()))])
                i, j, _ = archive.edges[k]
                ni, nj = archive.nodes[i], archive.nodes[j]
                aim = ni.parent if ni.parent >= 0 else j
                cmd = archive.e_cmd[k] if k < len(archive.e_cmd) and int(round(archive.e_cmd[k][0])) > 0 else None
                return dict(base, solved=self._solved_for(ctx_pair(ni.B_pose)), edge=k, parent=i,
                            op="revalidate", arm=None, state=ni.state, ctrl=ni.ctrl, ctx=ni.B_pose,
                            z_target=archive.nodes[aim].z, m_target=archive.nodes[aim].mode, D_max=nj.D, cmd=cmd,
                            cfg_target=prim.retarget(self.node_cfg(aim), ctx_pair(ni.B_pose)))
        arm = self.arms.pick(self.rng)
        goal_info = dict(keep_goal=self._keep_goal(), goal_raws=sorted({nd.raw for nd in archive.nodes if nd.goal}))
        if arm == "fwd":                                  # the start is sampled in the worker: every pair's solved set
            pool = self.focus_starts()                    # (or a failed call's start, as the directed arm aims at)
            start = pool[int(self.rng.integers(len(pool)))] if pool and self.rng.random() < LOOP["fail_p"] else None
            return dict(base, op="fwd", arm="fwd", parent=-1, D_max=np.inf, start=start,
                        solved={tuple(pr): self._solved_for(tuple(pr)) for pr in prim.training_pairs})
        i, op, cfg, ctx = proposal(arm, prim, self.rng, archive, solved)
        nd = archive.nodes[i]
        nd.tries += 1
        return dict(base, **goal_info, solved=self._solved_for(cfg.pair), cfg=cfg, ctx=ctx, parent=i, op=op,
                    arm=arm, z_target=nd.z, m_target=nd.mode, D_max=np.inf, q_hint=nd.state[1:8],
                    backdrop=(cfg.backdrop if cfg.backdrop is not None else (nd.state, nd.ctrl))
                    if prim.scene is not None else None,
                    cfg_target=prim.retarget(self.node_cfg(i), cfg.pair))

    def _result(self, res: dict) -> None:
        archive = self.archive
        st = res["status"]
        if res.get("edge") is not None:
            archive.record_validation(res["edge"], st == "success", res.get("cost"))
            self._dirty = True                        # Dijkstra once per round (_run_block), not per result
            return
        self.stats[res["op"]][st] += 1
        ps = self.pair_stats[ctx_pair(res["B_pose"])]
        side = "fwd" if res["op"] == "fwd" else "bwd"
        if st == "success" or st.startswith("fail:"):    # tests run (not redundant, not invalid): the hit rates
            ps[side + "_n"] += 1
            ps[side + "_hit"] += st == "success"
        if res.get("gap") is not None:
            ps["gap_sum"] += res["gap"]
            ps["gap_n"] += 1
        if res["op"] == "fwd":
            self._forward_result(res)
            return
        base_op = res["op"].rstrip("*").split(":")[0]
        if st == "success" or st.startswith("fail:"):
            w = self.window[step_key(base_op, ctx_pair(res["B_pose"]))]
            w.append(st == "success")
            del w[:-EXPLORE["window"]]                # adapt_steps reads only the last window
        gain = 0.0
        if st == "goal":
            # new goal states while goals are few, and any goal state in a contact mode no goal node has (the goal
            # relation with other relations holding, e.g. X gripped where it was placed): the goal's contexts are
            # where the backward search leaves the goal from
            new_raw = res.get("raw0", -1) >= 0 and all(nd.raw != res["raw0"] for nd in archive.nodes if nd.goal)
            if new_raw or self._keep_goal():
                archive.add_node(Node(res["z0"], int(res["m0"]), res["state"], res["ctrl"], res["B_pose"], res["op"],
                                      res["parent"], goal=True, D=0.0, raw=int(res.get("raw0", -1))))
                gain = 1.0
        elif st == "success":
            reached = res["reached"]
            if reached == -2:
                pair = ctx_pair(res["B_pose"])
                reached = next((k for k, nd in enumerate(archive.nodes) if nd.goal and ctx_pair(nd.B_pose) == pair), -1)
            if reached >= 0 and self._crowded(res["z0"], int(res["m0"]), ctx_pair(res["B_pose"])):
                reached = -1                          # beyond the node cap: too close to what the graph has
            if reached >= 0:
                k = archive.add_node(Node(res["z0"], int(res["m0"]), res["state"], res["ctrl"], res["B_pose"], res["op"],
                                          res["parent"]))
                archive.add_transition(k, reached, res["cost"], res["traj_z"], res["traj_m"], dt=res["dt"],
                                       stride=max(1, int(round(0.04 / res["dt"]))))
                archive.nodes[k].D = archive.nodes[reached].D + archive.edge_cost(len(archive.edges) - 1)
                gain = 1.0
        self.arms.update(res["arm"], gain, res.get("sim_steps", 0) * res.get("dt", 0.01) + EXPLORE["realize_cost_s"])

    def _forward_result(self, res: dict) -> None:
        """A forward rollout that hit the graph: its start and settled states join it, chained by their commands'
        edges (the last one to the node, or the goal, it reached)."""
        archive, gain = self.archive, 0.0
        if res["status"] == "success":
            reached = res["reached"]
            pair = ctx_pair(res["B_pose"])
            z0, m0 = res["nodes"][0][0], res["nodes"][0][1]
            if (reached >= 0 or reached == -2) and not self._crowded(z0, int(m0), pair):
                if reached == -2:                         # the goal state the rollout reached joins the goal set
                    z, m, state, ctrl, raw = res["end"]
                    reached = archive.add_node(Node(z, int(m), state, ctrl, res["B_pose"], "fwd", -1, goal=True,
                                                    D=0.0, raw=int(raw)))
                nxt = reached
                stride = max(1, int(round(0.04 / res["dt"])))
                cmds = res.get("cmds") or [None] * len(res["segs"])
                for (z, m, state, ctrl, raw), (cost, tz, tm), cmd in zip(reversed(res["nodes"]), reversed(res["segs"]),
                                                                         reversed(cmds)):
                    k = archive.add_node(Node(z, int(m), state, ctrl, res["B_pose"], "fwd", nxt, raw=int(raw)))
                    archive.add_transition(k, nxt, cost, tz, tm, dt=res["dt"], stride=stride, cmd=cmd)
                    archive.nodes[k].D = archive.nodes[nxt].D + archive.edge_cost(len(archive.edges) - 1)
                    nxt = k
                self._changed()
                gain = 1.0
        self.arms.update("fwd", gain, res.get("sim_steps", 0) * res.get("dt", CONTROL_DT) + EXPLORE["realize_cost_s"])

    def pair_summary(self) -> dict:
        """Per pair of kinds, this block's backward and forward hit rates (hits / tests run) and the mean gap from
        sampled starts to the graph: which direction of search pays, for which pair."""
        out = {}
        for pair, c in self.pair_stats.items():
            out["-".join(pair)] = {"bwd": f"{c['bwd_hit']}/{c['bwd_n']}", "fwd": f"{c['fwd_hit']}/{c['fwd_n']}",
                                   "gap": round(c["gap_sum"] / c["gap_n"], 3) if c["gap_n"] else None}
        return out

    def _crowded(self, z, mode: int, pair=None) -> bool:
        """Beyond EXPLORE['node_cap'] nodes, a new node must lie sqrt(nodes / cap) times farther than the novelty
        radius from the solved nodes of its mode and pair of kinds (the graph grows where it is sparse, not
        everywhere; a rare context, e.g. the table as Y from a stack, is not crowded out by a frequent one)."""
        cap = EXPLORE["node_cap"]
        n = len(self.archive.nodes)
        if not cap or n <= cap:
            return False
        same = [nd.z for nd in self.archive.nodes if nd.mode == mode and np.isfinite(nd.D)
                and (pair is None or ctx_pair(nd.B_pose) == tuple(pair))]
        if not same:
            return False
        d = self.prim.distance(z, np.array(same), mode).min()
        return bool(d < EXPLORE["novelty"] * self.prim.eps[mode] * np.sqrt(n / cap))

    def run_block(self, pool, rounds: int | None = None, focus=None, deadline: float | None = None) -> dict:
        """``rounds`` rounds of the asynchronous search (a round = one result per worker), then the field, the
        learned metric, the executor tests (half from failed play calls' starts) and the end states.  ``focus``:
        a predicate on failure contexts (a schema variant): directed proposals and tests use those failures.
        ``deadline``: no rounds are submitted after it, less the last executor tests' time (the first batch is)."""
        self.focus = focus
        try:
            return self._run_block(pool, rounds, deadline)
        finally:
            self.focus = None

    def _run_block(self, pool, rounds: int | None = None, deadline: float | None = None) -> dict:
        rounds = rounds or LOOP["explore_rounds"]
        n0 = len(self.archive.nodes)
        self.pair_stats = defaultdict(Counter)
        total = rounds * pool.n
        done: queue.Queue = queue.Queue()
        inflight = 0

        def submit():
            nonlocal inflight
            pool.apply_async("bep.explore.explore:test", self._task(), done.put,
                             lambda e: done.put({"error": repr(e)}))
            inflight += 1
        for _ in range(min(total, pool.n * EXPLORE["inflight_per_worker"])):
            submit()
        submitted, processed, sim = inflight, 0, 0
        stop = None if deadline is None else deadline - getattr(self, "test_s", 0.0)   # the tests fit too
        while processed < submitted:
            res = done.get()
            inflight -= 1
            if "error" in res:
                raise RuntimeError(res["error"])
            self._result(res)
            sim += res.get("sim_steps", 0)
            processed += 1
            if processed % pool.n == 0:
                adapt_steps(self.steps, self.window)
                if self._dirty:
                    self.archive.dijkstra()
                    self._dirty = False
                    self._changed()
            if submitted < total and (stop is None or time.time() < stop):
                submit()
                submitted += 1
        if self._dirty:
            self.archive.dijkstra()
            self._dirty = False
        if self.archive.prune_to(EXPLORE["node_budget"], self.prim.distance, EXPLORE["goal_share"],
                                 group=lambda nd: ctx_pair(nd.B_pose)):                   # constant size
            self.cfgs.clear()                                 # node indices changed
        self.archive.cap_edges(EXPLORE["edges_per_node"])     # and a bounded number of edges per node
        self._changed()
        field = ModeField(self.archive, self.prim, learning=True)
        self.metric = learned_metric(field, self.prim)
        self.prim.set_metric(self.metric)
        self.save()
        save_field(field, self.folder / "archive.npz", self.prim, learning=True)   # the workers' executor tests read it
        t_test = time.time()
        competence, ends = self.executor_tests(pool)
        self.test_s = time.time() - t_test
        if getattr(self, "focus", None) is None:      # a variant's tests (its own context's failures) are its own:
            self.history.append({"success": competence, "nodes": len(self.archive.nodes)})   # not the schema's record
            del self.history[:-50]                    # only the latest is read (executor.json keeps 50)
        self.save(archive=False)
        self._save_ends(ends)
        return {"target": self.target, "nodes": len(self.archive.nodes), "new_nodes": len(self.archive.nodes) - n0,
                "competence": round(competence, 3), "sim_steps": sim, "failure_starts": len(self.fail_starts),
                "pairs": self.pair_summary(), "arms": self.arms.summary()}

    def executor_tests(self, pool) -> tuple[float, list]:
        n = LOOP["exec_tests"]
        starts = [None] * n
        pool_starts = self.focus_starts()
        if pool_starts:
            share = n if getattr(self, "focus", None) is not None else n // 2      # a variant: its own failures only
            for k in range(share):
                starts[k] = pool_starts[int(self.rng.integers(len(pool_starts)))]
        tasks = [dict(spec=self.task_spec(), archive=str(self.folder / "archive.npz"), metric=self.metric,
                      seed=task_seed(self.seed_base, 29, self.n_sub, k), timeout=EXEC["timeout_s"], start=s)
                 for k, s in enumerate(starts)]
        self.n_sub += 1
        pending = pool.map_async("bep.explore.explore:exec_test", tasks)
        # meanwhile (the main process waits for the workers): the tasks' field of the new archive, compacted once
        # here for play and the solver (field_for writes it next to the archive)
        field_for(self.folder / "archive.npz", self.prim, learning=False, archive=self.archive)
        res = pending.get()
        res = [r for r in res if r["exec"] is not None]
        rate = float(np.mean([r["exec"] for r in res])) if res else 0.0
        return rate, [r for r in res if r["exec"]]

    def _save_ends(self, ends: list) -> None:
        """Successful end states (chained schemas start there), the latest LOOP['ends_per_block'] x 4 kept."""
        path = self.folder / "ends.npz"
        old_s, old_c = [], []
        if path.exists():
            with np.load(path) as f:
                old_s, old_c = list(f["states"]), list(f["ctrls"])
        S = (old_s + [e["state"] for e in ends])[-4 * LOOP["ends_per_block"]:]
        C = (old_c + [e["ctrl"] for e in ends])[-4 * LOOP["ends_per_block"]:]
        if S:
            tmp = self.folder / "ends.tmp.npz"
            np.savez_compressed(tmp, pair=np.asarray(self.prim.kinds), states=np.array(S), ctrls=np.array(C))
            tmp.replace(path)
