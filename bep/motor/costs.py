"""Spike-MPPI costs of the discovered primitives (all take rollout sensor data (N, H, ns)).

* ``LocalTargetCost``: drive the pair's relational state to one graph node (validates a backward
  proposal during exploration; the same cost tracks a node during execution by hops).
* ``PrimitiveCost``: execute a primitive on roles (X, target) in a world with N bodies: target = a
  body or a table ``Spot`` for object-object primitives, none for the others.  It is the primitive's
  field cost (or the cost of the graph node being tracked) plus two generic side-effect terms:
    keep        every relation that holds and does not involve X as subject; losing one costs as much as being
                as far from the goal as the field can express (its cap),
    leave alone every other free body: tilt (relative to the learned resting tilt) and speed.
    barrier     per step, exp(-distance / sigma) between the hand or arm and every body but X (and the target
                too unless the schema's validated paths touch it with the hand: hand_touches_target), and
                between X and every body but its target; sigma grows with the pair's closing speed (a time to
                contact, EXEC['barrier_tau']); exp(-height / sigma_table) of the hand's parts above the table.
                A pair coming into contact during a rollout costs once phi_max (Phi's weight at the last state
                times the field's cap); per step the barrier at contact costs barrier_weight x phi_max / H.
    goal        a reward on rollout steps in which the learned relation holds at rest, in units of phi_max
                (goal_reward x phi_max x the mean over steps), each step weighted by its nearness to a validated
                (robust) goal instance of the archive (goal_weight).
The barrier and the goal reward apply to either body (the native rollouts compute them too).
"""
from __future__ import annotations

import numpy as np

from collections import Counter

from ..config import CONTROL_DT, EXEC, HAND, TABLE
from ..world.geometry import Spot, quat_to_mat
from ..world.objects import VIEW_S, at_rest
from ..world.relations import CC, HC, SC, Z_OPEN, cc_features, hc_features, pair_features, sc_features, tilt_of


class LocalTargetCost:
    """sum_t d(z_t, z_target) + mode mismatch + safety (+ terminal), on the pair view of a two-body world."""

    def __init__(self, env, z_target: np.ndarray, mode_target: int, *, prim, mode_penalty: float = 0.05,
                 terminal_weight: float = 3.0) -> None:
        self.env, self.z, self.m, self.prim = env, np.asarray(z_target), int(mode_target), prim
        self.mode_penalty, self.terminal_weight = mode_penalty, terminal_weight

    def per_step(self, rel: dict) -> np.ndarray:
        if self.m == self.prim.goal_mode:
            d = self.prim.goal_gap(rel["z"], self.z)
        else:
            d = self.prim.distance(rel["z"], self.z, self.m)
        return d + self.mode_penalty * (rel["mode"] != self.m) + self.prim.safety(rel)

    def __call__(self, sens: np.ndarray) -> np.ndarray:
        c = self.per_step(self.prim.rel(self.env, sens))
        return c.sum(axis=1) + self.terminal_weight * c[:, -1]


def _leave_alone(env, sens, names, rest_tilt, w):
    """Tilt and speed of every listed body, gathered in one pass."""
    if not names:
        return 0.0
    qi = np.stack([env.sidx[f"{n}_quat"] for n in names])
    vi = np.stack([env.sidx[f"{n}_vel"] for n in names])
    tilt = tilt_of(quat_to_mat(sens[..., qi]))
    speed = np.linalg.norm(sens[..., vi], axis=-1)
    length = np.array([env.shape(n).length for n in names])
    return w * (tilt / rest_tilt + speed / length).sum(axis=-1)


def _role(n, x, target) -> str:
    """A body's role in a call: X, its target T, the hand, the table, none, or another body O."""
    if n == x:
        return "X"
    if isinstance(target, str) and n == target:
        return "T"
    if n == HAND:
        return "hand"
    if n == TABLE:
        return "table"
    return "" if not n else "O"


def free_patterns(prim, field) -> set:
    """Relation patterns (relation, role of its subject, role of its object) the schema's validated paths break on
    their way to the goal: of the solved non-goal nodes a pattern holds in, at least EXEC['keep_free'] (and
    EXEC['keep_min'] of them) have a later non-goal node on their shortest path where it no longer holds (e.g. X's
    support when X is carried to another one).  Read once per roadmap from the archived states."""
    from ..explore.primitive import ctx_pair, set_reference
    from ..world.graph import relation_graphs
    import mujoco
    rm = field.roadmap
    if getattr(rm, "_free", None) is not None:
        return rm._free
    arch, idx = rm._archive, rm._keep
    Rall = getattr(prim, "Rall", prim.R)
    tgt = "B" if prim.kind == CC and not prim.y_spot else None
    groups: dict = {}
    for i, k in enumerate(idx):
        groups.setdefault(ctx_pair(arch.nodes[k].B_pose), []).append(i)
    pats: list = [set() for _ in idx]
    for pair, members in groups.items():
        env = prim.world(pair, body="float")
        if env.nstate != arch.nodes[idx[members[0]]].state.size:
            env = prim.world(pair, body="robot")
        data = mujoco.MjData(env.model)
        sens = []
        for i in members:
            nd = arch.nodes[idx[i]]
            env.set_state(nd.state, nd.ctrl, data=data)
            sens.append(env.sensors(data))
        set_reference(env, arch.nodes[idx[members[0]]].B_pose)
        for i, g in zip(members, relation_graphs(env, Rall, sens)):
            pats[i] = {(k.rel, _role(k.x, "A", tgt), _role(k.y, "A", tgt)) for k in g}
    hold, brk = Counter(), Counter()
    succ, goal, n = rm.succ, rm.goal, len(idx)
    for i in range(n):
        if goal[i]:
            continue
        later, j = [], int(succ[i])
        while j >= 0 and not goal[j] and len(later) < n:
            later.append(j)
            j = int(succ[j])
        if j < 0 or not goal[j]:
            continue
        for p in pats[i]:
            hold[p] += 1
            brk[p] += any(p not in pats[k] for k in later)
    rm._free = {p for p, h in hold.items() if h >= EXEC["keep_min"] and brk[p] >= EXEC["keep_free"] * h}
    rm._free_stats = {p: (brk[p], h) for p, h in hold.items()}
    return rm._free


def hand_touches_target(prim, field) -> bool:
    """Whether the schema's validated paths have the moving body touch the call's target body: of the solved nodes
    (on a path to the goal, the goal included), at least EXEC['contact_free'] (and EXEC['keep_min'] of them) have
    a part of the hand in contact with it.  Without that evidence the barrier repels the hand from the target too
    (X still may touch it).  Read once per roadmap from the archived states."""
    from ..explore.primitive import ctx_pair
    import mujoco
    rm = getattr(field, "roadmap", None)
    if prim.kind != CC or getattr(prim, "y_spot", False) or rm is None or getattr(rm, "_archive", None) is None:
        return False
    if getattr(rm, "_hand_target", None) is not None:
        return rm._hand_target
    arch, idx, succ, goal, n = rm._archive, rm._keep, rm.succ, rm.goal, len(rm._keep)
    solved = []
    for i in range(n):
        j, steps = i, 0
        while j >= 0 and not goal[j] and steps < n:
            j, steps = int(succ[j]), steps + 1
        if j >= 0 and goal[j]:
            solved.append(i)
    groups: dict = {}
    for i in solved:
        groups.setdefault(ctx_pair(arch.nodes[idx[i]].B_pose), []).append(i)
    touch = 0
    for pair, members in groups.items():
        env = prim.world(pair, body="float")
        if env.nstate != arch.nodes[idx[members[0]]].state.size:
            env = prim.world(pair, body="robot")
        cols = [int(env.sidx[k][0]) for k in (f"dist_{p}_B" for p in _PARTS) if k in env.sidx]
        data = mujoco.MjData(env.model)
        for i in members:
            nd = arch.nodes[idx[i]]
            env.set_state(nd.state, nd.ctrl, data=data)
            touch += bool(cols) and bool(np.min(env.sensors(data)[cols]) <= 0.0)
    rm._hand_target = bool(touch >= EXEC["keep_min"] and touch >= EXEC["contact_free"] * max(len(solved), 1))
    rm._hand_target_stats = (touch, len(solved))
    return rm._hand_target


_PARTS = ("link6", "link7", "hand", "left_finger", "right_finger")   # the moving body's parts (those a body has)


def robust_goals(prim, field):
    """The schema's validated goal instances: the relational states of the archive's goal nodes (each kept only if it
    stayed under tilted gravity, EXPLORE['robust_*']), distinct, with the distance between instances the goal nodes
    are tracked by (goal_gap + the hand's opening, as PrimitiveCost.set_waypoint) and its scale: the median distance
    of an instance to its nearest other one (one object unit with a single instance).  None without an archive."""
    rm = getattr(field, "roadmap", None)
    if rm is None or getattr(rm, "_archive", None) is None:
        return None
    if getattr(rm, "_robust_goals", None) is not None:
        return rm._robust_goals or None
    Z = [np.asarray(nd.z, float) for nd in rm._archive.nodes if nd.goal]
    if not Z:
        rm._robust_goals = ()
        return None
    G = np.unique(np.round(np.stack(Z), 9), axis=0)
    w_open = float(prim.metric_of(prim.goal_mode)[Z_OPEN])
    scale = 1.0
    if len(G) > 1:
        D = goal_distance(prim, G[:, None], G[None], w_open)
        np.fill_diagonal(D, np.inf)
        scale = float(np.median(D.min(axis=1)))
    rm._robust_goals = (G, w_open, max(scale, 1e-6))
    return rm._robust_goals


def goal_distance(prim, z, g, w_open):
    """Distance between instances of the goal relation: the coordinates it constrains and the hand's opening."""
    return prim.goal_gap(z, g) + w_open * np.abs(np.asarray(z)[..., Z_OPEN] - np.asarray(g)[..., Z_OPEN])


def barrier_cost(sens, d_idx, t_idx, dt):
    """The barrier on rollouts (N, H, ns), unweighted: per step, exp(-distance / sigma) per pair, sigma =
    max(barrier_sigma, closing speed x barrier_tau) (the closing speed from the previous step; none on the first),
    and the table's term by height; and per rollout, whether a pair came into contact (touching at a step, apart at
    the step before).  Returns (cost (N, H), hit (N,)); PrimitiveCost weighs both by Phi's largest term."""
    c = np.zeros(sens.shape[:2])
    hit = np.zeros(sens.shape[0], bool)
    if len(d_idx):
        d = sens[..., d_idx]
        prev = np.concatenate([np.full_like(d[:, :1], np.nan), d[:, :-1]], axis=1)
        with np.errstate(invalid="ignore"):
            closing = np.where(np.isnan(prev), 0.0, np.maximum((prev - d) / dt, 0.0))
            hit = ((d <= 0.0) & (prev > 0.0)).any(axis=(1, 2))
        sig = np.maximum(EXEC["barrier_sigma"], closing * EXEC["barrier_tau"])
        c = c + np.exp(-np.maximum(d, 0.0) / sig).sum(axis=-1)
    if len(t_idx):
        h = np.maximum(sens[..., t_idx], 0.0)
        c = c + np.exp(-h / EXEC["barrier_sigma_table"]).sum(axis=-1)
    return c, hit


class _KeepInst:
    __slots__ = ("r", "kind", "x", "y")

    def __init__(self, r, kind, x, y):
        self.r, self.kind, self.x, self.y = r, kind, x, y


def _keep_view(env, sens, k):
    """(features, kind) of kept relation instance k on rollout sensor data."""
    if k.kind == SC:
        return sc_features(env.pair_view(sens, k.x, next(n for n in env.cubes if n != k.x)), VIEW_S, "A")
    if k.kind == HC:
        return hc_features(env.pair_view(sens, k.y, Spot(0.0, 0.0, 0.0)), VIEW_S, rotation=False)
    return cc_features(env.pair_view(sens, k.x, k.y), VIEW_S, "AB")


class PrimitiveCost:
    def __init__(self, env, prim, field, x: str, target,
                 keep: list, *, dt: float = CONTROL_DT):
        self.env, self.prim, self.field, self.x, self.dt = env, prim, field, x, dt
        self._target_arg = target
        self._tname = target if isinstance(target, str) else None
        self.target = prim.reference(env, x, target)
        self.keep = [k for k in keep if k.x != x and k.x != HAND]
        # bystanders: the bodies the call does not involve (not X, the target, or anything connected to them
        # through current relations); the controller keeps the arm links away from them in its null space
        tname0 = target if isinstance(target, str) else None
        involved = {x, tname0}                     # + every body connected to them through current relations
        grow = True                                # (the stack the target stands in does not repel)
        while grow:
            grow = False
            for k in keep:
                if k.x != HAND and k.y and k.y != TABLE and (k.x in involved) != (k.y in involved):
                    involved |= {k.x, k.y}
                    grow = True
        self.bystanders = [n for n in env.cubes if n not in involved]
        radius = lambda n: float(np.max(env.shape(n).half))                       # noqa: E731
        self.rep_r = np.array([radius(n) for n in self.bystanders], float)     # (controller null space)
        self._keep_all = list(keep)
        self._keep_groups: dict = {}
        for k in self.keep:
            self._keep_groups.setdefault(k.rel, []).append(k)
        tname = target if isinstance(target, str) else None
        self.others = [n for n in env.free if n not in (x, tname)]
        self.w_step = EXEC["phi_weight"] * dt * EXEC["side_effect_weight"] * EXEC["side_effects"]
        self.w_break = self.w_step * field.cap
        # the barrier: every body but X and its target repels the moving body and X (barrier_cost); the
        # target repels the moving body only, unless the schema's validated paths touch it with the hand
        # (hand_touches_target): X must come close to it (the table: its own term below, by height)
        parts = ("hand", "left_finger", "right_finger") if env.floating else ("link6", "link7", "hand", "left_finger",
                                                                             "right_finger")
        dist = []
        for n in env.cubes:
            if n not in (x, self._tname):
                dist += [int(env.sidx[f"dist_{part}_{n}"][0]) for part in parts if f"dist_{part}_{n}" in env.sidx]
                a, b = sorted((x, n))
                if f"dist_{a}_{b}" in env.sidx:
                    dist.append(int(env.sidx[f"dist_{a}_{b}"][0]))
        if self._tname is not None and self._tname in env.cubes and not hand_touches_target(prim, field):
            dist += [int(env.sidx[f"dist_{part}_{self._tname}"][0]) for part in parts
                     if f"dist_{part}_{self._tname}" in env.sidx]
        self.barrier_d = np.array(dist, int)
        self.goals = robust_goals(prim, field)          # the goal reward: near a validated goal instance (goal_weight)
        # the table's barrier: the height of every part of the moving body above it, unless a table spot is the target
        spot = self._tname is None and target is not None
        self.barrier_t = np.array([] if spot else [int(env.sidx[f"dist_{p}_table"][0]) for p in parts
                                                    if f"dist_{p}_table" in env.sidx], int)
        self.wp = None                     # waypoint (z, mode) when executing along the roadmap
        self._rel_cache = None
        self.terms = EXEC["cost_terms"]
        if self.terms is not None:         # only the listed terms (EXEC['cost_terms'])
            self.others = []
            if "barrier" not in self.terms:
                self.barrier_d = np.zeros(0, int)
            if "table" not in self.terms:
                self.barrier_t = np.zeros(0, int)
            self.w_step = EXEC["phi_weight"] * dt
            self.w_break = self.w_step * field.cap
            self.keep = []
            if "keep" in self.terms:
                free = free_patterns(prim, field)
                self.keep = [k for k in keep if (k.rel, _role(k.x, x, target), _role(k.y, x, target)) not in free]
            Rall = getattr(prim, "Rall", prim.R)
            sens0 = env.sensors()
            self.keep_inst = []            # (relation, kind, x, y as read: a table spot under the body at the start)
            for k in self.keep:
                r = Rall.get(k.rel)
                y = Spot(*np.asarray(sens0[env.sidx[f"{k.x}_pos"]])[:2], 0.0) if k.y == TABLE else k.y
                self.keep_inst.append(_KeepInst(r, r.kind, k.x, y))

    def progress_value(self, z, mode):
        return self.field.value(z, mode)

    def set_waypoint(self, z, mode: int) -> None:
        """Track one graph node, with the cost that validated the graph's edges (bep.costs.LocalTargetCost)
        plus the keep / leave-alone terms.  A goal node is tracked by its own instance of the relation and the
        hand's opening there (e.g. let go after a placement), not by where the hand rests."""
        z = np.array(z, float)
        goal_residual = int(mode) == self.prim.goal_mode
        self.wp = (z, int(mode))
        if getattr(self, "native_spec", None) is not None:
            weights = self.prim.metric_of(self.wp[1])
            self.native_spec.update(cost_type=1, wp_resid=2 if goal_residual else 0,
                                    z_target=self.wp[0], W_dist=weights,
                                    m_target=self.wp[1], mode_penalty=EXEC["hop_mode_penalty"],
                                    terminal=EXEC["hop_terminal"])
            self.native_ver = getattr(self, "native_ver", 0) + 1

    def clear_waypoint(self) -> None:
        """Back to descending the field."""
        if self.wp is None:
            return
        self.wp = None
        if getattr(self, "native_spec", None) is not None:
            self.native_spec.update(cost_type=0, wp_resid=0, terminal=EXEC["terminal_weight"])
            self.native_ver = getattr(self, "native_ver", 0) + 1

    def _terms_cost(self, sens: np.ndarray) -> np.ndarray:
        """The cost of the listed terms only (EXEC['cost_terms'])."""
        env, prim, terms = self.env, self.prim, self.terms
        views = env.pair_view(sens, self.x, self.target)
        rel = prim.rel(env, views, VIEW_S)
        mode = rel["mode"]
        horizon = sens.shape[1]
        c = np.zeros(sens.shape[:2])
        z_last, mode_last = rel["z"][:, -1], mode[:, -1]
        if self.wp is None:
            last = self.phi(z_last, mode_last) if "phi" in terms else np.zeros(len(z_last))
            w_last = EXEC["terminal_weight"] + self.dt * EXEC["phi_weight"] * horizon
        else:
            last = self._wp_progress(z_last, mode_last)
            w_last = EXEC["hop_terminal"] + horizon
        goal = prim.is_goal(rel)
        if self.keep_inst:                             # until the goal holds (that step included)
            open_ = ~np.logical_or.accumulate(goal, axis=1)
            for k in self.keep_inst:
                f = _keep_view(env, sens, k)
                if k.kind == SC:
                    res = k.r.residual_f(f)
                else:
                    res = np.minimum(k.r.residual_f(f), 1.0)
                c = c + open_ * (self.w_break * (~k.r.holds_f(f)) + self.w_step * res)
        out = c.sum(axis=1) + w_last * last + self._scaled(sens, horizon)
        if "goal" in terms:
            w = self.goal_weight(rel["z"], goal & at_rest(views, in_hand=True))
            out = out - EXEC["goal_reward"] * self.phi_max(horizon) * w.mean(axis=1)
            self.last_goal = w.mean(axis=1)
        else:
            self.last_goal = np.zeros(len(out))
        return out

    def _scaled(self, sens, horizon: int) -> np.ndarray:
        """The barrier (barrier_weight x phi_max / H per step at contact) and a pair coming into contact (phi_max)."""
        bar, hit = barrier_cost(sens, self.barrier_d, self.barrier_t, self.dt)
        P = self.phi_max(horizon)
        return EXEC["barrier_weight"] * P / horizon * bar.sum(axis=1) + P * hit

    def _wp_progress(self, z, mode):
        """The distance to the waypoint (with its mode mismatch) of states z (n, ZDIM) in modes (n,)."""
        prim, (zt, mt) = self.prim, self.wp
        if mt == prim.goal_mode:
            d = prim.goal_gap(z, zt) + prim.metric_of(mt)[Z_OPEN] * np.abs(z[:, Z_OPEN] - zt[Z_OPEN])
        else:
            d = prim.distance(z, zt, mt)
        return d + EXEC["hop_mode_penalty"] * (mode != mt)

    def goal_weight(self, z, mask) -> np.ndarray:
        """The goal reward's weight of each rollout step: 0 where ``mask`` (N, H) is off; where it is on, the weight of
        the rollout's first such step: exp(-d / scale), d its distance to the nearest validated goal instance
        (robust_goals).  How the goal is reached counts (the relation entered at its fragile edge, a grasp closed on a
        tilting body or X dropped onto the target, earns less than at the instances exploration found to stay); once
        it holds, nothing pays for reshaping it (pressing a grasped body into the table to move the grasp).  1
        without validated instances."""
        w = mask.astype(float)
        if self.goals is None or not mask.any():
            return w
        G, w_open, scale = self.goals
        rows = np.flatnonzero(mask.any(axis=1))
        first = mask[rows].argmax(axis=1)
        zs = np.asarray(z)[rows, first]
        d = goal_distance(self.prim, zs[:, None], G[None], w_open).min(axis=1)
        w[rows] *= np.exp(-d / scale)[:, None]
        return w

    def phi_max(self, horizon: int) -> float:
        """Phi's largest term: its weight at the last state times the field's cap (as far from the goal as the field
        can express).  The goal reward, the barrier and a pair coming into contact are in its units."""
        return float((EXEC["terminal_weight"] + self.dt * EXEC["phi_weight"] * horizon) * self.field.cap)

    def phi(self, z, mode):
        """The schema's Phi as the field or the map gives it (the map: its ensemble mean only)."""
        f = self.field
        return f.raw_value(z, mode) if hasattr(f, "raw_value") else f.value(z, mode)

    def __call__(self, sens: np.ndarray) -> np.ndarray:
        if self.terms is not None:
            return self._terms_cost(sens)
        env, prim = self.env, self.prim
        views = env.pair_view(sens, self.x, self.target)
        rel = prim.rel(env, views, VIEW_S)
        mode = rel["mode"]
        horizon = sens.shape[1]
        c = prim.safety(rel, self.dt) * EXEC["side_effects"]
        z_last, mode_last = rel["z"][:, -1], mode[:, -1]
        if self.wp is None:
            last = self.progress_value(z_last, mode_last)
            last = self._blend(sens[:, -1], z_last, mode_last, last)
            w_last = EXEC["terminal_weight"] + self.dt * EXEC["phi_weight"] * horizon
        else:
            last = self._wp_progress(z_last, mode_last)
            w_last = EXEC["hop_terminal"] + horizon
        for rname, ks in self._keep_groups.items():          # one batched evaluation per kept relation
            r = getattr(prim, "Rall", prim.R).get(rname)
            if r.kind == SC:
                v = np.stack([env.pair_view(sens, k.x, next(n for n in env.cubes if n != k.x)) for k in ks])
                f = sc_features(v, VIEW_S, "A")
                c = c + (self.w_break * (~r.holds_f(f)) + self.w_step * r.residual_f(f)).sum(0)
            else:
                f = cc_features(np.stack([env.pair_view(sens, k.x, k.y) for k in ks]), VIEW_S, "AB")
                res = np.minimum(r.residual_f(f), 1.0)       # (faces not approached: as far as the cutoff)
                c = c + (self.w_break * (~r.holds_f(f)) + self.w_step * res).sum(0)
        c = c + _leave_alone(env, sens, self.others, prim.R.rest_tilt, self.w_step)
        out = c.sum(axis=1) + w_last * last + self._scaled(sens, horizon)
        # the goal, rewarded wherever it holds and stays (any instance of the relation; what the hand leaves
        # alone at rest: a body still falling or rolling is not placed)
        w = self.goal_weight(rel["z"], prim.is_goal(rel) & at_rest(views, in_hand=True))
        out = out - EXEC["goal_reward"] * self.phi_max(horizon) * w.mean(axis=1)
        self.last_goal = w.mean(axis=1)            # the goal reward each rollout earned (share; the gripper's switch
        return out                                 # cost spares those that earn it: bep.motor.mppi.switch_unit)

    def _blend(self, sens, z, mode, value):
        """Phi continuous across the discrete edges of the modes (_edges): a relation not holding yet whose
        contacts all approach their faces moves Phi toward the mode with it as they close in."""
        env, R = self.env, self.prim.R
        view = env.pair_view(sens, self.x, self.target)
        feats = pair_features(view, VIEW_S)
        return self._edges(feats, R.mode(view, VIEW_S, features=feats), mode, value, z)

    def _edges(self, feats, raw, mode, value, z):
        """value + for each relation bit off whose contacts all approach their faces, the farthest at r (in units
        of the distance sensors' cutoff, Relation.residual_f) < 1: (1 - r) x (Phi in the mode with the bit -
        value).  At contact both sides agree: no jump when a relation is made or broken."""
        R = self.prim.R
        out = value.copy()
        fk = {CC: feats[0], HC: feats[1]}
        for b, name in enumerate(R.bit_names()):
            r = R.get(name.split("@")[0])
            f = fk.get(r.kind) if "@" not in name else None
            if f is None:
                continue
            sel = np.nonzero(((raw >> b) & 1) == 0)[0]
            if not len(sel):
                continue
            res = r.residual_f({k: (np.asarray(v)[sel] if np.ndim(v) else v) for k, v in f.items()})
            w = np.clip(1.0 - res, 0.0, 1.0) * (res > 0)
            keep = w > 0
            if not keep.any():
                continue
            sel, w = sel[keep], w[keep]
            m2 = self._cost_mode(raw[sel] | (1 << b))
            ch = m2 != mode[sel]
            if ch.any():
                s2 = sel[ch]
                out[s2] += w[ch] * (self.progress_value(z[s2], m2[ch]) - value[s2])
        return out

    def _cost_mode(self, raw):
        """The mode the cost uses from a raw relation mode (as prim.rel: the target relation holds -> the goal mode)."""
        return np.where((raw & self.prim.goal_mode) != 0, self.prim.goal_mode, raw)

    def rel_now(self, sens: np.ndarray) -> dict:
        """Relational state of the real scene from its sensor row; evaluated once per sensor row (the done
        test, the navigator and the progress check of a control step share it)."""
        if self._rel_cache is None or self._rel_cache[0] is not sens:
            self._rel_cache = (sens, self.prim.rel(self.env, self.env.pair_view(sens, self.x, self.target), VIEW_S))
        return self._rel_cache[1]

    def done(self, sens: np.ndarray) -> bool:
        """In the goal mode: the target relation holds (as learned: e.g. with the hand let go), after which the
        call cannot improve anything."""
        return bool(self.prim.is_goal(self.rel_now(sens)))

    def progress(self, sens: np.ndarray) -> float:
        """Field value (seconds to go) of the current state."""
        rel = self.rel_now(sens)
        return float(self.field.value(rel["z"], rel["mode"]))
