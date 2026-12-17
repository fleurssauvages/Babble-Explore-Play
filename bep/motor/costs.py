"""Spike-MPPI cost of a schema call: ``PrimitiveCost``, evaluated on the rollouts in C++ (bep.motor.native).

A call executes a primitive on roles (X, target) in a world with N bodies: target = a body or a table ``Spot``
for object-object primitives, none for the others.  The cost has three terms:
    phi         the schema's Phi (the cost-to-go map's ensemble mean, or its field) at the rollout's last state,
                weighted by EXEC['terminal_weight'] + dt x EXEC['phi_weight'] x H; that weight times the field's
                cap is phi_max, the unit of the other terms.  After a stall, the distance to a graph node
                replaces it (set_waypoint).
    goal        a reward on rollout steps in which the learned relation holds at rest: goal_reward x phi_max x
                the mean over steps, weighted by how near the rollout enters the goal to a validated (robust)
                goal instance of the archive (max over instances of weight x exp(-d / scale), robust_goals; the
                weight: the instance's learned persistence, bep.explore.goal_quality.goal_weights).
    barrier     per step, exp(-distance / sigma) between the hand or arm and every body but X (and the target
                too unless the schema's validated paths touch it with the hand: hand_touches_target), and
                between X and every body but its target; sigma grows with the pair's closing speed (a time to
                contact, EXEC['barrier_tau']); per step the barrier at contact costs barrier_weight x phi_max / H,
                and a pair coming into contact during a rollout costs phi_max once.
The real-state checks (the goal holding at rest, Phi for the stall test) are read here in Python.
"""
from __future__ import annotations

import numpy as np

from ..config import CONTROL_DT, EXEC
from ..explore.goal_quality import goal_weights
from ..world.objects import VIEW_S, at_rest
from ..world.relations import CC, Z_OPEN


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


def robust_goals(prim, field, pair=None):
    """The schema's validated goal instances: the relational states of the archive's goal nodes (each kept only if it
    stayed under tilted gravity, EXPLORE['robust_*']), distinct, with the distance between instances the goal nodes
    are tracked by (goal_gap + the hand's opening, as PrimitiveCost.set_waypoint) and its scale: the median distance
    of an instance to its nearest other one (one object unit with a single instance).  None without an archive.
    ``pair``: the call's kinds (X, Y); an object-object schema's instances are those of the same pair (z is in
    Y's units: a placement on the table's spot is not one on a cube), all of them when the pair has none."""
    from ..explore.primitive import ctx_pair
    rm = getattr(field, "roadmap", None)
    if rm is None or getattr(rm, "_archive", None) is None:
        return None
    cache = getattr(rm, "_robust_goals", None)
    if not isinstance(cache, dict):                     # per pair (a field cached before keeps a single set)
        cache = rm._robust_goals = {}
    key = tuple(pair) if pair is not None and prim.kind == CC else None
    if key in cache:
        return cache[key] or None
    nodes = [nd for nd in rm._archive.nodes if nd.goal]
    if key is not None:
        nodes = [nd for nd in nodes if ctx_pair(nd.B_pose) == key] or nodes
    Z = [np.asarray(nd.z, float) for nd in nodes]
    if not Z:
        cache[key] = ()
        return None
    G = np.unique(np.round(np.stack(Z), 9), axis=0)
    w_open = float(prim.metric_of(prim.goal_mode)[Z_OPEN])
    scale = 1.0
    if len(G) > 1:
        D = goal_distance(prim, G[:, None], G[None], w_open)
        np.fill_diagonal(D, np.inf)
        scale = float(np.median(D.min(axis=1)))
    cache[key] = (G, w_open, max(scale, 1e-6))
    return cache[key]


def goal_distance(prim, z, g, w_open):
    """Distance between instances of the goal relation: the coordinates it constrains and the hand's opening."""
    return prim.goal_gap(z, g) + w_open * np.abs(np.asarray(z)[..., Z_OPEN] - np.asarray(g)[..., Z_OPEN])


class PrimitiveCost:
    def __init__(self, env, prim, field, x: str, target, *, dt: float = CONTROL_DT):
        from .native.bridge import attach
        self.env, self.prim, self.field, self.x, self.dt = env, prim, field, x, dt
        self.target = prim.reference(env, x, target)
        tname = target if isinstance(target, str) else None
        # the barrier: every body but X and its target repels the moving body and X; the target repels the moving
        # body only, unless the schema's validated paths touch it with the hand (hand_touches_target): X must come
        # close to it
        dist = []
        for n in env.cubes:
            if n not in (x, tname):
                dist += [int(env.sidx[f"dist_{p}_{n}"][0]) for p in _PARTS if f"dist_{p}_{n}" in env.sidx]
                a, b = sorted((x, n))
                if f"dist_{a}_{b}" in env.sidx:
                    dist.append(int(env.sidx[f"dist_{a}_{b}"][0]))
        if tname is not None and tname in env.cubes and not hand_touches_target(prim, field):
            dist += [int(env.sidx[f"dist_{p}_{tname}"][0]) for p in _PARTS if f"dist_{p}_{tname}" in env.sidx]
        self.barrier_d = np.array(dist, int)
        pair = (env.kinds[x], env.kinds[tname] if tname in env.kinds else "spot")
        self.goals = robust_goals(prim, field, pair)    # the goal reward: near a validated goal instance of the pair,
        self.goal_w = goal_weights(prim, self.goals[0], pair) if self.goals is not None else None   # each weighted
        # by how likely it is to persist (bep.explore.goal_quality; 1 without a model)
        self.wp = None                     # waypoint (z, mode) when executing along the roadmap
        self.last_goal = None              # the goal reward's share each rollout of the last evaluation earned
        self._now = None
        attach(self)

    def set_waypoint(self, z, mode: int) -> None:
        """Track one graph node (a stall's recovery along the validated graph): Phi is replaced by the distance
        to the node with its mode mismatch (EXEC['hop_mode_penalty'], weight EXEC['hop_terminal'] + H).  A goal
        node is tracked by its own instance of the relation and the hand's opening there (e.g. let go after a
        placement), not by where the hand rests."""
        self.wp = (np.array(z, float), int(mode))

    def clear_waypoint(self) -> None:
        """Back to descending the field."""
        self.wp = None

    def phi_max(self, horizon: int) -> float:
        """Phi's largest term: its weight at the last state times the field's cap (as far from the goal as the field
        can express).  The goal reward, the barrier and a pair coming into contact are in its units."""
        return float((EXEC["terminal_weight"] + self.dt * EXEC["phi_weight"] * horizon) * self.field.cap)

    def phi(self, z, mode):
        """The schema's Phi as the rollouts read it: the field, or the map's ensemble mean."""
        f = self.field
        return f.raw_value(z, mode) if hasattr(f, "raw_value") else f.value(z, mode)

    def now(self, sens: np.ndarray) -> tuple:
        """(pair view, relational state) of the real scene from its sensor row, computed once per row (the done
        test, the navigator and the progress check of a control step share it)."""
        if self._now is None or self._now[0] is not sens:
            view = self.env.pair_view(sens, self.x, self.target)
            self._now = (sens, view, self.prim.rel(self.env, view, VIEW_S))
        return self._now[1:]

    def done(self, sens: np.ndarray) -> bool:
        """The goal holds (the target relation, as learned: e.g. with the hand let go) and stays: what the hand
        leaves alone is at rest."""
        view, rel = self.now(sens)
        return bool(self.prim.is_goal(rel)) and bool(at_rest(view, in_hand=True))
