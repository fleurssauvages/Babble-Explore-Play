"""Spike-MPPI costs of the discovered primitives (all take rollout sensor data (N, H, ns)).

* ``LocalTargetCost``: drive the pair's relational state to one graph node (validates a backward
  proposal during exploration; the same cost tracks a node during execution by hops).
* ``PrimitiveCost``: execute a primitive on roles (X, target) in a world with N bodies: target = a
  body or a table ``Spot`` for object-object primitives, none for the others.  It is the primitive's
  field cost (or the cost of the graph node being tracked) plus two generic side-effect terms:
    keep        every relation that holds and does not involve X as subject; losing one costs as much as being
                as far from the goal as the field can express (its cap),
    leave alone every other free body: tilt (relative to the learned resting tilt) and speed.
    barrier     per step, exp(-distance / sigma) between the hand or arm and every body but X and its
                target, and between X and those bodies; exp(-height / sigma_table) of the hand's parts above
                the table (continuous: no contact term).
    goal        a reward on rollout steps in which the learned relation holds (any instance of it).
The barrier and the goal reward apply to either body (the native rollouts compute them too).
"""
from __future__ import annotations

import numpy as np

from ..config import CONTROL_DT, EXEC, HAND
from ..world.geometry import quat_to_mat
from ..world.objects import VIEW_S, at_rest
from ..world.relations import CC, HC, SC, Z_OPEN, cc_features, pair_features, sc_features, tilt_of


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
                if k.x != HAND and k.y and (k.x in involved) != (k.y in involved):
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
        # the barrier: every body but X and its target repels the moving body
        # and X by exp(-distance / sigma); the target has no barrier, since the call must come close to it
        # (the table: its own term below, by height)
        parts = ("hand", "left_finger", "right_finger") if env.floating else ("link6", "link7", "hand", "left_finger",
                                                                             "right_finger")
        dist = []
        for n in env.cubes:
            if n not in (x, self._tname):
                dist += [int(env.sidx[f"dist_{part}_{n}"][0]) for part in parts if f"dist_{part}_{n}" in env.sidx]
                a, b = sorted((x, n))
                if f"dist_{a}_{b}" in env.sidx:
                    dist.append(int(env.sidx[f"dist_{a}_{b}"][0]))
        self.barrier_d = np.array(dist, int)
        # the table's barrier: the height of every part of the moving body above it, unless a table spot is the target
        spot = self._tname is None and target is not None
        self.barrier_t = np.array([] if spot else [int(env.sidx[f"dist_{p}_table"][0]) for p in parts
                                                    if f"dist_{p}_table" in env.sidx], int)
        self.wp = None                     # waypoint (z, mode) when executing along the roadmap
        self._rel_cache = None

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

    def __call__(self, sens: np.ndarray) -> np.ndarray:
        env, prim = self.env, self.prim
        views = env.pair_view(sens, self.x, self.target)
        rel = prim.rel(env, views, VIEW_S)
        mode = rel["mode"]
        z_last, mode_last = rel["z"][:, -1], mode[:, -1]
        horizon = sens.shape[1]
        c = prim.safety(rel, self.dt) * EXEC["side_effects"]
        if self.wp is None:
            last = self.progress_value(z_last, mode_last)
            last = self._blend(sens[:, -1], z_last, mode_last, last)
            w_last = EXEC["terminal_weight"] + self.dt * EXEC["phi_weight"] * horizon
        else:
            zt, mt = self.wp
            if mt == prim.goal_mode:
                d = prim.goal_gap(z_last, zt) + prim.metric_of(mt)[Z_OPEN] * np.abs(z_last[:, Z_OPEN] - zt[Z_OPEN])
            else:
                d = prim.distance(z_last, zt, mt)
            last = d + EXEC["hop_mode_penalty"] * (mode_last != mt)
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
        if len(self.barrier_d):                        # the barrier: exp(-distance / sigma) per pair
            d = np.maximum(sens[..., self.barrier_d], 0.0)
            c = c + EXEC["barrier_weight"] * np.exp(-d / EXEC["barrier_sigma"]).sum(axis=-1)
        if len(self.barrier_t):                        # the table's barrier: exp(-height / sigma_table) per part
            h = np.maximum(sens[..., self.barrier_t], 0.0)
            c = c + EXEC["barrier_weight"] * np.exp(-h / EXEC["barrier_sigma_table"]).sum(axis=-1)
        out = c.sum(axis=1) + w_last * last
        # the goal, rewarded wherever it holds and stays (any instance of the relation; what the hand leaves
        # alone at rest: a body still falling or rolling is not placed)
        out = out - EXEC["goal_reward"] * (prim.is_goal(rel) & at_rest(views, in_hand=True)).mean(axis=1)
        return out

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
