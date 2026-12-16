"""The brains' transition model: what a primitive call does to the abstract state, from the effect models.

The abstract state is the relation graph restricted to the relations the brain can act on (its
primitives' relations) or the goal mentions, as a frozenset of instances.  For a call (primitive, X,
target) from state s, the effect model of the primitive (bep.play.effect, learned in play) gives

    p         the probability that the call succeeds (corrected by the real outcomes seen in this task),
    s_ok      the most likely graph after a success, and s_fail after a failure,
    t_ok/fail the expected durations,

so a call has two outcomes, (p, s_ok, t_ok) and (1 - p, s_fail, t_fail).  Calls less likely than
BRAIN['min_p'] or predicted to change nothing are not available, nor is a call onto a body whose relation
already holds (its goal holds before it starts: it would change nothing).  Body positions are carried along
(the effect model's pose update) only for the duration estimates.

Learning from real calls (``observe``): the effect model of the primitive is refit with the call
(weighted BRAIN['real_weight']), and the call's real success count in that state is blended with the
model's prediction (BRAIN['real_prior'] calls of prior), so a call that keeps failing is avoided; and the
graph it really led to replaces the effect model's prediction for that outcome from that state (the most
frequent one seen), so a call predicted to change what it does not is not planned with again.
"""
from __future__ import annotations

import numpy as np

from ..config import BRAIN
from ..play.effect import call_succeeded, displacement, made_instance


def name(key) -> str:
    t, x, tt = key
    return f"{t}({x})" if tt is None else f"{t}({x}, {tt})"


class WorldModel:
    def __init__(self, models: dict, actions: list[tuple], objects, goal, *, homes=None, seed: int = 0):
        """models: primitive -> EffectModel (with the world's shapes set); actions: (primitive, X, target) with
        target a body, "spot" or None; homes: each body's designated table spot (bep.world.scenes.home_spots)."""
        self.models, self.objects, self.goal = models, list(objects), goal
        self.keys = [a for a in actions if a[0] in models]
        self.homes = dict(homes or {})
        self.rng = np.random.default_rng(seed)
        self.names = self._names(goal)
        self.real: dict = {}                      # (state, call) -> (successes, tries) in reality
        self.real_next: dict = {}                 # (state, call, success) -> {graph after: count} in reality
        self._cache: dict = {}

    def _names(self, goal) -> set:
        """The relations a state keeps: every relation the effect models read (their success features and tables
        are fitted on all of them: one dropped here would read as absent while planning), and the goal's."""
        rels = {q for m in self.models.values() for q in m.cc + m.hc + m.sc}
        return set(self.models) | rels | {i[0] for i in goal.require | goal.forbid}

    def set_goal(self, goal) -> None:
        self.goal = goal
        self.names = self._names(goal)
        self._cache.clear()

    def abstract(self, rels) -> frozenset:
        return frozenset(tuple(i) for i in rels if i[0] in self.names)

    def spot(self, poses: dict, x: str) -> list[float]:
        """X's designated table spot: every placement of X on the table aims there."""
        return list(self.homes[x])

    def made(self, key) -> tuple | None:
        t, x, tt = key
        return made_instance(self.models[t].prim_kind, t, x, tt)

    def holds(self, s: frozenset, key: tuple) -> bool:
        """The call's relation already holds in s and the call is onto a body (not a table spot, where a
        placement still moves X): the call would change nothing."""
        made = self.made(key)
        return key[2] != "spot" and made is not None and tuple(made) in s

    def next_state(self, s: frozenset, key: tuple, ok: bool, predicted: frozenset) -> frozenset:
        """The graph after the call's outcome: the one seen most often after it from s in reality, else the
        effect model's prediction."""
        seen = self.real_next.get((s, key, ok))
        return max(seen, key=seen.get) if seen else predicted

    def outcomes(self, s: frozenset, poses: dict, key: tuple) -> list:
        """[(probability, next state, duration, next poses)] of a call from s: success first, then failure;
        [] when the call is unavailable."""
        ck = (s, key)
        if ck in self._cache:
            return self._cache[ck]
        t, x, tt = key
        m = self.models[t]
        tgt = self.spot(poses, x) if tt == "spot" else tt
        out = []
        if self.holds(s, key):
            self._cache[ck] = out
            return out
        p = m.p_ok(s, poses, x, tgt)
        n_ok, n = self.real.get(ck, (0, 0))
        p = (p * BRAIN["real_prior"] + n_ok) / (BRAIN["real_prior"] + n)
        if p >= BRAIN["min_p"]:
            s_ok = self.next_state(s, key, True, self.abstract(m.most_likely(s, self.objects, x, tgt, True)))
            if s_ok != s:
                s_fail = self.next_state(s, key, False, self.abstract(m.most_likely(s, self.objects, x, tgt, False)))
                out = [(p, s_ok, m.time(s, poses, x, tgt, True), m.update_poses(s, s_ok, poses, x, tgt, True)),
                       (1.0 - p, s_fail, m.time(s, poses, x, tgt, False),
                        m.update_poses(s, s_fail, poses, x, tgt, False))]
        self._cache[ck] = out
        return out

    def expected_cost(self, outs) -> float:
        """Expected time until the call succeeds, retrying after failures: (p t_ok + (1 - p) t_fail) / p."""
        (p, _, t_ok, _), (_, _, t_fail, _) = outs
        return (p * t_ok + (1 - p) * t_fail) / p

    def observe(self, rels, key, dur: float, rels2, poses, result: str, spot=None, poses2=None) -> bool:
        """A real call: success test, effect model refit, real success count.  Returns success.  ``poses``: the
        bodies' positions at the call's start; ``poses2``: after it (X must have moved, bep.play.effect)."""
        t, x, tt = key
        moved = None
        if poses is not None and poses2 is not None and x in poses and x in self.models[t].shapes:
            moved = displacement(poses, poses2, x, self.models[t].shapes[x])
        ok = call_succeeded(result, self.made(key), rels, rels2, moved=moved)
        s = self.abstract(rels)
        n_ok, n = self.real.get((s, key), (0, 0))
        self.real[(s, key)] = (n_ok + ok, n + 1)
        nxt = self.real_next.setdefault((s, key, bool(ok)), {})
        s2 = self.abstract(rels2)
        nxt[s2] = nxt.get(s2, 0) + 1
        tgt = None if tt is None else (list(spot) if tt == "spot" and spot is not None else tt)
        if poses is not None:
            self.models[t].learn(s, poses, x, tgt, ok, dur, weight=BRAIN["real_weight"])
        self._cache.clear()                      # the success model changed everywhere
        return ok
