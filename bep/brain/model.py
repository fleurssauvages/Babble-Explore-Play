"""The brain's transition model: what a primitive call does to the relation graph, from the effect models.

A state is the relation graph, a frozenset of instances.  For a call (primitive, X, target) from state s, the
effect model of the primitive (bep.play.effect, learned in play) gives

    p         the probability that the call succeeds (corrected by the real outcomes seen in this task),
    s_ok      the most likely graph after a success,
    t_ok      the expected duration of a success (its geometric part read from the bodies' current poses once per
              decision, ``begin``), and t_fail that of a failure,

and the call costs its expected time until it succeeds, retrying after failures: (p t_ok + (1 - p) t_fail) / p.
Calls less likely than BRAIN['min_p'] or predicted to change nothing are not available, nor is a call onto a body
whose relation already holds (it would change nothing).  A placement on the table aims at X's own spot on the
table (bep.world.scenes.home_spots).

Learning from real calls (``observe``): the effect model of the primitive is refit with the call (weighted
BRAIN['real_weight']), and the call's real success count in that state is blended with the model's prediction
(BRAIN['real_prior'] calls of prior), so a call that keeps failing is avoided; and the graph a success really led
to (the most frequent one seen) replaces the effect model's prediction from that state.
"""
from __future__ import annotations

import numpy as np

from ..config import BRAIN
from ..play.effect import call_succeeded, displacement, made_instance


def name(key) -> str:
    t, x, tt = key
    return f"{t}({x})" if tt is None else f"{t}({x}, {tt})"


class WorldModel:
    def __init__(self, models: dict, actions: list[tuple], homes: dict):
        """models: primitive -> EffectModel (with the world's shapes set); actions: (primitive, X, target) with
        target a body, "spot" or None; homes: each body's table spot (bep.world.scenes.home_spots)."""
        self.models = models
        self.keys = [a for a in actions if a[0] in models]
        self.index = {k: i for i, k in enumerate(self.keys)}
        self.tgt = [list(homes[x]) if tt == "spot" else tt for _, x, tt in self.keys]
        made = [made_instance(models[t].prim_kind, t, x, tt) for t, x, tt in self.keys]
        self.made = [None if m is None else tuple(m) for m in made]
        self.onto = [m if tt != "spot" else None for m, (_, _, tt) in zip(self.made, self.keys)]
        self.by_prim: dict = {}                   # primitive -> its call indices, and their (X, target body)
        for i, (t, x, tt) in enumerate(self.keys):
            self.by_prim.setdefault(t, ([], []))
            self.by_prim[t][0].append(i)
            self.by_prim[t][1].append((x, tt if tt != "spot" else None))
        self.real: dict = {}                      # (state, call) -> (successes, tries) in reality
        self.real_next: dict = {}                 # (state, call) -> {graph after a success: count} in reality
        self._next: dict = {}                     # (state, call) -> graph after a success (kept across decisions)
        self._expand: dict = {}                   # state -> {call: (p, s_ok, cost)} (this decision)
        self._offset: dict = {}
        self.keep: frozenset = frozenset()        # the goal's instances: a call is priced with the risk of undoing them

    def begin(self, poses: dict) -> None:
        """A decision starts: the durations' geometric terms from the bodies' current poses, and fresh
        probabilities and costs (the models may have learned since)."""
        for t, (idx, _) in self.by_prim.items():
            m = self.models[t]
            self._offset[t] = np.array([m.time_offset(poses, self.keys[i][1], self.tgt[i]) for i in idx])
        self._expand.clear()

    def next_state(self, s: frozenset, i: int) -> frozenset:
        """The graph after a success of call i from s: the one seen most often after it in reality, else the
        effect model's prediction."""
        out = self._next.get((s, i))
        if out is None:
            seen = self.real_next.get((s, i))
            t, x, _ = self.keys[i]
            out = max(seen, key=seen.get) if seen else self.models[t].most_likely(s, x, self.tgt[i], True)
            self._next[(s, i)] = out
        return out

    def expand(self, s: frozenset) -> dict:
        """{call index: (probability, graph after a success, expected cost)} of the calls available from s."""
        out = self._expand.get(s)
        if out is not None:
            return out
        out = {}
        prior, min_p = BRAIN["real_prior"], BRAIN["min_p"]
        for t, (idx, calls) in self.by_prim.items():
            m = self.models[t]
            F = m.rel_features(s, calls)
            for i, p, t_ok in zip(idx, m.p_ok(F), m.time_ok(F, self._offset[t])):
                if self.onto[i] is not None and self.onto[i] in s:
                    continue
                n_ok, n = self.real.get((s, i), (0, 0))
                p = (p * prior + n_ok) / (prior + n)
                if p < min_p:
                    continue
                s2 = self.next_state(s, i)
                if s2 != s:
                    # the goal's instances achieved in s that the call should leave holding: each may still be
                    # undone by it (its learned persistence, bep.play.effect.EffectModel.persistence)
                    for inst in s & s2 & self.keep:
                        p *= m.persistence(inst, self.keys[i][1], self.tgt[i], True)
                    if p < min_p:
                        continue
                    out[i] = (p, s2, (p * t_ok + (1 - p) * m.t_fail) / p)
        self._expand[s] = out
        return out

    def observe(self, rels, key, dur: float, rels2, poses, result: str, poses2) -> bool:
        """A real call from ``rels`` (bodies at ``poses``) that ended in ``rels2`` (at ``poses2``): success test,
        effect model refit, real success count and outcome.  Returns success."""
        i, (t, x, _) = self.index[key], key
        m = self.models[t]
        s, s2 = frozenset(rels), frozenset(rels2)
        ok = call_succeeded(result, self.made[i], s, s2, moved=displacement(poses, poses2, x, m.shapes[x]))
        n_ok, n = self.real.get((s, i), (0, 0))
        self.real[(s, i)] = (n_ok + ok, n + 1)
        if ok:
            seen = self.real_next.setdefault((s, i), {})
            seen[s2] = seen.get(s2, 0) + 1
            self._next.pop((s, i), None)
        m.learn(s, poses, x, self.tgt[i], ok, dur, weight=BRAIN["real_weight"])
        m.learn_persistence(s, s2, x, self.tgt[i], ok, weight=BRAIN["real_weight"])
        self._next = {k: v for k, v in self._next.items() if k[1] not in self.by_prim[t][0]}    # re-predicted
        return ok
