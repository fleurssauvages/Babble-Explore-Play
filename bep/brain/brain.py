"""The brain: a bidirectional search over relation graphs toward a goal's literals.

* Transitions are the world model's (bep.brain.model.WorldModel: the effect models learned in play, corrected by
  real outcomes).  The search prioritizes the expected time with retries plus an estimate of the time still
  needed, the learned cost of each unmet goal literal (bep.brain.heuristic).  It grows forward from the state and
  backward from the goal through the schemas read as lifted operators (bep.brain.regression); the cheapest plan
  found is returned.  The goal is its literals (required and forbidden relation instances, the hand let go), not
  the example's whole snapshot.
* Planning is symbolic: the search runs on the schemas' effect models only, nothing is simulated before acting; a
  call that fails in reality is learned from (``observe``) and the brain plans again.
"""
from __future__ import annotations

import heapq
import time
from functools import partial

import numpy as np

from ..config import BRAIN, HAND
from .model import WorldModel, name
from .regression import Check, by_relation


class Brain:
    def __init__(self, models: dict, actions: list[tuple], goal, homes: dict, heuristic, regression):
        """heuristic: the learned literal costs (bep.brain.heuristic.LiteralCost); regression: the schemas as
        lifted operators (bep.brain.regression.Regression)."""
        self.model = WorldModel(models, actions, homes)
        self.model.keep = frozenset(tuple(i) for i in goal.require)
        self.goal, self.heuristic, self.regression = goal, heuristic, regression
        self.ops = [regression.ground(k) for k in self.model.keys]
        self.bodies = [{x, tt} if tt not in (None, "spot") else {x} for _, x, tt in self.model.keys]
        self.G0 = regression.goal_subgoal(goal)
        self.goal_check = Check(self.G0)
        self._h: dict = {}

    def h(self, s) -> float:
        """The search's estimate of the time still needed from s: the learned costs of its unmet literals."""
        out = self._h.get(s)
        if out is None:
            out = self._h[s] = self.heuristic(self.goal, s)
        return out

    # --------------------------------------------------------- search
    def search(self, s0, covered: set, *, on_expand=None):
        """(expected cost, call indices) of the cheapest plan found from s0 to the goal, alternating a forward step
        (best first on cost so far plus h) and a backward step (goal regression through the schemas' lifted
        operators, bep.brain.regression).  A forward state that satisfies a backward subgoal is a meeting point: the
        subgoal's calls are replayed from it with the effect models; a plan that reaches the goal that way (or
        through a forward state that satisfies the goal) is priced forward.  The search goes on until no open forward
        state can lead to a cheaper plan (its cost so far plus BRAIN['h_stop'] times h is no lower than the best plan's
        cost: the learned h orders the search but is no bound, it may overestimate where learning rarely went) or
        the state budget is spent.

        A call that is not ``covered`` now (no validated experience from the current state,
        bep.brain.solve.covered_calls) is not available in a planned state where its subject and target are as now
        (the instances they are the subject of, or the hand holds them by, unchanged): only a change of X or its
        target themselves (X grasped, X or the target moved) can bring a call within its experience, not a detour
        through other bodies (one grasped, or put on X)."""
        M, B = self.model, self.regression
        limit = BRAIN["max_states"]
        banned = [i for i in range(len(M.keys)) if i not in covered]
        views, avail = {}, {}

        def view(s):
            v = views.get(s)
            if v is None:
                v = views[s] = by_relation(s)
            return v

        def available(s):
            """{call: (p, s_ok, cost)} of the calls available in s."""
            out = avail.get(s)
            if out is None:
                changed = {q[2] if q[1] == HAND else q[1] for q in s ^ s0}
                out = M.expand(s)
                off = [i for i in banned if i in out and self.bodies[i].isdisjoint(changed)]
                if off:
                    out = {i: o for i, o in out.items() if i not in off}
                avail[s] = out
            return out

        g, back = {s0: 0.0}, {s0: None}
        fheap, n = [(self.h(s0), 0, 0.0, s0)], 1
        w = BRAIN["h_stop"]
        gheap, closed = [(w * self.h(s0), 0.0, 0, s0)], set()   # open states by cost so far + h_stop x h: the
        #                                                         stopping test (the learned h orders the search)
        G0 = self.G0
        checks, calls = [self.goal_check], {G0: ()}
        bheap = [(B.mean_cost * self.goal_check.unmet(s0, view(s0)), 0, 0.0, G0)]
        sub_by_lit, sub_free = {}, []             # subgoals by their required instances (those without any; the
        #                                           goal itself is checked on every forward state)
        reached, by_lit = [], {}                  # forward states expanded, by their instances
        sub_calls = [()]
        nf = nb = 0
        found = None

        def path_to(s):
            out = []
            while back[s] is not None:
                i, s = back[s]
                out.append(i)
            return out[::-1]

        def meet(s, j):
            """The plan through forward state s and subgoal j, when s satisfies it and its calls lead to the goal."""
            if checks[j].violated(s, view(s)):
                return None
            st, c = s, g[s]
            for i in sub_calls[j]:
                o = available(st).get(i)
                if o is None:
                    return None
                c += o[2]
                st = o[1]
            return (c, path_to(s) + list(sub_calls[j])) if self.goal_check.holds(st, view(st)) else None

        def better(r):
            nonlocal found
            if r is not None and (found is None or r[0] < found[0]):
                found = r

        if on_expand is not None:
            on_expand(0, limit)
        while (fheap or bheap) and nf + nb < limit:
            while fheap and fheap[0][2] != g[fheap[0][3]]:
                heapq.heappop(fheap)                      # superseded entries
            while gheap and (gheap[0][3] in closed or gheap[0][1] != g[gheap[0][3]]):
                heapq.heappop(gheap)
            if found is not None and (not gheap or gheap[0][0] >= found[0]):
                break                                     # no open forward state can lead to a cheaper plan (cost so
                #                                           far + a share of h: the learned h is no bound)
            if fheap:                                     # ---- one forward step
                _, _, c, s = heapq.heappop(fheap)
                closed.add(s)
                nf += 1
                if self.goal_check.holds(s, view(s)):
                    better((c, path_to(s)))
                else:
                    count = {}
                    for inst in s:
                        for j in sub_by_lit.get(inst, ()):
                            count[j] = count.get(j, 0) + 1
                    for j in sub_free + [j for j, k in count.items() if k == len(checks[j].pos)]:
                        better(meet(s, j))
                    reached.append(s)
                    for inst in s:
                        by_lit.setdefault(inst, set()).add(s)
                    for i, (_, s2, cost) in available(s).items():
                        c2 = c + cost
                        if c2 < g.get(s2, np.inf):
                            g[s2], back[s2] = c2, (i, s)
                            heapq.heappush(fheap, (c2 + self.h(s2), n, c2, s2))
                            heapq.heappush(gheap, (c2 + w * self.h(s2), c2, n, s2))
                            closed.discard(s2)
                            n += 1
            if bheap:                                     # ---- one backward step
                _, _, c, G = heapq.heappop(bheap)
                nb += 1
                for i, op in enumerate(self.ops):
                    G2 = None if op is None else B.regress(G, op)
                    if G2 is None or G2 in calls:
                        continue
                    calls[G2] = (i,) + calls[G]
                    j = len(checks)
                    checks.append(Check(G2))
                    sub_calls.append(calls[G2])
                    c2 = c + op["cost"]
                    heapq.heappush(bheap, (c2 + B.mean_cost * checks[j].unmet(s0, view(s0)), n, c2, G2))
                    n += 1
                    pos = G2[0]
                    for inst in pos:
                        sub_by_lit.setdefault(inst, []).append(j)
                    if not pos:
                        sub_free.append(j)
                        cands = reached
                    else:
                        cands = set.intersection(*(by_lit.get(inst, set()) for inst in pos))
                    for st in cands:
                        better(meet(st, j))
            if on_expand is not None and (nf + nb) % 16 == 0:
                on_expand(nf + nb, limit)
        self.n_found = nf + nb
        self.search_limited = found is None and nf + nb >= limit
        if on_expand is not None:
            on_expand(nf + nb, limit)
        return (np.inf, []) if found is None else found

    # --------------------------------------------------------- decide / observe
    def decide(self, rels, poses: dict, covered: set, *, on_progress=None):
        """(the first call of the cheapest plan or None, info) from the relation graph ``rels`` with the bodies at
        ``poses``; ``covered``: the calls with validated experience from here (bep.brain.solve.covered_calls)."""
        t0 = time.time()
        s0 = frozenset(rels)
        self.model.begin(poses)
        on_expand = partial(on_progress, "search") if on_progress is not None else None
        cost, path = self.search(s0, covered, on_expand=on_expand)
        keys = [self.model.keys[i] for i in path]
        info = {"plan": [name(k) for k in keys], "states": self.n_found,
                "p_first": round(float(self.model.expand(s0)[path[0]][0]), 3) if path else None,
                "state_limit_reached": self.search_limited,
                "V": round(float(cost), 1) if np.isfinite(cost) else None, "plan_s": round(time.time() - t0, 3)}
        return (keys[0] if keys else None), info

    def observe(self, rels, key: tuple, dur: float, rels2, poses, result: str, poses2) -> bool:
        """A real call from ``rels`` (bodies at ``poses``) that ended in ``rels2`` (at ``poses2``); returns its
        success."""
        return self.model.observe(rels, key, dur, rels2, poses, result, poses2)
