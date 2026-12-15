"""The relation graph of a world with N bodies: every discovered relation on every pair of bodies.

* object-object relations on every ordered pair of bodies, and between every body and the table (instance
  (r, X, "table")): r read against the table spot under X (the contact's faces: X's, and the table's top),
* hand-object relations on the hand and every body (instance (g, "hand", X)),
* object-state relations on every moving part (instance (s, part, "")),

all read through pair views (``ObjWorld.pair_view``), so a relation learned on one pair of shapes is
read identically on any other pair.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..config import EXEC, HAND, TABLE
from .geometry import Spot
from .objects import VIEW_DIM, VIEW_S
from .relations import RelationSet, hc_features


@dataclass(frozen=True)
class Inst:
    rel: str
    x: str                 # subject (HAND in hand-object relations)
    y: str


def table_spot(env, sens: np.ndarray, x: str) -> Spot:
    """The table spot under body x: the virtual support against which (r, x, TABLE) is read."""
    p = np.asarray(sens)[env.sidx[f"{x}_pos"]]
    return Spot(float(p[0]), float(p[1]), 0.0)


def relation_graph(env, R: RelationSet, sens: np.ndarray | None = None) -> set[Inst]:
    """Every discovered relation on every ordered pair of bodies, in one batched evaluation."""
    return relation_graphs(env, R, [env.sensors() if sens is None else sens])[0]


def relation_graphs(env, R: RelationSet, sens_list) -> list[set[Inst]]:
    """relation_graph of several states (sensor rows) in a single batched evaluation."""
    objs = env.cubes
    pairs = [(x, y) for x in objs for y in objs if x != y] or [(x, Spot(0.0, 0.0, 0.0)) for x in objs]  # a lone body
    n = len(pairs)
    views = np.stack([env.pair_view(np.asarray(sens_list), x, y) for x, y in pairs], axis=1).reshape(-1, VIEW_DIM)
    h = R.holds_all(views, VIEW_S)
    # hand-object relations: each body against a table spot under it, as exploration reads them (the pair view then
    # reads "X touches the table" as "X touches its support", the table or another body: ObjWorld.support_spec)
    hviews = np.stack([env.pair_view(np.asarray(sens_list), x, Spot(0.0, 0.0, 0.0, support=True))
                       for x in objs], axis=1).reshape(-1, VIEW_DIM)
    fh = hc_features(hviews, VIEW_S, rotation=False)
    hh = {r.name: r.holds_f(fh) for r in R.hc}
    first, kd = {}, getattr(env, "kinds", {})
    for k, (x, y) in enumerate(pairs):
        first.setdefault(x, k)                      # hand-object and state relations: one view per body
    outs = []
    for i in range(len(sens_list)):
        out = set()
        for k, (x, y) in enumerate(pairs):
            for r in R.cc:
                if isinstance(y, str) and h[r.name][i * n + k] and r.applies(kd.get(x), kd.get(y)):
                    out.add(Inst(r.name, x, y))
        for j, x in enumerate(objs):
            for r in R.hc:
                if hh[r.name][i * len(objs) + j] and r.applies(kd.get(x)):
                    out.add(Inst(r.name, HAND, x))
        for x, k in first.items():
            if x in getattr(env, "fixtures", {}):
                for r in R.sc:
                    if h[r.name][i * n + k] and r.applies(kd.get(x)):
                        out.add(Inst(r.name, x, ""))
        outs.append(out)
    from .relations import cc_features
    for x in objs:                                  # every body against the table
        if x in getattr(env, "fixtures", {}):
            continue
        ft = cc_features(np.stack([env.pair_view(np.asarray(s), x, table_spot(env, s, x)) for s in sens_list]),
                         VIEW_S, "AB")
        for r in R.cc:
            if r.applies(kd.get(x), "spot"):
                for i in np.flatnonzero(np.asarray(r.holds_f(ft)).reshape(-1)):
                    outs[i].add(Inst(r.name, x, TABLE))
    return outs


class BreakWatch:
    """Watched relation instances, broken only once a break has lasted EXEC['hold_s'] (as a goal is reached only
    once it has held that long): a relation read false for an instant (a body rocked by a contact, a reading
    at the edge of the relation) is not a change of the world."""

    def __init__(self, watch):
        self.watch = list(watch)
        self.since: dict = {}

    def __bool__(self) -> bool:
        return bool(self.watch)

    def broken(self, graph, t: float) -> list:
        """The watched instances absent from ``graph`` (read at time t) since at least EXEC['hold_s']."""
        out = []
        for w in self.watch:
            if w in graph:
                self.since.pop(w, None)
            elif t - self.since.setdefault(w, t) >= EXEC["hold_s"] - 1e-9:
                out.append(w)
        return out


def as_tuples(graph) -> frozenset:
    return frozenset((i.rel, i.x, i.y) for i in graph)


def object_poses(env, sens=None) -> dict[str, np.ndarray]:
    s = env.sensors() if sens is None else sens
    return {n: s[env.sidx[f"{n}_pos"]].copy() for n in env.cubes}
