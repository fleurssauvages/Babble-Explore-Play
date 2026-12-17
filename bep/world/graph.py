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
from .objects import VIEW_DIM, VIEW_S, VIEW_SLICES
from .relations import RelationSet, cc_features, hc_features, sc_features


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
    sens = np.asarray(sens_list)
    objs, kd = env.cubes, env.kinds
    outs = [set() for _ in range(len(sens))]

    def views(targets):                             # (states x targets, VIEW_DIM), state-major
        return np.stack([env.pair_view(sens, x, y) for x, y in targets], axis=1).reshape(-1, VIEW_DIM)

    def add(holds, ok, insts):                      # holds (states x insts,): the instances that hold and apply
        for i, j in zip(*np.nonzero(np.asarray(holds).reshape(len(sens), -1) & np.asarray(ok, bool))):
            outs[i].add(insts[j])

    pairs = [(x, y) for x in objs for y in objs if x != y] or [(x, Spot(0.0, 0.0, 0.0)) for x in objs]  # a lone body
    v = views(pairs)
    fc, fs = cc_features(v, VIEW_S), sc_features(v, VIEW_S)
    for r in R.cc:
        add(r.holds_f(fc), [isinstance(y, str) and r.applies(kd.get(x), kd.get(y)) for x, y in pairs],
            [Inst(r.name, x, y) for x, y in pairs])
    # state relations: one view per moving part
    first = {}
    for k, (x, _) in enumerate(pairs):
        first.setdefault(x, k)
    parts = [(x, k) for x, k in first.items() if x in env.fixtures]
    for r in R.sc:
        add(r.holds_f(fs).reshape(len(sens), -1)[:, [k for _, k in parts]], [r.applies(kd.get(x)) for x, _ in parts],
            [Inst(r.name, x, "") for x, _ in parts])
    # hand-object relations: each body against a table spot under it, as exploration reads them (the pair view then
    # reads "X touches the table" as "X touches its support", the table or another body: ObjWorld.support_spec)
    fh = hc_features(views([(x, Spot(0.0, 0.0, 0.0, support=True)) for x in objs]), VIEW_S, rotation=False)
    for r in R.hc:
        add(r.holds_f(fh), [r.applies(kd.get(x)) for x in objs], [Inst(r.name, HAND, x) for x in objs])
    # every free body against the table: the table spot under it (table_spot)
    free = [x for x in objs if x not in env.fixtures]
    if free and R.cc:
        tv = []
        for x in free:
            t = env.pair_view(sens, x, Spot(0.0, 0.0, 0.0))
            t[..., VIEW_SLICES["B_pos"][:2]] = sens[..., env.sidx[f"{x}_pos"][:2]]
            tv.append(t)
        ft = cc_features(np.stack(tv, axis=1).reshape(-1, VIEW_DIM), VIEW_S)
        for r in R.cc:
            add(r.holds_f(ft), [r.applies(kd.get(x), "spot") for x in free], [Inst(r.name, x, TABLE) for x in free])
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
