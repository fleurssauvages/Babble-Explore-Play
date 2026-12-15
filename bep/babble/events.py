"""Events: what a motor command changed, as discrete indicators only, and the relations they make.

An *event* is the change between two settled states (bep.babble.probe): the settled state before a command
and the settled state after it.  It is read for every ordered pair of bodies (X, Y) through the pair views
(bep.world.objects.ObjWorld.pair_view), as a key made of discrete indicators only:

* contact flags, before -> after (keys are factored: one key per factor of the state the event changed): how many fingers touch X (0, 1, 2: the gripper's two fingers are
  interchangeable), the hand touches X, X touches Y, X touches the table, Y touches the table, the hand
  touches Y.  The key holds the flags that changed, with their new value;
* how X moved during the command: it followed the hand, it tipped, it moved otherwise, or it stayed still;
* whether a moving part's joint moved, and which way.

Keys are not chosen in advance: every key observed often enough is a candidate.  A candidate is kept when
the hand caused it (the hand touched X or Y around the command) and it is reproducible: in some
precondition context (the settled flags before the command and a discrete class of the command) raises its
odds well above its odds outside that context, beyond chance (``EVENTS['lift']``, ``EVENTS['alpha']``), as
infants keep the effects that are contingent on their own actions.  A key or relation kept before stays with
relaxed counts (hysteresis: the event store is a sliding window).

Relations are read from the kept keys by which pair of roles the change concerns:

* X now touches Y (object-object): once the hand can cause that contact (the key is kept), the relation is
  read from every scene at rest after the hand let go and withdrew in which X touches Y (what stays when
  let go), grouped by the faces of the contact (X's face, Y's face: bep.world.relations.contact faces, up to
  the bodies' symmetries); the bodies' own supports are not part of the relation (they are each body's
  relation with the table);
* X followed the hand (hand-object): the settled states after every event of a kept key in which X followed
  the hand, grouped by the faces of X its parts touch (left finger, right finger, palm); each relation's
  persistence is how often it still holds after a move of the hand from a state where it holds (what the
  hand can carry);

A face entry no relation needs to tell the stored states apart becomes "any" (Occam).
* a joint moved (object-state): the joint values reached, per direction.

Mirror keys (the same events seen with X and Y exchanged) are merged, keeping the order in which X is the
body that moved.

Every probe also feeds babble's Go-Explore memory (bep.babble.cells): the cell of each settled state, and the
physical state the archive may restart from.
"""
from __future__ import annotations

from collections import Counter, defaultdict

import numpy as np
from scipy.spatial import cKDTree

from ..config import BABBLE, EVENTS, PROBE
from ..world.geometry import characteristic_length, quat_to_mat
from ..world.objects import TYPES, VIEW_DIM, VIEW_S, at_rest, pair_world
from ..world.relations import (CC, CC_FLAGS, FACE_ANY, HC, SC, Relation, RelationSet, canonical_faces, cc_features,
                               hc_features, tilt_of)
from .cells import Cells

FLAGS = ("fingers", "hand", "xy", "xt", "yt", "hy")
ORDERS = (("A", "B"), ("B", "A"))


# ------------------------------------------------------------------ helpers
def lower_mode(x: np.ndarray, bins: int = 256) -> np.ndarray:
    """Values below Otsu's threshold (resting objects are upright or lying on a side: keep the
    undisturbed mode)."""
    h, edges = np.histogram(x, bins=bins)
    c = 0.5 * (edges[1:] + edges[:-1])
    w0 = np.cumsum(h)
    w1 = w0[-1] - w0
    m0 = np.cumsum(h * c) / np.maximum(w0, 1)
    m1 = ((h * c).sum() - np.cumsum(h * c)) / np.maximum(w1, 1)
    t = c[int(np.argmax(w0 * w1 * (m0 - m1) ** 2))]
    return x[x <= t]


def membership_radius(X: np.ndarray) -> float:
    if len(X) < 3:
        return 0.1
    d, _ = cKDTree(X).query(X, k=2)
    return float(max(0.08, 1.5 * np.quantile(d[:, 1], 0.95)))


# ------------------------------------------------------------------ indicators
def flags(v: np.ndarray) -> np.ndarray:
    """(..., 6) integer contact flags of pair views (FLAGS order)."""
    S = VIEW_S
    fingers = (v[..., S.lf_A] > 0).astype(int) + (v[..., S.rf_A] > 0).astype(int)
    return np.stack([fingers, v[..., S.hand_A] > 0, v[..., S.A_B] > 0, v[..., S.A_table] > 0,
                     v[..., S.B_table] > 0, v[..., S.hand_B] > 0], axis=-1).astype(int)


def _tilt(v):
    return tilt_of(quat_to_mat(v[..., VIEW_S.A_quat]))


def motion(v0, v1, s0, s1) -> np.ndarray:
    """How X moved during a command (start view v0, end view v1; settled views s0, s1 for the tilt):
    0 still, 1 moved, 2 tipped, 3 followed the hand."""
    S = VIEW_S
    L = characteristic_length(v0[..., S.A_ext])
    dE = v1[..., S.ee_pos] - v0[..., S.ee_pos]
    dX = v1[..., S.A_pos] - v0[..., S.A_pos]
    nE = np.linalg.norm(dE, axis=-1)
    follows = (nE > EVENTS["moved"] * L) & ((dX * dE).sum(-1) >= EVENTS["follow_frac"] * nE * nE)
    moved = np.linalg.norm(dX, axis=-1) > EVENTS["moved"] * L
    tipped = np.abs(_tilt(s1) - _tilt(s0)) > EVENTS["tipped"]
    return np.where(follows, 3, np.where(tipped, 2, np.where(moved, 1, 0)))


MOTION = ("still", "moved", "tipped", "follows")


def joint_dir(s0, s1) -> np.ndarray:
    from ..world.relations import joint_norm
    dq = joint_norm(s1, VIEW_S, "A") - joint_norm(s0, VIEW_S, "A")
    art = s1[..., VIEW_S.A_art] > 0
    return np.where(art & (dq > PROBE["joint_motion_min"]), 1, np.where(art & (dq < -PROBE["joint_motion_min"]), -1, 0))


def key_of(f0, f1, mo, jd) -> str | None:
    """The discrete key of one event (None: nothing changed and X stayed still)."""
    changed = [f"{FLAGS[i]}={int(f1[i])}" for i in range(len(FLAGS)) if f0[i] != f1[i]]
    if not changed and mo == 0 and jd == 0:
        return None
    return "|".join(changed + [MOTION[mo]] + ([f"joint{'+' if jd > 0 else '-'}"] if jd else []))


def factor_keys(f0, f1, mo, jd) -> list[str]:
    """The event's effect on each factor of the state it changed (factored effects): X-Y contact, X's support
    (with how X moved), the grip on X, Y's support, the hand on Y, a joint; X moving without any of its
    contacts changing (pushed, tipped) is an effect of its own."""
    out = []
    if f0[2] != f1[2]:
        out.append(f"xy={int(f1[2])}")
    if f0[3] != f1[3]:
        out.append(f"xt={int(f1[3])}|{MOTION[mo]}")
    if f0[0] != f1[0] or f0[1] != f1[1]:
        out.append(f"fingers={int(f1[0])}|hand={int(f1[1])}")
    if f0[4] != f1[4]:
        out.append(f"yt={int(f1[4])}")
    if f0[5] != f1[5]:
        out.append(f"hy={int(f1[5])}")
    if jd:
        out.append(f"joint{'+' if jd > 0 else '-'}")
    if mo and f0[2] == f1[2] and f0[3] == f1[3]:
        out.append(f"X:{MOTION[mo]}")
    return out


def cell_of(v: np.ndarray) -> list[str]:
    """Go-Explore cells of settled pair views v (N, VIEW_DIM) (bep.babble.cells; never a symbol): the contact
    flags; X's position relative to Y in contact units, binned by one unit horizontally (folded: |x|, |y|) and
    half a unit vertically; the hand's position relative to X in X's half extents, binned by one unit (folded:
    |x|, |y|); positions clipped to +-BABBLE['cell_clip'] bins; the gripper's opening relative to X's grasp
    width, cut at BABBLE['cell_open'] (narrower than X, about X's width, wider)."""
    v = np.atleast_2d(v)
    f = flags(v)
    c = BABBLE["cell_clip"]
    p = cc_features(v, VIEW_S, "AB")["p"]
    h = hc_features(v, VIEW_S, rotation=False)
    bx = np.clip(np.round(np.stack([np.abs(p[:, 0]), np.abs(p[:, 1]), 2 * p[:, 2]], 1)), -c, c).astype(int)
    bh = np.clip(np.round(np.stack([np.abs(h["p"][:, 0]), np.abs(h["p"][:, 1]), h["p"][:, 2]], 1)), -c, c).astype(int)
    w = np.digitize(h["width"], BABBLE["cell_open"])
    return ["".join(map(str, f[i])) + ":" + ",".join(map(str, bx[i])) + ":" + ",".join(map(str, bh[i])) + f":{w[i]}"
            for i in range(len(v))]


def body_views(env, sens) -> dict:
    """Each body's pair view (X = the body, Y = any other: only X's fields are read) of sensors (..., S)."""
    names = env.cubes
    return {n: env.pair_view(sens, n, names[1] if n == names[0] else names[0]) for n in names}


def focus_pair(env, sens) -> tuple[str, str]:
    """The pair the hand acts on in a scene state: X the body the hand touches (else the nearest to the pinch
    point, in X's sizes), Y the body nearest X (in their joint sizes)."""
    S = VIEW_S
    bv = body_views(env, sens)
    def size(v):
        return float(characteristic_length(v[S.A_ext]))
    touch = {n: bool(v[S.lf_A] > 0 or v[S.rf_A] > 0 or v[S.hand_A] > 0) for n, v in bv.items()}
    d_hand = {n: float(np.linalg.norm(v[S.A_pos] - v[S.ee_pos])) / size(v) for n, v in bv.items()}
    x = min(bv, key=lambda n: (not touch[n], d_hand[n]))
    px, lx = bv[x][S.A_pos], size(bv[x])
    y = min((n for n in bv if n != x), key=lambda n: float(np.linalg.norm(bv[n][S.A_pos] - px)) / (lx + size(bv[n])))
    return x, y


def scene_cell(env, sens) -> str:
    """The cell of a scene state: the cell of its focus pair (cell_of) and how many bodies are off the table."""
    x, y = focus_pair(env, sens)
    up = sum(int(v[VIEW_S.A_table] <= 0) for v in body_views(env, sens).values())
    return f"{cell_of(env.pair_view(sens, x, y))[0]}:{up}"


def involved(env, sets, starts, ends) -> list[str]:
    """The bodies the probe's hand concerned: touched by the hand, or moved (by more than EVENTS['moved'] of
    their size) between its settled states."""
    S = VIEW_S
    out = []
    for n in env.cubes:
        other = env.cubes[1] if n == env.cubes[0] else env.cubes[0]
        vs = env.pair_view(np.concatenate([sets, starts, ends]), n, other)
        touch = ((vs[:, S.lf_A] > 0) | (vs[:, S.rf_A] > 0) | (vs[:, S.hand_A] > 0)).any()
        p = vs[:len(sets), S.A_pos]
        moved = np.linalg.norm(p - p[0], axis=1).max() > EVENTS["moved"] * characteristic_length(vs[0, S.A_ext])
        if touch or moved:
            out.append(n)
    return out


def command_class(kind: str, dE) -> str:
    """A discrete class of the motor command (the action half of a precondition context)."""
    if kind != "move":
        return kind
    n = float(np.linalg.norm(dE))
    if n < 1e-6:
        return "move-none"
    return "move-up" if dE[2] > 0.3 * n else ("move-down" if dE[2] < -0.3 * n else "move-flat")


# ------------------------------------------------------------------ the event store
VIEW_DTYPE = np.float32            # stored pair views (memory: the store holds tens of thousands of probes)


class Rows(dict):
    """The event store's columns (name -> array, one row per command and role order).  The settled views are
    stored once per probe and role order, in ``views`` (the settled start, the settled state after each
    command, the rest after letting go); "v_pre", "v_set" and "v_rest" are read through the rows' indices
    into it.  The view at a command's start and end is kept only where probes.npz writes it (``i_start``,
    ``i_end``: -1 elsewhere), with ``touch_end`` (the hand touched X or Y at the end of the command)."""
    VIRTUAL = {"v_pre": "i_pre", "v_set": "i_set", "v_rest": "i_rest"}
    INDEX = ("i_pre", "i_set", "i_rest", "i_start", "i_end")      # columns indexing ``views`` (-1: none)

    def __init__(self, *a, views=None, **kw):
        super().__init__(*a, **kw)
        self.views = np.zeros((0, VIEW_DIM), VIEW_DTYPE) if views is None else views

    def __getitem__(self, k):
        if k in Rows.VIRTUAL:
            return self.views[dict.__getitem__(self, Rows.VIRTUAL[k])]
        return dict.__getitem__(self, k)

    def __contains__(self, k):
        return dict.__contains__(self, Rows.VIRTUAL.get(k, k))

    def select(self, i) -> "Rows":
        """The rows i (a slice, mask or indices), sharing the stored views."""
        return Rows({k: v[i] for k, v in self.items()}, views=self.views)

    def view(self, k: str, i):
        """Column k at row(s) i, without reading the whole column."""
        if k in Rows.VIRTUAL:
            return self.views[dict.__getitem__(self, Rows.VIRTUAL[k])[i]]
        return dict.__getitem__(self, k)[i]


class Events:
    """Every probe's commands, read as events for each ordered pair of the bodies it concerned (rows)."""

    def __init__(self):
        self.recs: list[dict] = []
        self.rows: Rows = Rows()
        self.cells = Cells()

    def add(self, recs: list[dict]) -> None:
        base = len(self.recs)
        for k, r in enumerate(recs):
            r["uid"] = base + k
        self.recs += recs
        for r, cells in zip(recs, self._rows(recs)):
            if cells is not None:
                self.cells.visit(cells, r["commands"], None if "world" in r else r["pair"], r.get("origin"))
        self.cells.forget()
        for r in recs:
            _compact(r)

    def __setstate__(self, state: dict) -> None:
        """Event stores pickled in the earlier layout (every view per row, raw snapshots in the records) are
        converted: their settled views stored once per probe and role order, their records compacted (the raw
        snapshots may come from another sensor layout: the stored views are used, not rebuilt).  Stores from
        before the cell archive start with an empty one (their records' physical states are dropped)."""
        self.__dict__.update(state)
        if not isinstance(self.rows, Rows):
            self.rows = _convert_rows(self.rows)
        if dict.__contains__(self.rows, "v_start"):
            self.rows = _slim_rows(self.rows)
        dict.pop(self.rows, "cell", None)
        if "cells" not in state:
            self.cells = Cells()
        for r in self.recs:
            _compact(r)

    def _rows(self, recs) -> list:
        """Per command and ordered pair: views, flags, motion, key (appended to self.rows).  A probe of a scene
        (``world``) is read for every ordered pair with a body the hand concerned (``involved``) or whose bodies
        touch in one of its settled states or at its rest, the orders of a pair next to each other (order o and o ^ 1 are mirrors); a probe of a two-body world for (A, B) and
        (B, A).  Returns, per probe, the cells of its settled states (None: a probe without commands)."""
        from ..world.scenes import scene_world
        new = defaultdict(list)
        views, n_views = [], len(self.rows.views)
        cells_out = []
        for r in recs:
            cmds = r["commands"]
            if not cmds:
                cells_out.append(None)
                continue
            sets = np.array([r["s_init"]] + [c["s_set"] for c in cmds])
            st = np.array([c["s_start"] for c in cmds])
            en = np.array([c["s_end"] for c in cmds])
            rest = r["s_rest"]
            if "world" in r:
                env = scene_world(r["world"])
                cells_out.append([scene_cell(env, s) for s in sets])
                bodies = involved(env, sets, st, en)
                states = np.concatenate([sets, rest[None]])
                orders = [o for i, a in enumerate(env.cubes) for b in env.cubes[i + 1:]
                          if a in bodies or b in bodies or (env.pair_view(states, a, b)[:, VIEW_S.A_B] > 0).any()
                          for o in ((a, b), (b, a))]
            else:
                env = pair_world(*r["pair"])
                cells_out.append(cell_of(env.pair_view(sets, "A", "B")))
                orders = ORDERS
            for o, (x, y) in enumerate(orders):
                vs = env.pair_view(sets, x, y)
                v0, v1 = env.pair_view(st, x, y), env.pair_view(en, x, y)
                vr = env.pair_view(rest, x, y)
                f = flags(vs).astype(np.int8)
                mo = motion(v0, v1, vs[:-1], vs[1:])
                jd = joint_dir(vs[:-1], vs[1:])
                pair = (env.kinds[x], env.kinds[y]) if "world" in r else \
                    (tuple(r["pair"]) if o == 0 else tuple(r["pair"][::-1]))
                base = n_views                                  # vs[0..n], then the rest view
                views += [vs, vr[None]]
                n_views += len(vs) + 1
                touch_end = hand_touch(v1)
                for j in range(len(cmds)):
                    new["uid"].append(r["uid"])
                    new["cmd"].append(j)
                    new["order"].append(o)
                    new["pair"].append(pair)
                    new["kind"].append(cmds[j]["kind"])
                    new["reset"].append(cmds[j]["reset"])
                    new["f0"].append(f[j])
                    new["f1"].append(f[j + 1])
                    new["mo"].append(int(mo[j]))
                    new["jd"].append(int(jd[j]))
                    new["key"].append(key_of(f[j], f[j + 1], int(mo[j]), int(jd[j])))
                    new["i_pre"].append(base + j)
                    new["i_set"].append(base + j + 1)
                    new["i_rest"].append(base + len(vs))
                    # the command's start / end view, only where probes.npz writes it (save_probes)
                    kind, start, end = cmds[j]["kind"] == "move", -1, -1
                    if kind and mo[j] == 3:                     # X followed the hand
                        views.append(v0[j][None]); start = n_views; n_views += 1
                    elif kind and (f[j][1] or f[j + 1][1]):
                        views.append(v1[j][None]); end = n_views; n_views += 1
                    new["i_start"].append(start)
                    new["i_end"].append(end)
                    new["touch_end"].append(bool(touch_end[j]))
                    dE = v1[j][VIEW_S.ee_pos] - v0[j][VIEW_S.ee_pos]
                    new["dEz"].append(float(dE[2]))
                    new["cmdc"].append(command_class(cmds[j]["kind"], dE))
                    new["factors"].append(tuple(factor_keys(f[j], f[j + 1], int(mo[j]), int(jd[j]))))
        rows = self.rows
        for k, v in new.items():
            if k in ("key", "pair", "kind", "cmdc", "factors"):
                arr = np.empty(len(v), dtype=object)
                arr[:] = v
            else:
                arr = np.array(v, dtype=COLUMN_DTYPES.get(k))
            dict.__setitem__(rows, k, arr if not dict.__contains__(rows, k)
                             else np.concatenate([dict.__getitem__(rows, k), arr]))
        if views:
            rows.views = np.concatenate([rows.views] + [v.astype(VIEW_DTYPE) for v in views])
        return cells_out

    def __len__(self):
        return len(self.rows.get("key", []))

    def trim(self, max_probes: int) -> None:
        """Keep ``max_probes`` probes (and their rows and views): memory over long runs.  The most recent half
        stays as it is; of the older probes, those whose events are rarest in the store are kept (a probe's
        value: the mean over its rows of 1 / the count of the row's event key), so a rare event is not forgotten as fast as a common one
        (a reservoir stratified by event)."""
        n = len(self.recs)
        if n <= max_probes:
            return
        uid = dict.__getitem__(self.rows, "uid").astype(np.int64)
        keys = np.array([str(k) for k in self.rows["key"]])     # (a command with no event: key None)
        _, inv, cnt = np.unique(keys, return_inverse=True, return_counts=True)
        value, size = np.zeros(n), np.zeros(n)
        np.add.at(value, uid, 1.0 / cnt[inv])
        np.add.at(size, uid, 1.0)
        value /= np.maximum(size, 1.0)                       # per row kept: memory is rows, not probes
        recent = max_probes // 2
        old = np.arange(n - recent)
        best = old[np.lexsort((old, -value[old]))][:max_probes - recent]      # rarest first, then the latest
        kept = np.zeros(n, bool)
        kept[best] = True
        kept[n - recent:] = True
        newid = np.cumsum(kept) - 1
        self.rows = rows = self.rows.select(kept[uid])
        _repack_views(rows)                                  # only the views the kept rows index
        dict.__setitem__(rows, "uid", newid[dict.__getitem__(rows, "uid").astype(np.int64)].astype(COLUMN_DTYPES["uid"]))
        self.recs = [r for k, r in enumerate(self.recs) if kept[k]]
        for k, r in enumerate(self.recs):
            r["uid"] = k
        if getattr(self, "_seen", None) is not None:
            self._seen_upto = len(self)                      # the counts stay (novelty: what was seen)

    def novelty(self, start: int) -> float:
        """Share of the events since row ``start`` whose key had been seen fewer than min_members times before
        them (what is still new).  The counts are kept between calls (``_seen`` up to row ``_seen_upto``);
        trimmed rows stay counted (they were seen)."""
        keys = self.rows["key"]
        seen, upto = getattr(self, "_seen", None), getattr(self, "_seen_upto", -1)
        if seen is None or upto != start:
            seen = Counter(k for k in keys[:start] if k is not None)
        new = [k for k in keys[start:] if k is not None]
        rare = 0
        for k in new:
            rare += seen[k] < EVENTS["min_members"]
            seen[k] += 1
        self._seen, self._seen_upto = seen, len(keys)
        return rare / len(new) if new else 0.0


def _convert_rows(old: dict) -> Rows:
    """Rows of the earlier layout (v_pre, v_set, v_rest per row) -> Rows: a probe and role order's rows are
    consecutive commands, whose views are its v_pre, then the last command's v_set, then v_rest."""
    rows = Rows()
    if not old or not len(old.get("key", [])):
        return rows
    uid, order = old["uid"], old["order"]
    n = len(uid)
    first = np.r_[True, (uid[1:] != uid[:-1]) | (order[1:] != order[:-1])]
    starts = np.flatnonzero(first)
    ends = np.r_[starts[1:], n]
    views, i_pre, i_set, i_rest, base = [], np.empty(n, int), np.empty(n, int), np.empty(n, int), 0
    for a, b in zip(starts, ends):
        views += [old["v_pre"][a:b], old["v_set"][b - 1:b], old["v_rest"][b - 1:b]]
        i_pre[a:b] = base + np.arange(b - a)
        i_set[a:b] = i_pre[a:b] + 1
        i_rest[a:b] = base + (b - a) + 1
        base += b - a + 2
    rows.views = np.concatenate(views).astype(VIEW_DTYPE)
    for k, v in old.items():
        if k in Rows.VIRTUAL:
            continue
        if k in ("v_start", "v_end"):
            v = v.astype(VIEW_DTYPE)
        elif k in ("f0", "f1"):
            v = np.asarray(v).astype(np.int8)
        dict.__setitem__(rows, k, v)
    for k, v in (("i_pre", i_pre), ("i_set", i_set), ("i_rest", i_rest)):
        dict.__setitem__(rows, k, v)
    return rows


COLUMN_DTYPES = {"uid": np.int32, "cmd": np.int8, "order": np.int8, "mo": np.int8, "jd": np.int8, "reset": bool,
                 "touch_end": bool, "i_pre": np.int32, "i_set": np.int32, "i_rest": np.int32, "i_start": np.int32,
                 "i_end": np.int32}


def _repack_views(rows: Rows) -> None:
    """Keep only the views some row indexes, and renumber the index columns (in place)."""
    cols = [k for k in Rows.INDEX if dict.__contains__(rows, k)]
    if not cols:
        return
    used = np.unique(np.concatenate([dict.__getitem__(rows, k) for k in cols]))
    used = used[used >= 0]
    rows.views = rows.views[used]
    for k in cols:
        v = dict.__getitem__(rows, k)
        dict.__setitem__(rows, k, np.where(v >= 0, np.searchsorted(used, np.maximum(v, 0)), -1).astype(np.int32))


def _slim_rows(rows: Rows) -> Rows:
    """Rows of the layout with a start and an end view per row (v_start, v_end) -> the slim layout: touch_end,
    and those views only where probes.npz writes them (i_start, i_end); compact column types."""
    v0, v1 = dict.pop(rows, "v_start"), dict.pop(rows, "v_end")
    f0, f1 = np.asarray(rows["f0"]), np.asarray(rows["f1"])
    move = rows["kind"] == "move"
    want_start = move & (rows["mo"] == 3)
    want_end = move & ~want_start & ((f0[:, 1] != 0) | (f1[:, 1] != 0))
    n0, i_start, i_end = len(rows.views), np.full(len(v0), -1), np.full(len(v1), -1)
    i_start[want_start] = n0 + np.arange(want_start.sum())
    i_end[want_end] = n0 + want_start.sum() + np.arange(want_end.sum())
    rows.views = np.concatenate([rows.views, v0[want_start].astype(VIEW_DTYPE), v1[want_end].astype(VIEW_DTYPE)])
    dict.__setitem__(rows, "touch_end", hand_touch(v1))
    dict.__setitem__(rows, "i_start", i_start)
    dict.__setitem__(rows, "i_end", i_end)
    for k, t in COLUMN_DTYPES.items():
        if dict.__contains__(rows, k):
            dict.__setitem__(rows, k, np.asarray(dict.__getitem__(rows, k)).astype(t))
    return rows


RAW = ("s_start", "s_end", "s_set", "state", "ctrl")


def _compact(r: dict) -> None:
    """Drop a probe record's raw sensor snapshots and physical states once its rows exist (the rows keep their
    pair views, the cell archive the states it may restart from): later readers use its pair and commands."""
    r.pop("s_rest", None)
    r.pop("s_init", None)
    for c in r["commands"]:
        for k in RAW:
            c.pop(k, None)


# ------------------------------------------------------------------ keys: candidates, contingency, chunks
def hand_touch(v: np.ndarray) -> np.ndarray:
    """(N,) the hand touches X or Y in views v (N, VIEW_DIM)."""
    S = VIEW_S
    return (np.asarray(v[:, S.hand_A]).reshape(len(v), -1) > 0).any(-1) | \
        (np.asarray(v[:, S.hand_B]).reshape(len(v), -1) > 0).any(-1)


def actor_involved(rows) -> np.ndarray:
    """The hand touched X or Y before, at the end of or after the command (the effect is the hand's)."""
    touch = hand_touch(rows.views)                                          # per stored view
    return touch[rows["i_pre"]] | rows["touch_end"] | touch[rows["i_set"]]


def place_bin(v: np.ndarray) -> np.ndarray:
    """(N, 3) X's coarse place relative to Y in views v: |x|, |y| in contact units (Y's half size + X's radius),
    rounded and clipped to BABBLE['cell_clip'] (as the cells, bep.babble.events.cell_of), and whether X is
    above Y, level with it or below it (1, 0, -1: beyond half a contact unit)."""
    p = cc_features(v, VIEW_S, "AB")["p"]
    c = BABBLE["cell_clip"]
    h = np.clip(np.round(np.abs(p[:, :2])), 0, c)
    z = np.where(p[:, 2] > 0.5, 1, np.where(p[:, 2] < -0.5, -1, 0))
    return np.concatenate([h, z[:, None]], axis=1).astype(int)


def key_table(ev: Events) -> list[dict]:
    """Every key: its count, its best precondition context and rate there, and whether it is kept.  A
    precondition context is the settled flags before the command and the command's class, alone or with X's
    coarse place relative to Y (place_bin): whether lowering a held X makes it touch Y depends on where X is.

    Contingency: in some context the key's odds are ``EVENTS['lift']`` times its odds outside that context, and
    a one-sided binomial test of its count there against its rate outside rejects chance at ``EVENTS['alpha']``
    (no ceiling: an effect the hand masters, frequent everywhere babble goes, stays contingent where it is
    made).  Hysteresis: a key kept at an earlier reading (``ev.kept_keys``) stays with its counts relaxed by
    ``EVENTS['keep_frac']`` (the event store is a sliding window)."""
    from scipy.stats import binom
    R = ev.rows
    if not len(ev):
        return []
    base_ctx = [(*map(int, f), c) for f, c in zip(R["f0"], R["cmdc"])]
    pb = place_bin(R["v_pre"])
    levels = [base_ctx, [b + (tuple(int(u) for u in q),) for b, q in zip(base_ctx, pb)]]
    actor = actor_involved(R)
    n_key = Counter()
    for fk, a in zip(R["factors"], actor):
        if a:
            for k in fk:
                n_key[k] += 1
    n_ctx, n_kc = Counter(), Counter()
    for ctx in levels:
        n_ctx.update(ctx)
        for fk, c, a in zip(R["factors"], ctx, actor):
            if a:
                for k in fk:
                    n_kc[(k, c)] += 1
    prev = getattr(ev, "kept_keys", set())
    kf = EVENTS["keep_frac"]
    by_key = defaultdict(list)
    for (k, c), n in n_kc.items():
        f = kf if k in prev else 1.0
        if n_ctx[c] >= f * EVENTS["min_context"] and n >= f * EVENTS["min_in_context"]:
            by_key[k].append((n, n_ctx[c], c))
    total = len(base_ctx)
    out = []
    for k, n in n_key.most_common():
        f = kf if k in prev else 1.0
        need_or = 1.0 + (EVENTS["lift"] - 1.0) * f
        best = (0.0, 0.0, 1.0, None, False)                          # rate, odds ratio, p-value, context, passes
        if by_key[k]:
            a = np.array([t[0] for t in by_key[k]], float)            # the key's events in the context
            m = np.array([t[1] for t in by_key[k]], float)            # the context's events
            c, m0 = n - a, total - m                                  # ... outside it
            p_out = (c + 0.5) / (m0 + 1.0)
            odds = ((a + 0.5) / (m - a + 0.5)) / ((c + 0.5) / (m0 - c + 0.5))
            pval = binom.sf(a - 1, m, p_out)
            rate = a / m
            ok = (odds >= need_or) & (pval <= EVENTS["alpha"]) & (rate >= EVENTS["precision"])
            j = int(np.argmax(np.where(ok, rate, -1.0))) if ok.any() else int(np.argmax(rate))
            best = (float(rate[j]), float(odds[j]), float(pval[j]), by_key[k][j][2], bool(ok[j]))
        ctx = None
        if best[3]:
            ctx = {**dict(zip(FLAGS, best[3][:len(FLAGS)])), "command": best[3][len(FLAGS)]}
            if len(best[3]) > len(FLAGS) + 1:
                ctx["place"] = list(best[3][-1])
        out.append({"key": k, "n": n, "base_rate": round(n / total, 4), "best_rate": round(best[0], 3),
                    "odds_ratio": round(best[1], 2), "p_value": float(f"{best[2]:.3g}"), "best_context": ctx,
                    "kept": n >= f * EVENTS["min_members"] and best[4]})
    return out


def chunks(ev: Events, kept: set) -> list[dict]:
    """Pairs of kept keys that follow each other within a probe (same role order) reliably."""
    R = ev.rows
    nxt = Counter()
    first = Counter()
    by = defaultdict(dict)
    for i, (u, j, o, fk) in enumerate(zip(R["uid"], R["cmd"], R["order"], R["factors"])):
        by[(u, o)][j] = [k for k in fk if k in kept]
    for seq in by.values():
        for j, ks in seq.items():
            for k in ks:
                first[k] += 1
                for k2 in seq.get(j + 1, []):
                    nxt[(k, k2)] += 1
    return [{"first": a, "then": b, "n": n, "p": round(n / first[a], 3)} for (a, b), n in nxt.most_common()
            if n >= EVENTS["min_members"] and n / first[a] >= EVENTS["chunk_p"]]


# ------------------------------------------------------------------ relations from the kept keys
def _hand_free_at_rest(v) -> np.ndarray:
    S = VIEW_S
    return (v[:, S.lf_A] <= 0) & (v[:, S.rf_A] <= 0) & (v[:, S.hand_A] <= 0) & (v[:, S.hand_B] <= 0)


def _at_rest(v) -> np.ndarray:
    return at_rest(v)


def relations_from_events(ev: Events, old: RelationSet | None = None,
                          registry: dict | None = None) -> tuple[RelationSet, dict]:
    """The relations of the kept keys (see the module docstring), and a report.  ``old``: the relations of
    the previous sleep; ``registry``: every name given so far and the definition (Relation.key) it was last
    given to (updated in place).  A relation keeps the name of its definition; otherwise of an old relation
    that holds on mostly the same states; a new relation takes a name never given before.

    Hysteresis: a contact or grasp read at an earlier sleep (``ev.kept_faces``) stays with
    ``EVENTS['keep_frac']`` of the members a new one needs (the event store is a sliding window)."""
    R = ev.rows
    table = key_table(ev)
    kept = {t["key"] for t in table if t["kept"]}
    keys = R["key"]
    has = lambda k: np.array([k in fk for fk in R["factors"]], bool) if len(keys) else np.zeros(0, bool)   # noqa: E731
    rels, report = [], {"keys": table, "relations": []}
    if EVENTS["report_chunks"]:
        report["chunks"] = chunks(ev, kept)
    prev_faces = getattr(ev, "kept_faces", set())
    need = lambda kind, faces: EVENTS["min_members"] * (EVENTS["keep_frac"] if (kind, faces) in prev_faces else 1.0)  # noqa: E731
    new_faces = set()
    # ---------- object-object: X now touches Y, read at rest after letting go (both role orders), grouped by the
    # faces of the contact
    first_row = {}
    for i, (u, o) in enumerate(zip(R["uid"], R["order"])):
        first_row.setdefault((int(u), int(o)), i)
    i_rest = np.asarray(dict.__getitem__(R, "i_rest")) if len(keys) else np.zeros(0, int)
    u_rest, inv = np.unique(i_rest, return_inverse=True)        # one rest view per probe and role order
    rest = R.views[u_rest]
    fr = cc_features(rest, VIEW_S, "AB")
    canon = canonical_faces(fr["c_face"], CC, fr["symA"], fr["symB"])
    free_rest = _hand_free_at_rest(rest) & _at_rest(rest)
    stable = (canon >= 0).all(-1) & free_rest
    groups = defaultdict(set)                            # faces -> {(uid, order)}
    if "xy=1" in kept:              # the hand can make X touch Y: the contact's states, wherever it holds at rest
        for m in first_row:
            j = inv[first_row[m]]
            if stable[j]:
                groups[tuple(int(f) for f in canon[j])].add(m)
    clusters = [{"faces": k, "members": m} for k, m in sorted(groups.items(), key=lambda kv: (-len(kv[1]), kv[0]))
                if len(m) >= need(CC, k)]
    # mirrors: the same probes with X and Y exchanged; keep the order in which X moved more
    def mobility(c):
        d = [float(np.linalg.norm(R.view("v_rest", first_row[m])[VIEW_S.A_pos] - R.view("v_pre", first_row[m])[VIEW_S.A_pos]))
             for m in c["members"]]
        return float(np.median(d))
    keep = []
    for ci, c in enumerate(clusters):
        mirror = next((cj for cj, c2 in enumerate(clusters) if cj != ci and
                       len({(u, o ^ 1) for u, o in c["members"]} & c2["members"]) > EVENTS["mirror"] * len(c["members"])),
                      None)
        if mirror is not None and (mobility(clusters[mirror]), mirror) > (mobility(c), ci):
            continue
        keep.append(c)
    for c in keep:
        idx = inv[np.array([first_row[m] for m in sorted(c["members"])])]
        flags = {}                                       # the hand's contacts on X and Y, where constant at rest
        for k in CC_FLAGS:
            share = float(np.asarray(fr[k], bool)[idx].mean())
            if share >= EVENTS["constant"] or share <= 1 - EVENTS["constant"]:
                flags[k] = share >= EVENTS["constant"]
        new_faces.add((CC, c["faces"]))
        rels.append(Relation("r?", CC, c["faces"], flags=flags,
                             stats={"members": len(c["members"]), "probes": len({m[0] for m in c["members"]}),
                                    "from": "X touches Y, kept at rest after letting go"}))
    # ---------- hand-object: X followed the hand, read from the settled states after the events of the kept keys
    # in which it did, grouped by the faces of X its parts touch (left finger, right finger, palm)
    follow_keys = {k for k in kept if MOTION[3] in k.replace(":", "|").split("|")}
    if len(keys) and follow_keys:
        followed = np.array([any(k in follow_keys for k in fk) for fk in R["factors"]], bool)
        idx = np.flatnonzero(followed)
        fh = hc_features(R.view("v_set", idx), VIEW_S, rotation=False)
        hcanon = canonical_faces(fh["h_face"], HC, fh["symA"], fh["symB"])
        hgroups = defaultdict(list)
        for j, i in enumerate(idx):
            if (hcanon[j] >= 0).any():                   # X followed the hand without touching it: not the hand's
                hgroups[tuple(int(f) for f in hcanon[j])].append(i)
        for faces, members in sorted(hgroups.items(), key=lambda kv: (-len(kv[1]), kv[0])):
            # counted per command (a scene probe reads one row per partner Y of the same grasp)
            n = len({(int(R["uid"][i]), int(R["cmd"][i])) for i in members})
            if n >= need(HC, faces):
                new_faces.add((HC, faces))
                rels.append(Relation("g?", HC, faces, stats={"members": n, "from": "X followed the hand",
                                                             "subjects": dict(Counter(R["pair"][i][0] for i in members))}))
    # ---------- object-state: a joint moved, per direction
    for direction in (-1, 1):
        sel = np.flatnonzero(has(f"joint{'+' if direction > 0 else '-'}")) \
            if f"joint{'+' if direction > 0 else '-'}" in kept else np.zeros(0, int)
        if len(sel) >= EVENTS["min_members"]:
            from ..world.relations import joint_norm
            q = joint_norm(R["v_set"][sel], VIEW_S, "A")[:, None]
            rels.append(Relation("s?", SC, members=q, delta=membership_radius(q),
                                 stats={"members": int(len(q)), "joint_direction": direction}))
    # ---------- Occam: a face entry becomes "any", and an object-object contact flag is dropped, where the relation
    # holds on the same stored states without it (at rest, where object-object relations were read, and every
    # stored state: a relation only ever seen with the hand away keeps "hand away" if it would otherwise claim
    # states babble saw with the hand on X or Y); relations that then coincide merge
    f_rest = cc_features(rest[free_rest], VIEW_S, "AB")
    f_all = cc_features(R.views, VIEW_S, "AB")
    fv = hc_features(R.views, VIEW_S, rotation=False)
    for rel in (r for r in rels if r.kind in (CC, HC)):
        fc = [f_rest, f_all] if rel.kind == CC else [fv]
        base = [rel.holds_f(f) for f in fc]
        dropped = []
        for j in range(len(rel.faces)):
            if rel.faces[j] == FACE_ANY:
                continue
            old_faces = rel.faces
            rel.faces = old_faces[:j] + (FACE_ANY,) + old_faces[j + 1:]
            if all(np.array_equal(rel.holds_f(f), b) for f, b in zip(fc, base)):
                dropped.append(j)
            else:
                rel.faces = old_faces
        rel.stats["any"] = dropped
        dropped_flags = []
        for k in list(rel.flags):
            v = rel.flags.pop(k)
            if all(np.array_equal(rel.holds_f(f), b) for f, b in zip(fc, base)):
                dropped_flags.append(k)
            else:
                rel.flags[k] = v
        rel.stats["dropped_flags"] = dropped_flags
    seen, merged = {}, []
    for rel in rels:
        key = (rel.kind, rel.faces, tuple(sorted(rel.flags.items()))) if rel.kind != SC else id(rel)
        if key in seen:
            seen[key].stats["members"] += rel.stats.get("members", 0)
        else:
            seen[key] = rel
            merged.append(rel)
    rels[:] = merged
    # ---------- hand-object persistence: the share of babble's moves, from a state where the relation holds, after
    # which it still holds and X changed (moved, tipped or followed the hand): what the hand can carry.  A relation
    # that merely survives the hand moving (the hand away from X) changes nothing and does not count
    moves = (R["kind"] == "move") & ~np.asarray(R["reset"], bool) if len(keys) else np.zeros(0, bool)
    changed = np.asarray(R["mo"]) != 0 if len(keys) else np.zeros(0, bool)
    for rel in (r for r in rels if r.kind == HC):
        h = rel.holds_f(fv)
        before = moves & h[R["i_pre"]]
        n = int(before.sum())
        rel.stats.update(persistence_n=n, persistence=round(float((h[R["i_set"]] & changed)[before].mean()), 3)
                         if n >= EVENTS["min_members"] else 0.0)
    _name(rels, old, ev, registry, f_all=f_all, fv=fv)
    ev.kept_keys, ev.kept_faces = kept, new_faces
    # ---------- resting tilt: bodies at rest touching nothing but the table
    alone = ~fr["c_xy"] & free_rest
    tilts = fr["tilt_x"][alone]
    low = lower_mode(tilts) if len(tilts) else tilts
    low = low if len(low) else tilts
    rest_tilt = float(np.quantile(low, 0.995) + PROBE["tilt_margin"]) if len(low) else 0.05
    out = RelationSet(rels, rest_tilt)
    report["relations"] = [r.to_json() for r in rels]
    report["rest_tilt"] = rest_tilt
    report["events"] = int(len(keys))
    report["kept_keys"] = sorted(kept)
    return out, report


def _name(rels, old, ev, registry=None, f_all=None, fv=None) -> None:
    """r0, r1, ... / g0, ... / s0, ...: a relation whose definition (Relation.key) was named before keeps that
    name; otherwise one that holds on mostly the same stored states as a relation of ``old`` (Jaccard index
    above ``EVENTS['jaccard']``: a subset or a superset is another relation) takes its name; otherwise the lowest
    name never given (``registry``: name -> {"key": the definition it was last given to, "tag", "v"}, updated).

    Identity (``stats["tag"]``, "name#v", kept by play and mind records): the same definition, or one holding on
    the same stored states as before (Jaccard >= ``EVENTS['same_states']``: e.g. a flag Occam now keeps that
    changes no state), keeps the tag; a relation that now means something else gets a new version, and the
    records made under the old one no longer speak for it."""
    import json
    prefix = {CC: "r", HC: "g", SC: "s"}
    registry = {} if registry is None else registry
    for n, e in list(registry.items()):                         # (the earlier layout: name -> key)
        if not isinstance(e, dict):
            registry[n] = {"key": e, "tag": f"{n}#0", "v": 0}
    by_key = {e["key"]: n for n, e in registry.items()}
    used, tags = set(), {}
    for r in rels:
        n = by_key.get(json.dumps(r.key()))
        if n is not None and n not in used:
            r.name = n
            used.add(n)
            tags[id(r)] = registry[n]["tag"]
    if old is not None and len(ev):
        views = {CC: f_all if f_all is not None else cc_features(ev.rows.views, VIEW_S, "AB"),
                 HC: fv if fv is not None else hc_features(ev.rows.views, VIEW_S, rotation=False)}
        for r in rels:
            if not r.name.endswith("?"):
                continue
            if r.kind == SC:                                     # a joint's range: the same joint and direction
                o = next((o for o in old.relations if o.kind == SC and o.name not in used and
                          o.stats.get("joint_direction") == r.stats.get("joint_direction")), None)
                if o is not None:
                    r.name = o.name
                    used.add(o.name)
                    tags[id(r)] = registry.get(o.name, {}).get("tag", o.stats.get("tag", f"{o.name}#0"))
                continue
            fr = r.holds_f(views[r.kind])
            best, score = None, 0.0
            for o in old.relations:
                if o.kind != r.kind or o.name in used:
                    continue
                fo = o.holds_f(views[o.kind])
                union = (fr | fo).sum()
                s = (fr & fo).sum() / union if union else 0.0
                if s > score:
                    best, score = o, s
            if best is not None and score >= EVENTS["jaccard"]:
                r.name = best.name
                used.add(best.name)
                if score >= EVENTS["same_states"]:
                    tags[id(r)] = registry.get(best.name, {}).get("tag", best.stats.get("tag", f"{best.name}#0"))
    for r in rels:
        if r.name.endswith("?"):
            k = 0
            while f"{prefix[r.kind]}{k}" in used or f"{prefix[r.kind]}{k}" in registry:
                k += 1
            r.name = f"{prefix[r.kind]}{k}"
            used.add(r.name)
    for r in rels:
        e = registry.get(r.name)
        tag = tags.get(id(r))
        if tag is None:                                  # a new relation, or one whose meaning changed
            v = e["v"] + 1 if e is not None else 0
            tag = f"{r.name}#{v}"
        else:
            v = int(tag.rsplit("#", 1)[1])
        r.stats["tag"] = tag
        registry[r.name] = {"key": json.dumps(r.key()), "tag": tag, "v": max(v, e["v"] if e else 0)}
    rels.sort(key=lambda r: ({CC: 0, HC: 1, SC: 2}[r.kind], r.name))


# ------------------------------------------------------------------ bep.babble.probe's file format
def save_probes(ev: Events, path) -> None:
    """probes.npz in bep.babble.probe's format, one record per probe and role order: s1 the settled start, s2
    the rest after letting go; events: the moves X followed (kind 0 before, kind 2 settled after) and the other
    moves touching X (kind 1, followed = X followed the hand)."""
    R = ev.rows
    recs = {}
    for i, (u, o) in enumerate(zip(R["uid"], R["order"])):
        key = (int(u), int(o))
        if key not in recs:
            # the first row of a probe and role order is its first command: its pre view is the settled start
            recs[key] = {"s1": R.view("v_pre", i), "s2": R.view("v_rest", i),
                         "pair": [TYPES.index(R["pair"][i][0]), TYPES.index(R["pair"][i][1])], "events": []}
        if R["kind"][i] != "move":
            continue
        f0, f1 = R["f0"][i], R["f1"][i]
        if R["mo"][i] == 3 and R["i_start"][i] >= 0:              # X followed the hand
            recs[key]["events"].append((R.views[R["i_start"][i]], True, 0))
            recs[key]["events"].append((R.view("v_set", i), True, 2))
        elif (f0[1] or f1[1]) and R["i_end"][i] >= 0:
            recs[key]["events"].append((R.views[R["i_end"][i]], bool(R["mo"][i] == 3), 1))
    order = sorted(recs)
    rr = [recs[k] for k in order]
    evs = [(n, e) for n, r in enumerate(rr) for e in r["events"]]
    np.savez_compressed(path, s1=np.array([r["s1"] for r in rr], float), s2=np.array([r["s2"] for r in rr], float),
                        attached=np.zeros(len(rr), bool), moved=np.ones(len(rr), bool),
                        pair=np.array([r["pair"] for r in rr]), types=np.array(TYPES), focus=np.zeros(len(rr), bool),
                        ev_s=np.array([e[0] for _, e in evs], float).reshape(-1, VIEW_DIM),
                        ev_follow=np.array([e[1] for _, e in evs], bool),
                        ev_kind=np.array([e[2] for _, e in evs], int), ev_probe=np.array([n for n, _ in evs], int))
