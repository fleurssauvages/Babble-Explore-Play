"""Cost-to-go field Phi over discovered contact modes, compacted.

    Phi_m(z) = softmin_tau_i [ L_i + kappa_m * || z - z_i ||_{W_m, 1} ]     (non-goal modes)
    Phi_goal = 0                                                            (goal mode: any instance of the relation)

* labels L_i: seconds to the goal of every validated node and trajectory sample,
* metric W_m: 1 / the demonstrated rate of each coordinate in mode m (``mode_metrics``, read from consecutive
  trajectory samples), so that a distance counts seconds of motion,
* kappa_m: low quantile of the demonstrated descent slopes in mode m,
* samples marked transient (mode -1) by exploration are ignored,
* symmetric bodies: every sample also stands for its images under the bodies' yaw symmetries (X's position
  in Y's frame turned by Y's period, the pinch point in X's frame by X's), so that Phi does not prefer one
  of a body's equivalent sides because exploration happened to visit it (symmetry_images),
* compaction: a sample j is dropped when another kept sample i satisfies
  L_i + kappa_m ||z_j - z_i|| <= L_j + slack.  By the triangle inequality the
  hard-min envelope moves by at most ``slack`` anywhere.  The slack is the
  soft-min's own resolution tau * ln(k), so compaction removes only what the
  field cannot resolve anyway.

One field per schema serves exploration (its executor tests) and the tasks' executor alike; it is built once
per exploration block and cached next to the archive (``field_for``).  Near the validated graph the executor
tracks its nodes hop by hop (``Roadmap``, bep.motor.execute); far from it Spike-MPPI descends Phi.  ``covered``
tells whether a state lies within reach of the graph (used by play and the brain to keep calls where the
primitive has experience); ``learned_metric`` turns the demonstrated rates into the per-mode distance used by
exploration and the roadmap.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from numba import njit
from scipy.spatial import cKDTree

from ..config import EXEC, EXPLORE, FIELD
from ..world.relations import ZDIM


def _consecutive(archive):
    Z, M, T, R = (np.array(archive.sZ), np.array(archive.sM), np.array(archive.sT), np.array(archive.sR))
    if len(Z) < 2:
        return None
    dR = R[:-1] - R[1:]
    i = np.nonzero((T[1:] == T[:-1]) & (M[1:] == M[:-1]) & (M[:-1] >= 0) & (dR > 0) & (dR < 0.1))[0]
    return Z, M, dR, i


def mode_metrics(archive) -> tuple[dict[int, np.ndarray], np.ndarray]:
    """Per-mode metric weights 1 / max(rate, floor) from consecutive trajectory samples."""
    c = _consecutive(archive)
    if c is None or not len(c[3]):
        return {}, np.ones(ZDIM)
    Z, M, dR, i = c
    v = np.abs(Z[i + 1] - Z[i]) / dR[i, None]
    pooled = np.percentile(v, FIELD["rate_quantile"], axis=0)
    rates = {}
    for m in np.unique(M[i]):
        s = M[i] == m
        rates[int(m)] = np.percentile(v[s], FIELD["rate_quantile"], axis=0) if s.sum() >= FIELD["min_pairs"] else pooled
    # floor: a coordinate that does not move in one mode can still be changed by passing through
    # the mode that changes it fastest, so its rate is floored at that mode's rate.
    floor = np.max(np.array(list(rates.values())), axis=0)
    floor = np.where(floor > 0, floor, 1.0)
    W = {m: 1.0 / np.maximum(r, floor) for m, r in rates.items()}
    return W, 1.0 / np.maximum(pooled, floor)


def descent_slopes(archive, W: dict, W_pooled) -> dict[int, np.ndarray]:
    c = _consecutive(archive)
    if c is None:
        return {}
    Z, M, dR, i = c
    out = {}
    for m in np.unique(M[i]):
        s = i[M[i] == m]
        d = np.abs((Z[s + 1] - Z[s]) * W.get(int(m), W_pooled)).sum(axis=1)
        out[int(m)] = dR[s] / np.maximum(d, 1e-6)
    return out


def _turns(periods) -> int:
    """Number of yaw rotations that are symmetries of every listed shape period (0: any angle, taken by
    quarter turns; 2 pi: none)."""
    p = max([np.pi / 2 if q <= 0 else float(q) for q in periods], default=2 * np.pi)
    return max(1, int(round(2 * np.pi / p)))


def symmetry_images(Z: np.ndarray, prim):
    """The samples' images under the yaw symmetries of the bodies (index of the source sample per image):
    Y turned by a multiple of its period moves X's position in Y's frame (z[0:2]) and the code of their
    relative yaw (z[3:5], period of X); X turned by its period moves the pinch point in X's frame (z[5:7]).
    Periods are those of every pair of kinds the primitive learned on."""
    from ..world.objects import kind_shape
    from ..world.relations import CC
    pairs = prim.training_pairs
    nx = _turns([kind_shape(a).sym for a, _ in pairs])
    ny = _turns([kind_shape(b).sym for _, b in pairs]) if prim.kind == CC else 1
    px = kind_shape(pairs[0][0]).sym
    kx = 2 * np.pi / px if px > 0 else 0.0                       # sym_code frequency of the relative yaw
    out, src = [], []
    for i in range(ny):
        dy = 2 * np.pi * i / ny
        for j in range(nx):
            dx = 2 * np.pi * j / nx
            z = Z.copy()
            c, s_ = np.cos(dy), np.sin(dy)
            z[:, 0], z[:, 1] = c * Z[:, 0] + s_ * Z[:, 1], -s_ * Z[:, 0] + c * Z[:, 1]
            c3, s3 = np.cos(-kx * dy), np.sin(-kx * dy)          # relative yaw - dy (+ dx: a whole period)
            z[:, 3], z[:, 4] = c3 * Z[:, 3] - s3 * Z[:, 4], s3 * Z[:, 3] + c3 * Z[:, 4]
            c, s_ = np.cos(dx), np.sin(dx)
            z[:, 5], z[:, 6] = c * Z[:, 5] + s_ * Z[:, 6], -s_ * Z[:, 5] + c * Z[:, 6]
            out.append(z)
            src.append(np.arange(len(Z)))
    return np.concatenate(out), np.concatenate(src)


def prune(Zw: np.ndarray, L: np.ndarray, kappa: float, slack: float) -> np.ndarray:
    """Greedy envelope-dominance pruning (increasing label order); returns kept indices."""
    order = np.argsort(L, kind="stable")
    return _prune(np.ascontiguousarray(Zw, float), np.ascontiguousarray(L, float), order, float(kappa), float(slack))


@njit(cache=True, nogil=True)
def _prune(Zw, L, order, kappa, slack):
    kept = np.empty(len(L), np.int64)
    n = 0
    for j in order:
        dominated = False
        for i in range(n - 1, -1, -1):                   # the latest kept are the likeliest to dominate
            k = kept[i]
            if L[k] + kappa * np.abs(Zw[k] - Zw[j]).sum() <= L[j] + slack:
                dominated = True
                break
        if not dominated:
            kept[n] = j
            n += 1
    return kept[:n]


class Roadmap:
    """The validated graph itself, for execution by hops ("return" in Go-Explore): nodes with a finite
    cost-to-go and, for each, the successor on its shortest path to the goal.  Every edge was validated by
    Spike-MPPI tracking the successor node from the node's state until it reached any node of lower
    cost-to-go, so executing the same hops reproduces validated behaviour."""

    def __init__(self, archive, prim) -> None:
        from .primitive import ctx_pair

        D = np.array([nd.D for nd in archive.nodes])
        keep = np.nonzero(np.isfinite(D))[0]
        idx = {int(k): i for i, k in enumerate(keep)}
        self.prim, self._archive, self._keep, self._cfg = prim, archive, keep, {}
        self.Z = np.array([archive.nodes[k].z for k in keep]).reshape(len(keep), -1)
        self.M = np.array([int(archive.nodes[k].mode) for k in keep], int)
        self.D = D[keep]
        self.goal = np.array([bool(archive.nodes[k].goal) for k in keep], bool)
        by_pair: dict[tuple, list] = {}
        for i, k in enumerate(keep):
            pair = ctx_pair(archive.nodes[k].B_pose)
            key = pair if prim.kind == "object-object" else pair[:1]
            by_pair.setdefault(key, []).append(i)
        self._all = np.arange(len(keep))
        self._by_pair = {p: np.asarray(indices, int) for p, indices in by_pair.items()}
        # each node's edge on its shortest path (expected time, reliability included): its successor, and its
        # recorded command when it has one (a forward-arm edge)
        best = archive.best_edges()[keep]
        self.succ = np.array([idx[archive.edges[k][1]] if k >= 0 else -1 for k in best], int)
        self._cmd = {i: np.asarray(archive.e_cmd[k], float) for i, k in enumerate(best)
                     if k >= 0 and int(round(archive.e_cmd[k][0])) > 0}
        has = np.flatnonzero(self.succ >= 0)
        lens = np.zeros(len(has))
        ms = self.M[self.succ[has]]
        for m in np.unique(ms):                            # hop lengths in the successor's mode
            sel = ms == m
            lens[sel] = prim.distance(self.Z[has[sel]], self.Z[self.succ[has[sel]]], int(m))
        self.hop = float(np.median(lens)) if len(lens) else 1.0   # typical validated hop (metric units)
        self.edge_s = float(np.median([c for _, _, c in archive.edges])) if archive.edges else 1.0

    def _cfg_of(self, a: int):
        """Configuration (hand pose relative to X, X relative to Y, grip) of archive node a, read from its
        archived state in the learning's body (the Hand-of-God motor's targets)."""
        if a not in self._cfg:
            self._cfg[a] = self.prim.node_cfg(self._archive.nodes[a])
        return self._cfg[a]

    def cfg(self, i: int):
        """Configuration of roadmap node i."""
        return self._cfg_of(int(self._keep[i]))

    def aim(self, i: int):
        """(z, mode) to aim at to leave node i along its validated edge (the target its edge was validated
        with, see aim_cfg)."""
        p = int(self._archive.nodes[int(self._keep[i])].parent)
        if p >= 0 and not self.goal[i]:
            nd = self._archive.nodes[p]
            return np.asarray(nd.z, float), (self.prim.goal_mode if nd.goal else int(nd.mode))
        j = i if self.goal[i] or self.succ[i] < 0 else int(self.succ[i])
        return self.Z[j], (self.prim.goal_mode if self.goal[j] else int(self.M[j]))

    def aim_cfg(self, i: int):
        """What to aim at to leave node i along its validated edge: the node it was proposed from, which was
        the target when its edge was validated (the edge ends at whichever solved node the motion reached);
        for a node without one (goal seeds), its successor.  A goal node is aimed at itself: its parent is where
        exploration came from, and going back there would undo the goal (e.g. grip again what was just let go)."""
        p = int(self._archive.nodes[int(self._keep[i])].parent)
        if p >= 0 and not self.goal[i]:
            return self._cfg_of(p)
        j = i if self.goal[i] or self.succ[i] < 0 else int(self.succ[i])
        return self.cfg(j)

    def command(self, i: int):
        """The recorded motor command of node i's edge on its shortest path (a forward-arm edge), else None."""
        return self._cmd.get(int(i))

    def compatible(self, pair=None) -> np.ndarray:
        """The nodes found in the pair's context (no node: none; a context the graph never met is not covered
        by another's nodes)."""
        if pair is None:
            return self._all
        key = pair if self.prim.kind == "object-object" else pair[:1]
        return self._by_pair.get(key, np.zeros(0, int))

    def entry(self, z, mode: int, exclude=(), *, pair=None, held: bool = False) -> int:
        """The node to start from: low cost-to-go and near the current state (same mode when possible).
        ``held``: X follows the hand, the grasp is not compared (DiscoveredPrimitive.metric_of)."""
        # enter at a node with a validated path ahead (never straight at a goal node from outside the goal
        # mode: the straight line to it is what the graph's edges avoid, e.g. through the body)
        indices = self.compatible(pair)
        if not len(indices):                           # the pair's context was never explored: the closest of all
            indices = self._all
        entry_ok = ~self.goal[indices] | (mode == self.prim.goal_mode)
        sel = indices[(self.M[indices] == mode) & entry_ok]
        if not len(sel):
            sel = indices[entry_ok] if entry_ok.any() else indices
        if exclude:
            rest = np.array([i for i in sel if i not in exclude], int)
            sel = rest if len(rest) else sel           # everything failed: retry the best anyway
        d = self.prim.distance(z, self.Z[sel], mode, held=held)
        return int(sel[np.argmin(self.D[sel] + self.edge_s * d / self.hop)])

    def near(self, z, mode: int) -> float:
        """Distance (in typical hops) from the state to the nearest node of its mode."""
        sel = self.M == mode
        if not sel.any():
            return np.inf
        return float(self.prim.distance(z, self.Z[sel], mode).min()) / self.hop

    def reached(self, z, mode: int, D_max: float, *, pair=None, held: bool = False):
        """A node of cost-to-go <= D_max in the current mode within the exploration's eps of the state."""
        indices = self.compatible(pair)
        sel = indices[(self.M[indices] == mode) & (self.D[indices] <= D_max + 1e-9)]
        if not len(sel):
            return None
        d = self.prim.distance(z, self.Z[sel], mode, held=held)
        ok = d < EXPLORE["eps"]
        return int(sel[ok][np.argmin(self.D[sel][ok])]) if ok.any() else None


class ModeField:
    def __init__(self, archive, prim) -> None:
        self.prim = prim
        self.roadmap = Roadmap(archive, prim)
        self.goal_mode = int(prim.goal_mode)
        self.tau, self.k = float(FIELD["tau"]), int(FIELD["k"])
        self.slack = self.tau * np.log(self.k)
        Z, M, L = archive.samples()
        ok = np.isfinite(L) & (M >= 0)
        Z, M, L = Z[ok], M[ok], L[ok]
        self.cap = float(L.max() + FIELD["cap_margin"]) if len(L) else 30.0
        # distances count seconds: 1 / the demonstrated rate of each coordinate (learned_metric reads the same
        # rates for exploration's metric)
        self.W_rate, self.W_pooled = mode_metrics(archive)
        self.W = dict(self.W_rate)
        slopes = descent_slopes(archive, self.W, self.W_pooled)

        def envelope(Zs, Ls, Ww, kappa):
            """The kept samples of Zs and their symmetric images (after the slopes, measured along the
            trajectories): pruned before imaging (the images of a dominated sample are dominated by the images
            of the sample dominating it), then the images pruned together."""
            k0 = prune(Zs * Ww, Ls, kappa, self.slack)
            Zi, src = symmetry_images(Zs[k0], prim)
            Zw, Li = Zi * Ww, Ls[k0][src]
            k1 = prune(Zw, Li, kappa, self.slack)
            return Zw[k1], Li[k1]

        def kappa_of(s):
            return max(float(np.quantile(s, FIELD["kappa_quantile"])), 1e-3) if len(s) >= 20 else FIELD["kappa_default"]
        self.kappas: dict[int, float] = {}
        self.trees: dict[int, tuple[cKDTree, float]] = {}
        for m in np.unique(M):
            m = int(m)
            sel = M == m
            if m == self.goal_mode or sel.sum() < FIELD["min_samples"]:
                continue
            Wm = self.W.setdefault(m, self.W_pooled)
            self.kappas[m] = kappa_of(slopes.get(m, np.array([])))
            Zw, Lk = envelope(Z[sel], L[sel], Wm, self.kappas[m])
            Lmin = float(Lk.min())
            self.trees[m] = (cKDTree(np.hstack([Zw, ((Lk - Lmin) / self.kappas[m])[:, None]])), Lmin)
        # modes with too few samples of their own use the envelope pooled over every non-goal sample
        pool = M != self.goal_mode
        self.pooled = None
        if pool.sum() >= FIELD["min_samples"]:
            rest = [v for k, v in slopes.items() if k != self.goal_mode]
            kp = kappa_of(np.concatenate(rest) if rest else np.array([]))
            Zw, Lk = envelope(Z[pool], L[pool], self.W_pooled, kp)
            Lmin = float(Lk.min())
            self.pooled = (cKDTree(np.hstack([Zw, ((Lk - Lmin) / kp)[:, None]])), Lmin, kp)

    # ------------------------------------------------------------ cached state (field_for)
    STATE = ("goal_mode", "tau", "k", "slack", "cap", "W_rate", "W", "W_pooled", "kappas")

    def state(self) -> dict:
        """Everything but the roadmap (rebuilt from the archive): the compacted samples of every tree."""
        return {**{k: getattr(self, k) for k in ModeField.STATE},
                "trees": {m: (np.asarray(t.data), Lmin) for m, (t, Lmin) in self.trees.items()},
                "pooled": None if self.pooled is None else (np.asarray(self.pooled[0].data), *self.pooled[1:])}

    @classmethod
    def from_state(cls, st: dict, archive, prim) -> "ModeField":
        f = cls.__new__(cls)
        f.prim, f.roadmap = prim, Roadmap(archive, prim)
        for k in ModeField.STATE:
            setattr(f, k, st[k])
        f.trees = {m: (cKDTree(data), Lmin) for m, (data, Lmin) in st["trees"].items()}
        f.pooled = None if st["pooled"] is None else (cKDTree(st["pooled"][0]), *st["pooled"][1:])
        return f

    def value(self, z: np.ndarray, mode: np.ndarray) -> np.ndarray:
        shape = z.shape[:-1]
        zf = z.reshape(-1, z.shape[-1])
        mf = np.asarray(mode).reshape(-1)
        out = np.full(zf.shape[0], self.cap)

        def softmin(sel, tree, Lmin, W, kappa):
            k = min(self.k, tree.n)
            dist, _ = tree.query(np.hstack([zf[sel] * W, np.zeros((len(sel), 1))]), k=k, p=1)
            v = Lmin + kappa * dist.reshape(len(sel), k)
            vmin = v.min(axis=1)
            return vmin - self.tau * np.log(np.exp(-(v - vmin[:, None]) / self.tau).sum(axis=1))
        for m, (tree, Lmin) in self.trees.items():
            sel = np.nonzero(mf == m)[0]
            if len(sel):
                out[sel] = softmin(sel, tree, Lmin, self.W[m], self.kappas[m])
        if self.pooled is not None:
            sel = np.nonzero(~np.isin(mf, list(self.trees) + [self.goal_mode]))[0]
            if len(sel):
                tree, Lmin, kp = self.pooled
                out[sel] = softmin(sel, tree, Lmin, self.W_pooled, kp) + FIELD["unexplored_s"]
        out[mf == self.goal_mode] = 0.0          # any instance of the target relation is the goal
        return np.minimum(out, self.cap).reshape(shape)


def covered(prim, field, z, mode, *, pair=None) -> bool:
    """The primitive has validated experience from such a state: it lies within hop_join typical hops of its
    graph in the same mode, apart from what the primitive is meant to change (its goal dimensions, and for
    an object-object relation X's yaw relative to Y) where it controls X (e.g. X held for a placement)."""
    nav = field.roadmap
    indices = nav.compatible(pair)
    sel = indices[nav.M[indices] == mode]
    if not len(sel):
        return False
    keep = np.ones(len(z), bool)
    # the goal quantities can only be changed where the primitive controls X: always for a hand-object
    # primitive (the hand moves freely), otherwise only in modes where a hand relation on X holds (X held)
    if prim.kind == "hand-object" or mode & prim.hand_mask:
        keep[prim.goal_slice] = False
        if prim.kind == "object-object":
            keep[3:5] = False
    return float(prim.distance(z * keep, nav.Z[sel] * keep, mode).min()) / nav.hop <= EXEC["hop_join"]


def learned_metric(field: ModeField, prim) -> dict:
    """Per-mode distance weights: the fixed weights rescaled, coordinate by coordinate, by how slowly the
    coordinate moves in that mode (the field's 1 / demonstrated rate) relative to its geometric mean over
    the coordinates; the factor is clipped to EXPLORE['metric_clip'] so that eps keeps its meaning."""
    from .primitive import W
    lo, hi = EXPLORE["metric_clip"]
    out = {}
    for m, w in field.W_rate.items():
        w = np.asarray(w, float)
        f = w / np.exp(np.mean(np.log(np.maximum(w, 1e-9))))
        out[int(m)] = W * np.clip(f, lo, hi)
    return out


# ------------------------------------------------------------------ fields built once, shared through the disk
def _field_key(archive_path, prim) -> str:
    """What a field is built from: the archive file, the field's settings and the schema itself (its relations:
    goal mode and modes; the body kinds it learned on: symmetry images)."""
    import hashlib
    import json
    from .primitive import _vocabulary_key
    h = hashlib.sha1(Path(archive_path).read_bytes())
    h.update(json.dumps(FIELD, sort_keys=True, default=str).encode())
    h.update(repr((_vocabulary_key(prim.R), prim.target, tuple(prim.kinds), tuple(prim.training_pairs),
                   int(prim.goal_mode))).encode())
    return h.hexdigest()


def _field_path(archive_path) -> Path:
    return Path(archive_path).with_name("field.pkl")


def save_field(field: ModeField, archive_path, prim) -> None:
    """Write a built field next to its archive (atomically), for field_for in other processes."""
    import os
    import pickle
    path = _field_path(archive_path)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    with open(tmp, "wb") as f:
        pickle.dump({"key": _field_key(archive_path, prim), "state": field.state()}, f, protocol=pickle.HIGHEST_PROTOCOL)
    tmp.replace(path)


def field_for(archive_path, prim, *, archive=None) -> ModeField:
    """The schema's field for the archive at ``archive_path``: read from the field cache written next to it when it
    was built from the same archive, settings and schema (its compaction is done once, not in every process), else
    built and written there."""
    import pickle
    from .archive import Archive
    path = _field_path(archive_path)
    key = _field_key(archive_path, prim)
    archive = archive if archive is not None else Archive.load(archive_path)
    try:
        with open(path, "rb") as f:
            cached = pickle.load(f)
        if cached["key"] == key:
            return ModeField.from_state(cached["state"], archive, prim)
    except (OSError, EOFError, pickle.UnpicklingError, KeyError):
        pass
    field = ModeField(archive, prim)
    save_field(field, archive_path, prim)
    return field
