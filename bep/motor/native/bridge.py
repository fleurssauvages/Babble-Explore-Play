"""Fused native rollouts: simulate and evaluate the primitives' costs in C++ (fused.cpp, next to this file).

``attach(cost)`` gives a cost object (bep.motor.costs.PrimitiveCost, which attaches itself when it is made) its
native specification; bep.motor.mppi.SpikeMPPI and bep.motor.hand_mppi.HandMPPI evaluate their rollouts with
``engine(threads).evaluate``.  The C++ code computes the cost's terms (bep.motor.costs) from the rollouts' sensor
data.  The extension is built on first use (setup.py).
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np

from ...config import EXEC, FIELD, PROBE
from ...world.objects import DIST_CUTOFF, VIEW_DIM, VIEW_SLICES
from ...world.relations import CC, CC_FLAGS, HC, SC, ZDIM

VIEW_FIELDS = ["ee_pos", "ee_quat", "A_pos", "A_quat", "B_pos", "B_quat", "finger1", "finger2", "lf_A", "rf_A", "A_B",
               "A_table", "B_table", "hand_B", "hand_table", "A_vel", "B_vel", "A_ext", "B_ext", "A_sym", "B_sym",
               "hand_A", "A_q", "B_q", "A_qrange", "B_qrange", "A_art", "B_art", "A_gw", "B_gw", "palm_A", "lfn_A",
               "rfn_A", "pn_A", "lfd_A", "rfd_A", "pd_A", "lfdn_A", "rfdn_A", "pdn_A", "ABn", "ABd", "ABdn", "AB_sign"]
_KIND = {CC: 0, HC: 1, SC: 2}
_MOD = None
_ENGINES: dict = {}


def _module():
    global _MOD
    if _MOD is None:
        import fcntl
        here = Path(__file__).resolve().parent
        with open(here / ".build.lock", "w") as lock:       # many workers may start at once: one builds
            fcntl.flock(lock, fcntl.LOCK_EX)
            import mujoco
            so = list(here.glob("_fused*.so"))
            stamp = here / ".mujoco_version"                # the MuJoCo the module was built against (it links libmujoco)
            built_for = stamp.read_text().strip() if stamp.exists() else None
            if (not so or min(f.stat().st_mtime for f in so) < (here / "fused.cpp").stat().st_mtime    # missing or stale
                    or built_for != mujoco.__version__):
                subprocess.check_call([sys.executable, str(here / "setup.py"), "build_ext", "--inplace", "--force"],
                                      stdout=subprocess.DEVNULL)
                stamp.write_text(mujoco.__version__)
        sys.path.insert(0, str(here))
        import _fused  # noqa: E402
        _MOD = _fused
    return _MOD


def _pair(env, x, target) -> dict:
    const, dst, src = env.pview_spec(x, target)
    slot, idx = env.support_spec(x, target)          # (ObjWorld.pair_view: OR-ed after the copies)
    out = {"const": const, "src": np.asarray(src, np.int32), "dst": np.asarray(dst, np.int32),
           "or_dst": int(slot), "or_src": np.asarray(idx, np.int32)}
    if getattr(target, "support", False):            # a support spot (ObjWorld._support_contact)
        sp = env.support_contacts(x)
        out.update(sup_touch=np.asarray(sp["touch"], np.int32), sup_n=np.asarray(sp["n"], np.int32).ravel(),
                   sup_d=np.asarray(sp["d"], np.int32), sup_dn=np.asarray(sp["dn"], np.int32).ravel(),
                   sup_sign=np.asarray(sp["sign"], float), s_ab=int(VIEW_SLICES["A_B"][0]),
                   s_abn=int(VIEW_SLICES["ABn"][0]), s_abd=int(VIEW_SLICES["ABd"][0]),
                   s_abdn=int(VIEW_SLICES["ABdn"][0]))
    return out


def _relations(R) -> dict:
    """The relations and the mode's bits (relation index, role A or B) of a relation set."""
    rels = []
    for r in R.relations:
        flags = sorted(r.flags.items())
        rels.append({"kind": _KIND[r.kind], "delta": float(r.delta), "faces": np.array(r.faces, np.int32),
                     "flag_idx": np.array([CC_FLAGS.index(k) for k, _ in flags], np.int32),
                     "flag_val": np.array([int(v) for _, v in flags], np.int32),
                     "members": np.zeros(0) if r.members is None else np.ascontiguousarray(r.members, float).ravel()})
    names = [r.name for r in R.relations]
    bit_rel, bit_role = [], []
    for b in R.bit_names():
        role = 1 if b.endswith("@Y") else 0
        bit_rel.append(names.index(b[:-2] if role else b))
        bit_role.append(role)
    return {"rels": rels, "bit_rel": np.array(bit_rel, np.int32), "bit_role": np.array(bit_role, np.int32)}


def _tree(tree, W, kappa, Lmin) -> dict:
    data = np.asarray(tree.data, float)
    return {"W": np.asarray(W, float), "Zw": np.ascontiguousarray(data[:, :ZDIM]),
            "Laug": np.ascontiguousarray(data[:, ZDIM]),
            "kappa": float(kappa), "Lmin": float(Lmin)}


def _field(spec, field) -> None:
    """Phi as the cost reads it (PrimitiveCost.phi): the map's network (a field with ``net_spec``,
    bep.explore.qmap.NetField: its ensemble mean), or the field's compacted samples."""
    spec.update(cap=float(field.cap), trees={}, pooled=None, net=None, tau=0.0, k=1, unexplored=0.0)
    if hasattr(field, "net_spec"):
        spec["net"] = field.net_spec()
        return
    spec["trees"] = {int(m): _tree(t, field.W[m], field.kappas[m], Lmin) for m, (t, Lmin) in field.trees.items()}
    if field.pooled is not None:
        t, Lmin, kp = field.pooled
        spec["pooled"] = _tree(t, field.W_pooled, kp, Lmin)
    spec.update(tau=float(field.tau), k=int(field.k), unexplored=float(FIELD["unexplored_s"]))


def _target(cost) -> tuple:
    """Fused.set_target's arguments: the field's Phi, or the distance to the cost's waypoint."""
    if cost.wp is None:
        return False, False, np.zeros(ZDIM), np.ones(ZDIM), -1, 0.0, float(EXEC["terminal_weight"])
    z, m = cost.wp
    return (True, m == cost.prim.goal_mode, np.asarray(z, float), np.asarray(cost.prim.metric_of(m), float), int(m),
            float(EXEC["hop_mode_penalty"]), float(EXEC["hop_terminal"]))


class Engine:
    """One fused evaluator (per thread count), its spec set for whichever cost is evaluated."""

    def __init__(self, threads: int):
        self.f = _module().Fused(int(threads))
        self.current, self.wp = None, ()

    def evaluate(self, cost, model, x0, controls, substeps, mocap: bool = False) -> np.ndarray:
        if self.current is not cost:
            self.f.set_spec(cost.native_spec)
            self.current, self.wp = cost, ()
        if self.wp is not cost.wp:
            self.f.set_target(*_target(cost))
            self.wp = cost.wp
        out = self.f.evaluate(int(model._address), np.ascontiguousarray(x0, float),
                              np.ascontiguousarray(controls, float), int(substeps), bool(mocap))
        cost.last_goal = self.f.last_goal()     # the goal reward each rollout earned (share)
        return out


def engine(threads: int) -> Engine:
    if threads not in _ENGINES:
        _ENGINES[threads] = Engine(threads)
    return _ENGINES[threads]


def attach(cost) -> None:
    """Give a PrimitiveCost its native specification (``cost.native_spec``)."""
    env, prim = cost.env, cost.prim
    G, w_open, scale = cost.goals if cost.goals is not None else (np.zeros((0, ZDIM)), 0.0, 1.0)
    Gw = cost.goal_w if cost.goal_w is not None else np.ones(len(G))
    spec = {"off": np.array([VIEW_SLICES[f][0] for f in VIEW_FIELDS], np.int32), "view_dim": int(VIEW_DIM),
            "main": _pair(env, cost.x, cost.target), "hc_zero": bool(prim.kind == HC and not prim.x_is_part),
            **_relations(prim.R),
            "goal_mode": int(prim.goal_mode), "goal_slice": np.asarray(prim.goal_slice, np.int32),
            "cutoff": float(DIST_CUTOFF), "rest_speed": float(PROBE["rest_speed"]),
            "phi_w": cost.dt * EXEC["phi_weight"],
            "pmax0": float(EXEC["terminal_weight"] * cost.field.cap),           # PrimitiveCost.phi_max
            "pmaxH": float(cost.dt * EXEC["phi_weight"] * cost.field.cap),
            "barrier_d": np.asarray(cost.barrier_d, np.int32), "barrier_w": float(EXEC["barrier_weight"]),
            "barrier_sigma": float(EXEC["barrier_sigma"]), "barrier_tau": float(EXEC["barrier_tau"]),
            "barrier_dt": float(cost.dt), "goal_reward": float(EXEC["goal_reward"]),
            "goals": np.ascontiguousarray(G, float).ravel(), "goal_w": np.ascontiguousarray(Gw, float),
            "goal_w_open": float(w_open),
            "goal_scale": float(scale)}                    # max over goals of goal_w x exp(-d / scale)
    _field(spec, cost.field)
    cost.native_spec = spec
