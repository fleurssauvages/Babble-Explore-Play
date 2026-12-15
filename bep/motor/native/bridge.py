"""Fused native rollouts: simulate and evaluate the primitives' costs in C++ (fused.cpp, next to this file).

``attach(cost)`` gives a cost object (bep.motor.costs.PrimitiveCost) a ``native`` evaluator; bep.motor.mppi.SpikeMPPI then calls it instead of mujoco.rollout +
the Python cost (SpikeMPPI attaches it on first use).  The C++ code mirrors the
Python implementation term by term (identical costs to ~1e-15).  Set BEP_NATIVE=0 to disable.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import numpy as np

from ...config import EXEC, PROBE
from ...world.geometry import characteristic_length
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
            so = list(here.glob("_fused*.so"))
            if not so or min(f.stat().st_mtime for f in so) < (here / "fused.cpp").stat().st_mtime:   # missing or stale
                subprocess.check_call([sys.executable, str(here / "setup.py"), "build_ext", "--inplace"],
                                      stdout=subprocess.DEVNULL)
        sys.path.insert(0, str(here))
        import _fused  # noqa: E402
        _MOD = _fused
    return _MOD


def enabled() -> bool:
    return os.environ.get("BEP_NATIVE", "1") != "0"


def _pair(env, x, target) -> dict:
    const, dst, src = env.pview_spec(x, target)
    slot, idx = env.support_spec(x, target)          # (ObjWorld.pair_view: OR-ed after the copies)
    out = {"const": const, "src": np.asarray(src, np.int32), "dst": np.asarray(dst, np.int32),
           "or_dst": int(slot), "or_src": np.asarray(idx, np.int32)}
    if getattr(target, "support", False):            # a support spot (ObjWorld._support_contact)
        from ...world.objects import VIEW_SLICES
        sp = env.support_contacts(x)
        out.update(sup_touch=np.asarray(sp["touch"], np.int32), sup_n=np.asarray(sp["n"], np.int32).ravel(),
                   sup_d=np.asarray(sp["d"], np.int32), sup_dn=np.asarray(sp["dn"], np.int32).ravel(),
                   sup_sign=np.asarray(sp["sign"], float), s_ab=int(VIEW_SLICES["A_B"][0]),
                   s_abn=int(VIEW_SLICES["ABn"][0]), s_abd=int(VIEW_SLICES["ABd"][0]),
                   s_abdn=int(VIEW_SLICES["ABdn"][0]))
    return out


def _relations(R) -> tuple[list, np.ndarray, np.ndarray]:
    rels = _relations_list(R.relations)
    names = [r.name for r in R.relations]
    bit_rel, bit_role = [], []
    for b in R.bit_names():
        role = 1 if b.endswith("@Y") else 0
        bit_rel.append(names.index(b[:-2] if role else b))
        bit_role.append(role)
    return rels, np.array(bit_rel, np.int32), np.array(bit_role, np.int32)


def _relations_list(relations) -> list:
    rels = []
    for r in relations:
        flags = sorted(r.flags.items())
        rels.append({"kind": _KIND[r.kind], "delta": float(r.delta), "faces": np.array(r.faces, np.int32),
                     "flag_idx": np.array([CC_FLAGS.index(k) for k, _ in flags], np.int32),
                     "flag_val": np.array([int(v) for _, v in flags], np.int32),
                     "members": np.zeros(0) if r.members is None else np.ascontiguousarray(r.members, float).ravel()})
    return rels


def _tree(tree, W, kappa, Lmin) -> dict:
    data = np.asarray(tree.data, float)
    return {"W": np.asarray(W, float), "Zw": np.ascontiguousarray(data[:, :ZDIM]),
            "Laug": np.ascontiguousarray(data[:, ZDIM]),
            "kappa": float(kappa), "Lmin": float(Lmin)}


def _base(env, prim, x, target) -> dict:
    rels, bit_rel, bit_role = _relations(prim.R)
    pair = _pair(env, x, prim.reference(env, x, target))
    return {"off": np.array([VIEW_SLICES[f][0] for f in VIEW_FIELDS], np.int32), "view_dim": int(VIEW_DIM),
            "main": pair,
            "hc_zero": bool(prim.kind == HC and not prim.x_is_part), "rels": rels, "bit_rel": bit_rel,
            "bit_role": bit_role, "goal_mode": int(prim.goal_mode), "goal_slice": np.asarray(prim.goal_slice, np.int32),
            "rest_tilt": float(prim.R.rest_tilt),
            "speed_scale": float(characteristic_length(pair["const"][VIEW_SLICES["B_ext"]])),
            "keep_rel": np.zeros(0, np.int32), "keep_pair": [], "leave_quat": np.zeros(0, np.int32),
            "leave_vel": np.zeros(0, np.int32), "w_break": 0.0, "w_step": 0.0, "leave_w": 0.0,
            "leave_length": np.zeros(0),
            "trees": {}, "pooled": None, "tau": 0.05, "unexplored": 0.0,
            "cap": 1e9, "k": 1, "z_target": np.zeros(ZDIM), "W_dist": np.ones(ZDIM), "m_target": -1,
            "mode_penalty": 0.0, "terminal": 0.0, "phi_w": 0.0, "safety_w": 0.0, "cost_type": 0, "wp_resid": 0, "progress_final": 0,
            "barrier_d": np.zeros(0, np.int32), "barrier_w": 0.0, "goal_reward": 0.0, "cutoff": float(DIST_CUTOFF),
            "rest_speed": float(PROBE["rest_speed"])}


def _field(spec, field) -> None:
    spec["trees"] = {int(m): _tree(t, field.W[m], field.kappas[m], Lmin) for m, (t, Lmin) in field.trees.items()}
    if field.pooled is not None:
        t, Lmin, kp = field.pooled
        spec["pooled"] = _tree(t, field.W_pooled, kp, Lmin)
    from ...config import FIELD
    spec.update(tau=float(field.tau), cap=float(field.cap), k=int(field.k), unexplored=float(FIELD["unexplored_s"]))


def _terms(spec, cost, env, Rall) -> None:
    """The spec of PrimitiveCost._terms_cost: Phi as the field or map gives it (no blending, the map's mean
    only), the goal reward if listed, the keep term (its instances as PrimitiveCost.keep_inst, until the goal holds),
    the barriers PrimitiveCost kept; no safety or leave-alone terms."""
    from ...world.geometry import Spot
    terms = cost.terms
    spec.update(blend=0, keep_until_goal=1, safety_w=0.0, w_break=float(cost.w_break), w_step=float(cost.w_step),
                leave_quat=np.zeros(0, np.int32), leave_vel=np.zeros(0, np.int32), leave_length=np.zeros(0),
                barrier_d=np.asarray(cost.barrier_d, np.int32), barrier_t=np.asarray(cost.barrier_t, np.int32))
    if "goal" not in terms:
        spec["goal_reward"] = 0.0
    if spec.get("net") is not None:
        spec["net"] = dict(spec["net"], unc=0.0, support_pooled=None)
        spec["net"].pop("support", None)
    if "phi" not in terms:                         # no field: Phi 0 everywhere
        spec.update(trees={}, pooled=None, net=None, cap=0.0)
    names = [r.name for r in cost.prim.R.relations]
    extra = [k.r for k in cost.keep_inst if k.r.name not in names]
    extra = list({r.name: r for r in extra}.values())
    rels = spec["rels"][:len(names)] + _relations_list(extra)
    names = names + [r.name for r in extra]
    keep_rel, keep_pair = [], []
    for k in cost.keep_inst:
        if k.kind == SC:
            a, b = k.x, next(n for n in env.cubes if n != k.x)
        elif k.kind == HC:
            a, b = k.y, Spot(0.0, 0.0, 0.0, support=True)
        else:
            a, b = k.x, k.y
        keep_rel.append(names.index(k.r.name))
        keep_pair.append(_pair(env, a, b))
    spec.update(rels=rels, keep_rel=np.array(keep_rel, np.int32), keep_pair=keep_pair)


class Engine:
    """One fused evaluator (per thread count), the spec set lazily for whichever cost is evaluated."""

    def __init__(self, threads: int):
        self.f = _module().Fused(int(threads))
        self.current, self.ver = None, 0

    def evaluate(self, cost, model, x0, controls, substeps, mocap: bool = False):
        ver = getattr(cost, "native_ver", 0)
        if self.current is not cost or self.ver != ver:
            self.f.set_spec(cost.native_spec)
            self.current, self.ver = cost, ver
        out = self.f.evaluate(int(model._address), np.ascontiguousarray(x0, float),
                              np.ascontiguousarray(controls, float), int(substeps), bool(mocap))
        cost.last_goal = np.asarray(self.f.last_goal())     # the goal reward each rollout earned (share)
        return out


def engine(threads: int) -> Engine:
    if threads not in _ENGINES:
        _ENGINES[threads] = Engine(threads)
    return _ENGINES[threads]


def attach(cost):
    """Give a cost object its native specification (returns the cost)."""
    cost.native = False
    if not enabled() or not hasattr(getattr(cost, "prim", None), "metric_of"):     # a discovered primitive
        return cost
    name = type(cost).__name__
    if name == "PrimitiveCost":
        spec = _base(cost.env, cost.prim, cost.x, cost._target_arg)
        _field(spec, cost.field)
        env = cost.env
        spec.update(phi_w=cost.dt * EXEC["phi_weight"],
                    safety_w=EXEC["side_effect_weight"] * EXEC["phi_weight"] * cost.dt * EXEC["side_effects"],
                    terminal=EXEC["terminal_weight"], w_break=float(cost.w_break), w_step=float(cost.w_step),
                    leave_w=float(cost.w_step))
        names = [r.name for r in cost.prim.R.relations]
        Rall = getattr(cost.prim, "Rall", cost.prim.R)
        extra = [r for r in Rall.relations if r.name not in names and any(k.rel == r.name for k in cost.keep)]
        if extra:                                      # kept relations of other learnings: appended, no mode bit
            spec["rels"] = spec["rels"] + _relations_list(extra)
            names = names + [r.name for r in extra]
        keep_rel, keep_pair = [], []
        for k in (cost.keep if getattr(cost, "terms", None) is None else []):   # (the listed terms: _terms)
            r = Rall.get(k.rel)
            other = next(n for n in env.cubes if n != k.x) if r.kind == SC else k.y
            keep_rel.append(names.index(k.rel))
            keep_pair.append(_pair(env, k.x, other))
        spec["keep_rel"], spec["keep_pair"] = np.array(keep_rel, np.int32), keep_pair
        spec["leave_quat"] = np.array([env.sidx[f"{n}_quat"][0] for n in cost.others], np.int32)
        spec["leave_vel"] = np.array([env.sidx[f"{n}_vel"][0] for n in cost.others], np.int32)
        spec["leave_length"] = np.array([env.shape(n).length for n in cost.others])
        spec["progress_final"] = 1                  # progress on the final snapshot only (world.PrimitiveCost)
        spec.update(barrier_d=np.asarray(cost.barrier_d, np.int32),
                    barrier_t=np.asarray(cost.barrier_t, np.int32),
                    barrier_sigma_table=float(EXEC["barrier_sigma_table"]),
                    barrier_sigma=float(EXEC["barrier_sigma"]), barrier_tau=float(EXEC["barrier_tau"]),
                    barrier_dt=float(cost.dt),
                    pmax0=float(EXEC["terminal_weight"] * cost.field.cap),           # PrimitiveCost.phi_max
                    pmaxH=float(cost.dt * EXEC["phi_weight"] * cost.field.cap))
        spec.update(barrier_w=float(EXEC["barrier_weight"]),
                    goal_reward=float(EXEC["goal_reward"]))
        if cost.goals is not None:                     # PrimitiveCost.goal_weight
            G, w_open, scale = cost.goals
            spec.update(goals=np.ascontiguousarray(G, float).ravel(), goal_w_open=float(w_open),
                        goal_scale=float(scale))
        if getattr(cost, "terms", None) is not None:     # only the listed terms (PrimitiveCost._terms_cost)
            _terms(spec, cost, env, Rall)
    else:
        return cost
    cost.native_spec = spec
    cost.native = True
    if getattr(cost, "wp", None) is not None:          # a waypoint set before the first evaluation
        cost.set_waypoint(*cost.wp)
    return cost
