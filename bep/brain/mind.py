"""Imagine and dream: calls run in a simulated copy of the scene, apart from play's executed calls.

Both build a state and run the schemas' calls from it with the learning's executor; their records (mind.jsonl)
are tagged by source ("imagined", "dreamed", "relabeled") and weighted below executed calls (MIND['weight']) in
every model fit: the effect models, the preconditions and their splits.  Competences and held-out checks use
executed calls only.

* Composed scenes (imagine, and dream's recombination): bodies of a random layout are put in relation with
  each other, each relation instance (q, u, v) at a relative pose taken from a source: the goal nodes of the
  primitive making q (what exploration reached), or remembered instances (poses read from the states play
  started its calls from).  A support is never moved once something rests on it, so the instances compose
  into stacks and rows.  A scene is kept only if, after settling, every composed instance holds with every
  body at rest.
* Imagine (an activity, bep.learn): from a composed scene (or a random layout), the goal whose imagined plan
  has a success probability nearest 1/2 is pursued with the brain; each call records the effect model's
  predicted success, and the block's competence is how well those predictions matched the calls' outcomes.
* Dream (at sleep): play's calls of the epoch are replayed from their recorded start states (failures first):
  * counterfactuals: other calls from the same start (another primitive, body, target);
  * hindsight: a call that missed its goal but made another relation of X counts as a success of the primitive
    making that relation, from the same start (its context read again for that primitive);
  * recombination: the relation instances of the remembered states give relative poses for new scenes,
    kept for the next epochs' imagine blocks;
  * consolidation: the records join the models' fits at this sleep (bep.play.schemas runs after the dream).
"""
from __future__ import annotations

import numpy as np

from ..config import MIND, PROBE, TABLE
from ..world.geometry import Spot, characteristic_length, quat_to_mat, yaw_q
from ..world.graph import as_tuples, object_poses, relation_graph
from ..world.objects import VIEW_S


# ------------------------------------------------------------------ poses
def _pose(env, n):
    """World position and yaw of free body n."""
    a = env.cube_qadr[n]
    q = env.data.qpos[a + 3:a + 7]
    R = quat_to_mat(np.asarray(q, float))
    return np.array(env.data.qpos[a:a + 3], float), float(np.arctan2(R[1, 0], R[0, 0]))


def _relative(env, u, v):
    """u relative to v: position in v's yaw frame (metres) and yaw difference."""
    from ..world.env import yaw_rot
    pu, yu = _pose(env, u)
    pv, yv = _pose(env, v)
    return yaw_rot(-yv) @ (pu - pv), yu - yv


def goal_poses(lib, R) -> dict:
    """Relative poses (X relative to Y, kinds of X and Y) of the goal nodes of the object-object primitives with a
    body as Y: what exploration reached.  {relation: [(kinds, pXY, yawXY), ...]}"""
    from ..explore.primitive import ctx_pair
    from ..world.relations import CC
    out: dict = {}
    for t, (prim, field, *_) in lib.items():
        if prim.kind != CC:
            continue
        archive = field.roadmap._archive
        for nd in archive.nodes:
            if not nd.goal or ctx_pair(nd.B_pose)[1] == "spot":
                continue
            cfg = prim.node_cfg(nd)
            out.setdefault(t, []).append((tuple(cfg.pair), np.asarray(cfg.pXY, float), float(cfg.yawXY)))
    return out


def memory_poses(env, R) -> dict:
    """Relative poses of the relation instances between bodies holding in the current state."""
    cc = {r.name for r in R.cc}
    out: dict = {}
    for q, u, v in as_tuples(relation_graph(env, R)):
        if q in cc and v != TABLE and u in env.free and v in env.free:
            p, yaw = _relative(env, u, v)
            out.setdefault(q, []).append(((env.kinds[u], env.kinds[v]), p, yaw))
    return out


def _at_rest(env) -> bool:
    for n in env.free:
        d = env.cube_dadr[n]
        if np.linalg.norm(env.data.qvel[d:d + 3]) >= PROBE["rest_speed"] * characteristic_length(env.shape(n).half):
            return False
    return True


def compose(env, R, rng, poses: dict) -> dict | None:
    """A composed scene in ``env`` (see the module docstring): {"state", "ctrl", "instances"}, or None."""
    import mujoco
    from ..world.objects import apply_layout
    from ..world.scenes import random_layout
    from ..world.env import yaw_rot
    rels = [q for q, lst in poses.items() if lst]
    bodies = list(env.free)
    if not rels or len(bodies) < 2:
        return None
    for _ in range(MIND["compose_tries"]):
        layout, joints = random_layout(env, rng)
        apply_layout(env, layout, joints=joints)
        env.turn_home_hand(rng)
        support: dict = {}                     # u -> v (u rests on / against v)
        moved, made = set(), []
        k = int(rng.integers(1, len(bodies)))
        for _ in range(k):
            q = rels[int(rng.integers(len(rels)))]
            v = bodies[int(rng.integers(len(bodies)))]
            above = {v}                        # v's supports, transitively: u must not be among them (no cycles)
            w = v
            while w in support:
                w = support[w]
                above.add(w)
            cand = [u for u in bodies if u not in moved and u not in above and u not in support.values()]
            if not cand:
                continue
            u = cand[int(rng.integers(len(cand)))]
            same = [p for p in poses[q] if p[0] == (env.kinds[u], env.kinds[v])] or poses[q]
            _, pXY, yawXY = same[int(rng.integers(len(same)))]
            pv, yv = _pose(env, v)
            pu = pv + yaw_rot(yv) @ pXY
            env.place_cube(u, float(pu[0]), float(pu[1]), yv + yawXY, z=float(pu[2]), quat=yaw_q(yv + yawXY))
            support[u] = v
            moved.add(u)
            made.append((q, u, v))
        if not made:
            continue
        mujoco.mj_forward(env.model, env.data)
        if env.bad_penetration():
            continue
        mujoco.mj_step(env.model, env.data, nstep=max(1, int(MIND["compose_settle_s"] / env.model.opt.timestep)))
        held = set(as_tuples(relation_graph(env, R)))
        if all(i in held for i in made) and _at_rest(env):
            return {"state": env.get_state(), "ctrl": env.data.ctrl.copy(), "instances": [list(i) for i in made]}
    return None


def _goal_poses_cached(lib, R, key):
    from ..workers import CACHE
    if CACHE.get("mind_poses_key") != key:
        CACHE["mind_poses"], CACHE["mind_poses_key"] = goal_poses(lib, R), key
    return CACHE["mind_poses"]


def _restore(env, state, ctrl) -> None:
    import mujoco
    env.set_state(np.asarray(state, float), np.asarray(ctrl, float))
    mujoco.mj_forward(env.model, env.data)


def _tag(rec: dict, source: str, **kw) -> dict:
    rec.update(source=source, weight=float(MIND["weight"][source]), **kw)
    return rec


# ------------------------------------------------------------------ imagine (worker side)
def imagine_episode(task: dict) -> dict:
    """From a composed scene (a dream's, or one composed from the goal nodes) or a random layout, pursue the
    imagined goal of intermediate predicted difficulty with the brain; every call is recorded as imagined, with
    the effect model's predicted success before it."""
    from ..brain.goal import Goal
    from ..play.play import _tgt, call_and_record
    from .imagine import _choose_goal, _setup
    got = _setup(task)
    empty = {"recs": [], "starts": [], "pred": None, "real": None, "composed": False}
    if got is None:
        return empty
    env, R, lib, brain, s0, rng, poses = got
    composed = False
    if rng.random() < MIND["compose_p"]:
        scenes = task.get("scenes") or []
        if scenes and rng.random() < 0.5:                         # a scene recombined from memory by a dream
            sc = scenes[int(rng.integers(len(scenes)))]
            _restore(env, sc["state"], sc["ctrl"])
            composed = True
        else:                                                     # composed from what exploration reached
            got_scene = compose(env, R, rng, _goal_poses_cached(lib, R, (task["run"], task["version"], tuple(sorted(lib)))))
            composed = got_scene is not None
        if not composed:                                          # (compose left a random layout: start again)
            got = _setup(task)
            env, R, lib, brain, s0, rng, poses = got
        else:
            s0 = brain.model.abstract(as_tuples(relation_graph(env, R)))
            poses = object_poses(env)
    g = _choose_goal(brain, s0, poses, R, rng)
    if g is None:
        return empty
    req_l, n, pred = g
    req = set(map(tuple, req_l))
    cc, hc = {r.name for r in R.cc}, [r.name for r in R.hc]
    forbid = {(q, u, v) for q in cc for u in env.cubes for v in env.cubes if u != v and (q, u, v) not in req}
    goal = Goal(req, hc, True, forbid)
    brain.set_goal(goal)
    recs, starts = [], []
    models = brain.model.models
    for step in range(n + 2):
        rels = as_tuples(relation_graph(env, R))
        if goal.unmet(rels) == 0:
            break
        p0 = object_poses(env)
        key, spot, info = brain.decide(rels, p0)
        if key is None:
            break
        t, x, tt = key
        target = Spot(float(spot[0]), float(spot[1]), 0.0) if tt == "spot" else tt
        p_pred = float(models[t].p_ok(set(rels), p0, x, _tgt(target))) if t in models else None
        rec, start = call_and_record(env, R, lib, t, x, target)
        _tag(rec, "imagined", imagined_goal=sorted(map(list, req)), episode=task["seed"], step=step,
             p_pred=None if p_pred is None else round(p_pred, 4), composed=composed)
        recs.append(rec)
        starts.append(start)
        brain.observe(rels, key, rec["time"], as_tuples(relation_graph(env, R)), object_poses(env), rec["result"])
    real = float(goal.unmet(as_tuples(relation_graph(env, R))) == 0)
    return {"recs": recs, "starts": starts, "pred": pred, "real": real, "goal": sorted(map(list, req)),
            "composed": composed}


# ------------------------------------------------------------------ dream (worker side)
def _context_record(env, R, lib, rec: dict, t: str, x: str, target) -> dict:
    """A relabelled call's record: the original call's facts, its context at the start read for primitive t."""
    from ..babble.events import flags
    from ..play.play import _tgt
    prim, field, *_ = lib[t]
    view0 = env.pair_view(env.sensors(), x, prim.reference(env, x, target))
    rel0 = prim.rel(env, view0, VIEW_S)
    z0, m0 = rel0["z"], int(rel0["mode"])
    phi0, hop0 = float(field.value(z0, m0)), float(field.roadmap.near(z0, m0))
    out = {k: rec[k] for k in ("objects", "parts", "shapes", "before", "after", "pose_before", "pose_after",
                               "relations", "result", "time", "state0", "ctrl0") if k in rec}
    out.update(primitive=t, x=x, target=_tgt(target), success=True, flags0=[int(v) for v in flags(view0)],
               phi0=round(phi0, 3), hop0=round(hop0, 3) if np.isfinite(hop0) else None)
    return out


def dream_state(task: dict) -> dict:
    """Replay one remembered call's start: hindsight relabels, counterfactual calls, and the relative poses of
    the relation instances met (for recombination)."""
    from ..explore.field import covered
    from ..explore.library import bindings, resolve_target
    from ..play.effect import made_instance
    from ..play.play import _library, _tgt, call_and_record
    from ..world.relations import CC, HC
    env, R, lib, _ = _library(task["run"], task["version"], task["scene"])
    rng = np.random.default_rng(task["seed"])
    rec = task["rec"]
    out = {"recs": [], "poses": {}}

    def remember():
        for q, lst in memory_poses(env, R).items():
            out["poses"].setdefault(q, []).extend(lst)
    _restore(env, rec["state0"], rec["ctrl0"])
    remember()
    origin = {"dream_of": [rec.get("epoch"), rec.get("episode"), rec.get("step")]}
    # hindsight: what the call made of X instead of its goal
    if not rec["success"]:
        before, after = {tuple(i) for i in rec["before"]}, {tuple(i) for i in rec["after"]}
        x = rec["x"]
        for q, u, v in sorted(after - before):
            if q not in lib:
                continue
            kind = lib[q][0].kind
            if kind == HC and v == x:
                call = (q, x, None)
            elif kind == CC and u == x:
                call = (q, x, Spot(*rec["pose_after"][x][:2], 0.0) if v == TABLE else v)
            else:
                continue
            if call[0] == rec["primitive"] and _tgt(call[2]) == rec["target"]:
                continue
            _restore(env, rec["state0"], rec["ctrl0"])
            out["recs"].append(_tag(_context_record(env, R, lib, rec, *call), "relabeled", **origin))
    # counterfactuals: other calls from the same start
    _restore(env, rec["state0"], rec["ctrl0"])
    rels = as_tuples(relation_graph(env, R))
    cands = []
    for t in lib:
        prim, field, *_ = lib[t]
        for x, y in bindings(env, prim):
            target = resolve_target(env, y, rng)
            if made_instance(prim.kind, t, x, target) in rels:
                continue
            if t == rec["primitive"] and x == rec["x"] and (_tgt(target) == rec["target"] or y == "spot"):
                continue
            rel = prim.rel(env, env.pair_view(env.sensors(), x, prim.reference(env, x, target)), VIEW_S)
            if covered(prim, field, rel["z"], int(rel["mode"]), pair=prim.role_pair(env, x, target)):
                cands.append((t, x, target))
    for i in rng.permutation(len(cands))[:MIND["dream_alternatives"]]:
        t, x, target = cands[int(i)]
        _restore(env, rec["state0"], rec["ctrl0"])
        r, _ = call_and_record(env, R, lib, t, x, target)
        out["recs"].append(_tag(r, "dreamed", **origin))
        remember()
    return out


def compose_task(task: dict) -> dict:
    """Compose scenes from remembered relative poses (a dream's recombination)."""
    from ..play.play import _library
    env, R, lib, _ = _library(task["run"], task["version"], task["scene"])
    rng = np.random.default_rng(task["seed"])
    poses = {q: [(tuple(k), np.asarray(p, float), float(y)) for k, p, y in lst] for q, lst in task["poses"].items()}
    out = []
    for _ in range(task["n"]):
        sc = compose(env, R, rng, poses)
        if sc is not None:
            out.append({"state": sc["state"].tolist(), "ctrl": sc["ctrl"].tolist(), "instances": sc["instances"]})
    return {"scenes": out}


# ------------------------------------------------------------------ the loop extensions
class DreamExtension:
    """Sleep: replay the epoch's calls (counterfactuals, hindsight), recombine remembered scenes; the records
    join the fits of this sleep (it runs before the schemas' extension)."""

    def __init__(self):
        self.scenes: list = []

    def sleep(self, loop) -> dict:
        import json
        import pickle
        from ..config import task_seed
        from ..play.play import library_version
        if not MIND["enabled"] or not loop.prims:
            return {}
        loop._write_library()
        if not (loop.out / "primitives.json").exists() or not json.loads((loop.out / "primitives.json").read_text()):
            return {}
        epoch = loop.epoch
        recent = [r for r in loop.player.history if r.get("epoch") == epoch and "state0" in r
                  and r.get("source", "executed") == "executed"]
        rng = np.random.default_rng(task_seed(loop.seed + 13, epoch))
        fails = [r for r in recent if not r["success"]]
        oks = [r for r in recent if r["success"]]
        n = MIND["dream_states"] * loop.pool.n
        pick = [fails[i] for i in rng.permutation(len(fails))[:n]]
        pick += [oks[i] for i in rng.permutation(len(oks))[:max(0, n - len(pick))]]
        if not pick:
            return {"dream": {"replayed": 0}}
        version = library_version(loop.out)
        base = {"run": str(loop.out), "version": version, "scene": loop.scene_name}
        outs = loop.pool.map("bep.brain.mind:dream_state",
                             [dict(base, rec=r, seed=task_seed(loop.seed + 17, epoch * 1000 + k))
                              for k, r in enumerate(pick)])
        recs = [r for o in outs for r in o["recs"]]
        for r in recs:
            r["epoch"] = epoch
        loop.player.add_mind(recs)
        # recombination: scenes from the remembered relative poses, for the next epochs' imagine blocks
        poses: dict = {}
        for o in outs:
            for q, lst in o["poses"].items():
                poses.setdefault(q, []).extend([list(k), np.asarray(p).tolist(), float(y)] for k, p, y in lst)
        scenes = []
        if poses:
            got = loop.pool.map("bep.brain.mind:compose_task",
                                [dict(base, poses=poses, n=2, seed=task_seed(loop.seed + 19, epoch * 1000 + k))
                                 for k in range(loop.pool.n)])
            scenes = [s for g in got for s in g["scenes"]]
        self.scenes = (self.scenes + scenes)[-MIND["scenes_cap"]:]
        with open(loop.out / "mind_scenes.pkl", "wb") as f:
            pickle.dump(self.scenes, f)
        by = {}
        for r in recs:
            c = by.setdefault(r["source"], [0, 0])
            c[0] += bool(r["success"])
            c[1] += 1
        return {"dream": {"replayed": len(pick), "failed_replayed": min(len(fails), n),
                          "records": {k: f"{a}/{b}" for k, (a, b) in by.items()},
                          "scenes": len(scenes), "scenes_kept": len(self.scenes)}}

    def activities(self, loop) -> list:
        return []

    def load(self, loop) -> None:
        import pickle
        p = loop.out / "mind_scenes.pkl"
        if p.exists():
            with open(p, "rb") as f:
                self.scenes = pickle.load(f)


def imagine_competence(outs) -> tuple[float | None, dict]:
    """How well the effect models predicted the imagined calls (1 - mean |predicted - outcome|), and stats."""
    calls = [r for o in outs for r in o["recs"] if r.get("p_pred") is not None]
    err = [abs(r["p_pred"] - float(r["success"])) for r in calls]
    st = {"calls": sum(len(o["recs"]) for o in outs), "predicted_calls": len(calls),
          "composed": sum(bool(o.get("composed")) for o in outs),
          "call_success": round(float(np.mean([r["success"] for o in outs for r in o["recs"]])), 3)
          if any(o["recs"] for o in outs) else None,
          "mean_abs_error": round(float(np.mean(err)), 3) if err else None}
    return (1.0 - float(np.mean(err))) if err else None, st
