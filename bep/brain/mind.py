"""Dream: at sleep, calls run in a simulated copy of the scene, apart from play's executed calls.

The dream restores play's recorded start states and runs the schemas' calls from them with the learning's
executor; its records (mind.jsonl) are tagged by source ("dreamed", "relabeled") and weighted below executed
calls (MIND['weight']) in every model fit: the effect models, the preconditions and their splits.  Competences
and held-out checks use executed calls only.

* Replay: play's executed calls are replayed from their recorded start states, each at most once, drawn from the
  whole history by recency and by how much their outcome surprised the success model (failed and successful ones,
  MIND["dream_fail_share"]):
  * counterfactuals: other calls from the same start (another primitive, body, target);
  * hindsight: a call that missed its goal but made another relation of X counts as a success of the primitive
    making that relation, from the same start (its context read again for that primitive);
  * consolidation: the records join the models' fits at this sleep (the dream is the first sleep extension: the
    map and bep.play.schemas run after it).
* Recombination: the relation instances of the remembered states give relative poses, and bodies of a random
  layout are put in relation with each other at those poses.  A support is never moved once something rests on
  it, so the instances compose into stacks and rows.  A scene is kept only if, after settling, every composed
  instance holds with every body at rest.
* The dream's states, its composed scenes, the starts it replayed and where its calls ended at rest
  (dream_states.pkl; dream_replays.pkl keeps the starts and ends apart for a resume), are the scene starts of babble (bep.learn.Loop.schema_bases) and of exploration (its start
  states, bep.explore); a dreamed call that failed hands its start to its schema's exploration, as a failed play
  call does (bep.learn.Loop.add_failures).
"""
from __future__ import annotations

import numpy as np

from ..config import MIND, PLAY, PROBE, TABLE
from ..world.geometry import Spot, characteristic_length, quat_to_mat, yaw_q
from ..world.graph import as_tuples, relation_graph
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


def _restore(env, state, ctrl) -> None:
    import mujoco
    env.set_state(np.asarray(state, float), np.asarray(ctrl, float))
    mujoco.mj_forward(env.model, env.data)


def _tag(rec: dict, source: str, **kw) -> dict:
    rec.update(source=source, weight=float(MIND["weight"][source]), **kw)
    return rec


def _context_record(env, R, lib, rec: dict, t: str, x: str, target) -> dict:
    """A relabelled call's record: the original call's facts, its context at the start read for primitive t.  It
    finished as far as t goes (result "done"); its duration is the original call's, not the time t's relation
    took, so it is marked unknown (``time_known``: the duration models leave it out)."""
    from ..babble.events import flags
    from ..play.play import _tgt
    prim, field, *_ = lib[t]
    view0 = env.pair_view(env.sensors(), x, prim.reference(env, x, target))
    rel0 = prim.rel(env, view0, VIEW_S)
    z0, m0 = rel0["z"], int(rel0["mode"])
    phi0, hop0 = float(field.value(z0, m0)), float(field.roadmap.near(z0, m0))
    out = {k: rec[k] for k in ("objects", "parts", "shapes", "before", "after", "pose_before", "pose_after",
                               "relations", "rel_keys", "time", "state0", "ctrl0") if k in rec}
    out.update(primitive=t, x=x, target=_tgt(target), success=True, result="done", time_known=False,
               flags0=[int(v) for v in flags(view0)],
               phi0=round(phi0, 3), hop0=round(hop0, 3) if np.isfinite(hop0) else None)
    return out


def dream_state(task: dict) -> dict:
    """Replay one remembered call's start: hindsight relabels, counterfactual calls, and the relative poses of
    the relation instances met (for recombination)."""
    from ..explore.field import covered
    from ..explore.library import bindings, resolve_target
    from ..play.effect import displacement, made_instance
    from ..play.play import _library, _tgt, call_and_record
    from ..world.relations import CC, HC
    env, R, lib, _ = _library(task["run"], task["version"], task["scene"])
    rng = np.random.default_rng(task["seed"])
    rec = task["rec"]
    out = {"recs": [], "poses": {}, "fails": [], "ends": []}

    def remember():
        for q, lst in memory_poses(env, R).items():
            out["poses"].setdefault(q, []).extend(lst)
    _restore(env, rec["state0"], rec["ctrl0"])
    remember()
    origin = {"dream_of": [rec.get("epoch"), rec.get("episode"), rec.get("step")]}
    # hindsight: what the call made of X instead of its goal (an object-object relation only if X moved: one
    # that appears while X stays put held but for the hand, bep.play.effect.call_succeeded)
    if not rec["success"]:
        before, after = {tuple(i) for i in rec["before"]}, {tuple(i) for i in rec["after"]}
        x = rec["x"]
        moved = displacement(rec["pose_before"], rec["pose_after"], x, env.shape(x))
        for q, u, v in sorted(after - before):
            if q not in lib:
                continue
            kind = lib[q][0].kind
            if kind == HC and v == x:
                call = (q, x, None)
            elif kind == CC and u == x and moved >= PLAY["min_move"]:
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
            target = resolve_target(env, y, rng, x)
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
        r, start = call_and_record(env, R, lib, t, x, target)
        out["recs"].append(_tag(r, "dreamed", **origin))
        if not start["ok"]:                       # where a dreamed call failed: a start for its schema's exploration
            out["fails"].append(start)
        if _at_rest(env):                         # where it ended: a new context for babble and exploration
            out["ends"].append({"state": env.get_state(), "ctrl": env.data.ctrl.copy()})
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
    """Sleep: replay remembered calls (counterfactuals, hindsight), recombine remembered scenes; the records
    join the fits of this sleep (it runs first: before the map's and the schemas' extensions)."""

    def __init__(self):
        self.scenes: list = []
        self.replayed: list = []               # the start states the dreams replayed (play's executed calls)
        self.ends: list = []                   # where dreamed calls ended (at rest)

    def pool(self) -> list:
        """The dream's states: its composed scenes and the starts it replayed (babble's and exploration's scene
        starts)."""
        return [{"state": sc["state"], "ctrl": sc["ctrl"]} for sc in self.scenes] + list(self.replayed) + list(self.ends)

    @staticmethod
    def _pick(loop, rng, n: int) -> list:
        """The executed calls to replay, from the whole history (not only this epoch's: an epoch without play
        still dreams), each at most once: drawn in proportion to recency (MIND['dream_half_life'] epochs) times
        how much its outcome surprised the current success model (-log p of what happened), failures and
        successes in MIND['dream_fail_share'] (a dream of failures only would teach a world of failure contexts)."""
        from ..world.relations import RelationSet
        done = {tuple(r["dream_of"]) for r in loop.player.mind if r.get("dream_of")}
        cands = [r for r in loop.player.history if "state0" in r and r.get("source", "executed") == "executed"
                 and (r.get("epoch"), r.get("episode"), r.get("step")) not in done]
        if not cands:
            return []
        R = RelationSet.load(loop.out / "relations")
        models = loop.player.models(R, [p["target"] for p in loop.prims])
        w = np.empty(len(cands))
        for i, r in enumerate(cands):
            m = models.get(r["primitive"])
            p = 0.5 if m is None else float(np.clip(m.success.predict(m.phi(r)[:m.nrel])[0], 1e-3, 1 - 1e-3))
            age = max(0, loop.epoch - int(r.get("epoch") or 0))
            w[i] = 0.5 ** (age / MIND["dream_half_life"]) * -np.log(p if r["success"] else 1.0 - p)
        fails = [i for i, r in enumerate(cands) if not r["success"]]
        oks = [i for i, r in enumerate(cands) if r["success"]]

        def draw(idx, k):
            if not idx or k <= 0:
                return []
            pw = w[idx] / w[idx].sum()
            return [idx[j] for j in rng.choice(len(idx), size=min(k, len(idx)), replace=False, p=pw)]
        got = draw(fails, int(round(MIND["dream_fail_share"] * n)))
        got += draw(oks, n - len(got))
        got += draw([i for i in fails if i not in got], n - len(got))      # too few successes: more failures
        return [cands[i] for i in got]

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
        rng = np.random.default_rng(task_seed(loop.seed + 13, epoch))
        pick = self._pick(loop, rng, MIND["dream_states"] * loop.pool.n)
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
        fails = [s for o in outs for s in o["fails"]]
        loop.add_failures(fails)                  # dreamed failures: exploration starts, as play's are
        self.ends = (self.ends + [e for o in outs for e in o["ends"]])[-MIND["scenes_cap"]:]
        # recombination: scenes from the remembered relative poses (babble's and exploration's starts)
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
        # the dream's states (its composed scenes and the starts it replayed): exploration's scene starts
        self.replayed = (self.replayed + [{"state": np.asarray(r["state0"], float), "ctrl": np.asarray(r["ctrl0"], float)}
                                          for r in pick])[-MIND["scenes_cap"]:]
        with open(loop.out / "dream_states.pkl", "wb") as f:
            pickle.dump(self.pool(), f)
        with open(loop.out / "dream_replays.pkl", "wb") as f:       # the two lists apart, for a resume
            pickle.dump({"replayed": self.replayed, "ends": self.ends}, f)
        by = {}
        for r in recs:
            c = by.setdefault(r["source"], [0, 0])
            c[0] += bool(r["success"])
            c[1] += 1
        return {"dream": {"replayed": len(pick), "failed_replayed": sum(not r["success"] for r in pick),
                          "records": {k: f"{a}/{b}" for k, (a, b) in by.items()},
                          "failure_starts": len(fails), "ends_kept": len(self.ends),
                          "scenes": len(scenes), "scenes_kept": len(self.scenes)}}

    def activities(self, loop) -> list:
        return []

    def load(self, loop) -> None:
        import pickle
        p = loop.out / "mind_scenes.pkl"
        if p.exists():
            with open(p, "rb") as f:
                self.scenes = pickle.load(f)
        p = loop.out / "dream_replays.pkl"
        if p.exists():
            with open(p, "rb") as f:
                d = pickle.load(f)
            self.replayed, self.ends = list(d["replayed"]), list(d["ends"])

