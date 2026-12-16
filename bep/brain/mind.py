"""Dream: at sleep, calls run in a simulated copy of the scene, apart from play's executed calls.

The dream restores play's recorded start states and runs the schemas' calls from them with the learning's
executor; its records (mind.jsonl) are tagged by source ("dreamed", "relabeled") and weighted below executed
calls (MIND['weight']) in every model fit: the effect models and the schemas' splits.  Competences use executed
calls only.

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
* The dream's states, its composed scenes, the starts it replayed and where its calls ended at rest (the latest
  MIND['scenes_cap'] of each kind, dream_states.pkl), are scene starts of babble (bep.learn.Loop.schema_bases), of exploration
  (its start states, bep.explore) and of play; a dreamed call that failed hands its start to its schema's
  exploration, as a failed play call does (bep.learn.Loop.add_failures).
"""
from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np

from ..config import MIND, PLAY, PROBE, TABLE
from ..world.geometry import Spot, characteristic_length, quat_to_mat, yaw_q
from ..world.graph import as_tuples, object_poses, relation_graph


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
            env.place(u, float(pu[0]), float(pu[1]), yv + yawXY, z=float(pu[2]), quat=yaw_q(yv + yawXY))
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


def _relabeled(env, lib, rec: dict, t: str, x: str, target) -> dict:
    """A relabelled call's record: the original call's facts, its contact flags at the start read for primitive t.
    It finished as far as t goes (result "done"); its duration is the original call's, not the time t's relation
    took, so it is marked unknown (``time_known``: the duration models leave it out)."""
    from ..babble.events import flags
    from ..play.play import _tgt, call_view
    out = {k: rec[k] for k in ("objects", "parts", "shapes", "before", "after", "pose_before", "pose_after",
                               "relations", "rel_keys", "time", "state0", "ctrl0")}
    out.update(primitive=t, x=x, target=_tgt(target), success=True, result="done", time_known=False,
               flags0=[int(v) for v in flags(call_view(env, env.sensors(), lib[t][0], x, target))])
    return out


def dream_state(task: dict) -> dict:
    """Replay one remembered call's start: hindsight relabels, counterfactual calls, and the relative poses of
    the relation instances met (for recombination)."""
    from ..explore.library import bindings, resolve_target
    from ..play.effect import displacement, made_instance
    from ..play.play import _library, _tgt, call_and_record, covered_view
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
    origin = {"dream_of": [rec["epoch"], rec["episode"], rec["step"]]}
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
            out["recs"].append(_tag(_relabeled(env, lib, rec, *call), "relabeled", **origin))
    # counterfactuals: other calls from the same start (nothing above moved the scene)
    g0, p0 = relation_graph(env, R), object_poses(env)
    rels, sens = as_tuples(g0), env.sensors()
    cands = []
    for t in lib:
        prim = lib[t][0]
        for x, y in bindings(env, prim):
            target = resolve_target(env, y, x)
            if made_instance(prim.kind, t, x, target) in rels:
                continue
            if t == rec["primitive"] and x == rec["x"] and (_tgt(target) == rec["target"] or y == "spot"):
                continue
            view = covered_view(env, sens, lib, (t, x, target))
            if view is not None:
                cands.append(((t, x, target), view))
    for k, i in enumerate(rng.permutation(len(cands))[:MIND["dream_alternatives"]]):
        call, view = cands[int(i)]
        if k:
            _restore(env, rec["state0"], rec["ctrl0"])
        r, start, *_ = call_and_record(env, R, lib, call, g0, p0, view)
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


def load_dream_states(path: Path) -> dict[str, list]:
    """Load states by kind, retaining older flat checkpoints as a single pool."""
    kinds = {"replayed": [], "ends": [], "scenes": []}
    if path.exists():
        with path.open("rb") as f:
            saved = pickle.load(f)
        if isinstance(saved, list):
            kinds["legacy"] = saved
        else:
            kinds.update(saved)
    return kinds


# ------------------------------------------------------------------ the loop extension
class DreamExtension:
    """Sleep: replay remembered calls (counterfactuals, hindsight), recombine remembered scenes; the records
    join the fits of this sleep (it runs first: before the map's and the schemas' extensions)."""

    def __init__(self, out):
        self.path = out / "dream_states.pkl"
        # the dream's states ({"state", "ctrl"}) by kind, the latest scenes_cap of each: one kind cannot crowd out
        # the others (a sleep ends many more calls than it composes scenes)
        self.kinds = load_dream_states(self.path)

    @property
    def states(self) -> list:
        return [s for v in self.kinds.values() for s in v]

    @staticmethod
    def _pick(loop, rng, n: int) -> list:
        """The executed calls to replay, from the whole history (not only this epoch's: an epoch without play
        still dreams), each at most once: drawn in proportion to recency (MIND['dream_half_life'] epochs) times
        how much its outcome surprised the current success model (-log p of what happened), failures and
        successes in MIND['dream_fail_share'] (a dream of failures only would teach a world of failure contexts)."""
        from ..world.relations import RelationSet
        done = {tuple(r["dream_of"]) for r in loop.player.mind}
        cands = [r for r in loop.player.history if (r["epoch"], r["episode"], r["step"]) not in done]
        if not cands:
            return []
        models = loop.player.models(RelationSet.load(loop.out / "relations"), [p["target"] for p in loop.prims])
        p = np.full(len(cands), 0.5)
        by: dict = {}
        for i, r in enumerate(cands):
            by.setdefault(r["primitive"], []).append(i)
        for t, idx in by.items():
            m = models.get(t)
            if m is not None:
                p[idx] = m.success.predict(np.array([m.phi(cands[i])[:m.nrel] for i in idx]))
        p = np.clip(p, 1e-3, 1 - 1e-3)
        ok = np.array([r["success"] for r in cands])
        age = np.maximum(0, loop.epoch - np.array([r["epoch"] for r in cands]))
        w = 0.5 ** (age / MIND["dream_half_life"]) * -np.log(np.where(ok, p, 1.0 - p))
        fails, oks = list(np.flatnonzero(~ok)), list(np.flatnonzero(ok))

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
        from ..config import task_seed
        from ..play.play import library_version
        if not loop.library():
            return {}
        epoch = loop.epoch
        rng = np.random.default_rng(task_seed(loop.seed + 13, epoch))
        pick = self._pick(loop, rng, MIND["dream_states"] * loop.pool.n)
        if not pick:
            return {"dream": {"replayed": 0}}
        base = {"run": str(loop.out), "version": library_version(loop.out), "scene": loop.scene_name}
        outs = loop.pool.map("bep.brain.mind:dream_state",
                             [dict(base, rec=r, seed=task_seed(loop.seed + 17, epoch * 1000 + k))
                              for k, r in enumerate(pick)])
        recs = [r for o in outs for r in o["recs"]]
        for r in recs:
            r["epoch"] = epoch
        loop.player.add_mind(recs)
        fails = [s for o in outs for s in o["fails"]]
        loop.add_failures(fails)                  # dreamed failures: exploration starts, as play's are
        # recombination: scenes from the remembered relative poses
        poses: dict = {}
        for o in outs:
            for q, lst in o["poses"].items():
                poses.setdefault(q, []).extend([list(k), np.asarray(p).tolist(), float(y)] for k, p, y in lst)
        scenes = []
        if poses:
            got = loop.pool.map("bep.brain.mind:compose_task",
                                [dict(base, poses=poses, n=2, seed=task_seed(loop.seed + 19, epoch * 1000 + k))
                                 for k in range(loop.pool.n)])
            scenes = [{"state": s["state"], "ctrl": s["ctrl"]} for g in got for s in g["scenes"]]
        # the dream's states: the starts it replayed, where its calls ended, its composed scenes
        ends = [e for o in outs for e in o["ends"]]
        replayed = [{"state": np.asarray(r["state0"], float), "ctrl": np.asarray(r["ctrl0"], float)} for r in pick]
        for k, new in (("replayed", replayed), ("ends", ends), ("scenes", scenes)):
            self.kinds[k] = (self.kinds[k] + new)[-MIND["scenes_cap"]:]
        with open(self.path, "wb") as f:
            pickle.dump(self.kinds, f)
        by = {}
        for r in recs:
            c = by.setdefault(r["source"], [0, 0])
            c[0] += bool(r["success"])
            c[1] += 1
        return {"dream": {"replayed": len(pick), "failed_replayed": sum(not r["success"] for r in pick),
                          "records": {k: f"{a}/{b}" for k, (a, b) in by.items()},
                          "failure_starts": len(fails), "ends": len(ends), "scenes": len(scenes),
                          "states_kept": len(self.states)}}
