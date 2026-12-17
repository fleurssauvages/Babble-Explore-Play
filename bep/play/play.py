"""Play: chained executed calls of the schemas, in blocks the arbiter schedules, to learn what each one does.

Each episode starts from a random layout of the scene, or (PLAY['scene_p'] of them) from one of the dream's
states (its composed scenes, the starts it replayed, where its calls ended: bep.brain.mind); calls then follow each other, each from where the previous one ended
(so stacks, held bodies, ... arise by themselves).  A candidate call must lie where its schema has validated
experience (bep.explore.field.covered) and must not try to make a relation that already holds.  Calls in a
relational context tried fewer than ``min_per_context`` times come first; otherwise calls are chosen where the
success model knows least (its posterior variance, bep.play.effect.EffectModel.p_var: it grows in contexts it
never met); a share is chosen at random.  Calls run with the learning's executor on the floating hand
(bep.motor.execute.execute_call).  The effect models are fitted once per block in the main process
(``write_models``) and read by the workers.

Each call is recorded (schema, roles, relation graph and poses before and after, outcome, time, labelled with
bep.play.effect.call_succeeded) together with the contact flags of its roles at the start (``flags0``,
bep.babble.events.flags: the schemas' split indicators, bep.play.schemas).  A failed call's starting pair view
is handed back to its schema's exploration as a start state (bep.explore.explore.Explorer).

A block's competence is 1 - the log-loss of its calls under the success models the block was played with, over
log 2 (a call whose schema has no model yet: log 2): how well play already predicts what its calls do.
"""
from __future__ import annotations

import time
import json
from collections import Counter
from pathlib import Path

import numpy as np

from ..config import MIND, PLAY, REACH, task_seed
from ..babble.events import flags
from ..explore.field import covered
from ..explore.library import bindings, load_library, resolve_target
from ..motor.execute import execute_call
from ..world.geometry import Spot
from ..world.graph import as_tuples, object_poses, relation_graph
from ..world.objects import VIEW_S, apply_layout
from ..world.scenes import random_layout
from .effect import EffectModel, call_succeeded, displacement, effect_classes, load, made_instance


# ------------------------------------------------------------------ helpers
def _left_workspace(env, poses) -> bool:
    return any(poses[n][2] < 0 or np.hypot(poses[n][0], poses[n][1]) > REACH[1] for n in env.free)


def context(proto, rels, poses, call) -> tuple:
    """The relational context of a call: what the success model sees (relations around X and its target, the
    hand), e.g. "grasp X while a body rests on X" differs from "grasp a free X"."""
    t, x, y = call
    return (t, tuple(np.round(proto[t].phi_now(rels, poses, x, _tgt(y))[0], 3).tolist()))


def fit_models(R, targets, history) -> dict:
    """One effect model per primitive with at least min_fit calls (simulated ones counted by their weight), the
    relations read in the effect classes of the whole history (bep.play.effect.effect_classes)."""
    out = {}
    classes = effect_classes(history, R)
    for t in targets:
        recs = [h for h in history if h["primitive"] == t]
        if sum(float(h.get("weight", 1.0)) for h in recs) >= PLAY["min_fit"]:
            out[t] = EffectModel.for_relations(R, t, classes).fit(recs)
    return out


def write_models(run: Path, models: dict, history) -> dict:
    """Write the effect models (fitted once in the main process, Player.models) for the workers
    (``read_models``); returns the tasks' reference to them."""
    import pickle
    path = Path(run) / "effect_models.pkl"
    tmp = path.with_suffix(".tmp")
    with open(tmp, "wb") as f:
        pickle.dump(models, f)
    tmp.replace(path)
    count = Counter(h["primitive"] for h in history)
    ctx = Counter(tuple((h["context"][0], tuple(h["context"][1]))) for h in history if "context" in h)
    return {"path": str(path), "mtime": path.stat().st_mtime_ns, "count": count, "ctx_count": ctx}


def read_models(ref: dict, env) -> dict:
    """The models ``write_models`` wrote (cached per file version), with this world's shapes."""
    import copy
    import pickle
    from ..workers import CACHE
    key = (ref["path"], ref["mtime"])
    if CACHE.get("models_key") != key:
        with open(ref["path"], "rb") as f:
            CACHE["models"], CACHE["models_key"] = pickle.load(f), key
    return {t: copy.copy(m).set_shapes({n: env.shape(n) for n in env.cubes}, sorted(env.fixtures))
            for t, m in CACHE["models"].items()}


def keep_mind(recs: list) -> list:
    """The dream's records kept: those of the latest MIND['max_age'] epochs (older models' dreams go), at most
    MIND['cap'] of each primitive."""
    newest = max((r["epoch"] for r in recs), default=0)
    return cap_per_primitive([r for r in recs if newest - r["epoch"] <= MIND["max_age"]], MIND["cap"])


def cap_per_primitive(recs: list, cap: int) -> list:
    """At most ``cap`` records of each primitive, in their order (a rarely called schema is not forgotten because
    others are called often), kept by value rather than age: over the cap, a primitive's records are shared out
    among its call contexts (``context``) by water-filling, each context keeping its latest records, so a rare
    context keeps all of its few while a common one gives up its oldest (a reservoir per context)."""
    by: dict = {}
    for i, r in enumerate(recs):
        by.setdefault(r["primitive"], []).append(i)
    keep = set()
    for idx in by.values():
        if len(idx) <= cap:
            keep.update(idx)
            continue
        ctx: dict = {}
        for i in idx:
            ctx.setdefault(json.dumps(recs[i].get("context"), default=str), []).append(i)
        sizes = sorted(len(v) for v in ctx.values())
        level, left, n = 0, cap, len(sizes)
        for k, s in enumerate(sizes):                 # the largest per-context share that fits the cap
            if s * (n - k) >= left:
                level = left // (n - k)
                break
            left -= s
        else:
            level = sizes[-1]
        kept = [i for v in ctx.values() for i in v[-level:]] if level else []
        rest = sorted(set(idx) - set(kept), reverse=True)[:cap - len(kept)]   # what the floor left: the latest
        keep.update(kept, rest)
    return [recs[i] for i in sorted(keep)]


def _tgt(target):
    """A call's target as recorded: a body, None, or a table spot's [x, y]."""
    return [target.x, target.y] if isinstance(target, Spot) else target


def call_view(env, sens, prim, x: str, target):
    """The pair view of a call's roles at the start: X and its reference (the target, or the hand's spot)."""
    return env.pair_view(sens, x, prim.reference(env, x, target))


def covered_view(env, sens, lib, call):
    """A call's starting pair view if it can follow from here (the primitive's experience covers the current
    state, apart from what it is meant to change), else None."""
    t, x, target = call
    prim, field, _ = lib[t]
    view = call_view(env, sens, prim, x, target)
    rel = prim.rel(env, view, VIEW_S)
    return view if covered(prim, field, rel["z"], int(rel["mode"]), pair=prim.role_pair(env, x, target)) else None


def competence(models: dict, recs: list) -> float | None:
    """1 - the mean log-loss of the calls' outcomes under the success models (log 2 for a primitive without one)
    over log 2; None without calls."""
    if not recs:
        return None
    loss = []
    for r in recs:
        m = models.get(r["primitive"])
        if m is None:
            loss.append(np.log(2.0))
            continue
        p = float(np.clip(m.success.predict(m.phi(r)[:m.nrel])[0], 1e-4, 1 - 1e-4))
        loss.append(-np.log(p if r["success"] else 1.0 - p))
    return 1.0 - float(np.mean(loss)) / np.log(2.0)


# ------------------------------------------------------------------ episodes and blocks
def library_version(run) -> tuple:
    """What the workers' library is built from: every .json and .npz file of the learning directory and of its
    schemas' folders (time and size; the append-only play records are not among them).  Workers rebuild the
    library only when it changes."""
    run = Path(run)
    files = sorted(f for d in [run, *run.glob("prim_*")] for f in d.iterdir()
                   if f.suffix in (".json", ".npz") and f.is_file())
    out = []
    for f in files:
        try:
            st = f.stat()
        except FileNotFoundError:                 # replaced while listing
            continue
        out.append((str(f), st.st_mtime_ns, st.st_size))
    return tuple(out)


def _library(run: str, version, spec_name: str):
    from ..workers import CACHE
    key = ("lib", run, version)
    if CACHE.get("lib_key") != key:
        from ..world.scenes import SCENES, build_scene
        env = CACHE.get("play_env")
        if env is None:
            env = CACHE["play_env"] = build_scene(SCENES[spec_name], "loopplay")
        R, lib = load_library(run, CACHE.setdefault("lib_parts", {}))
        if (Path(run) / "qmap.npz").exists():                   # the schemas' Phi from the map
            from ..explore.qmap import QMap, wrap_library
            wrap_library(lib, QMap(Path(run) / "qmap.npz", inference=True))
        proto = {t: EffectModel.for_relations(R, t).set_shapes({n: env.shape(n) for n in env.cubes}, sorted(env.fixtures))
                 for t in lib}
        CACHE["lib"], CACHE["lib_key"] = (env, R, lib, proto), key
        import gc
        from ..workers import trim
        gc.collect()
        trim()                                                  # the previous library's fields are freed
    return CACHE["lib"]


def call_and_record(env, R, lib, call, g0, p0, view0) -> tuple:
    """Execute one call from the relation graph ``g0``, poses ``p0`` and pair view ``view0`` of the current state,
    with the learning's executor, and record it; returns (record, start: what it started from, for exploration
    and the schemas' variants, the relation graph and the poses after it)."""
    t, x, target = call
    prim, field, _ = lib[t]
    ctrl0, state0 = env.data.ctrl.copy(), env.get_state()
    out = execute_call(env, R, prim, field, None, x, target, timeout=PLAY["timeout_s"], learning=True)
    g1, p1 = relation_graph(env, R), object_poses(env)
    before, after = as_tuples(g0), as_tuples(g1)
    ok = call_succeeded(out["result"], made_instance(prim.kind, t, x, target), before, after,
                        moved=displacement(p0, p1, x, env.shape(x)))
    rec = {"objects": env.cubes, "parts": sorted(env.fixtures), "shapes": dict(env.kinds),
           "primitive": t, "x": x, "target": _tgt(target),
           "before": sorted(map(list, before)), "after": sorted(map(list, after)),
           "pose_before": {k: np.round(v, 4).tolist() for k, v in p0.items()},
           "pose_after": {k: np.round(v, 4).tolist() for k, v in p1.items()},
           "source": "executed", "success": bool(ok), "result": out["result"], "time": out["time"],
           "relations": sorted(r.name for r in R), "rel_keys": {r.name: r.key_hash() for r in R},
           "flags0": [int(v) for v in flags(view0)],
           "state0": np.round(state0, 6).tolist(), "ctrl0": np.round(ctrl0, 4).tolist()}   # (dreams replay from here)
    if ok and out.get("trace"):                     # the states before the goal held, with the time left (the map's)
        rec["trace"] = out["trace"]
    start = {"primitive": t, "ok": ok, "view": view0, "ctrl": ctrl0, "state": state0, "pair": prim.role_pair(env, x, target),
             "flags0": rec["flags0"], "before": rec["before"], "x": x, "target": rec["target"]}
    return rec, start, g1, p1


def episode(task: dict) -> dict:
    """One play episode: chained calls, each recorded with its start (``call_and_record``)."""
    env, R, lib, proto = _library(task["run"], task["version"], task["scene"])
    rng = np.random.default_rng(task["seed"])
    models = read_models(task["models"], env)
    count = Counter(task["models"]["count"])
    ctx_count = Counter(task["models"]["ctx_count"])
    scenes = task["scenes"]
    if scenes and rng.random() < PLAY["scene_p"]:          # one of the dream's states (composed scenes, ...)
        from ..brain.mind import _restore
        sc = scenes[int(rng.integers(len(scenes)))]
        _restore(env, sc["state"], sc["ctrl"])
    else:
        layout, joints = random_layout(env, rng)
        apply_layout(env, layout, joints=joints)
        env.turn_home_hand(rng)              # the hand at home, turned by a random yaw: grasps begin from any axis
    recs, starts = [], []
    deadline = task["deadline"]
    g0, p0 = relation_graph(env, R), object_poses(env)
    for k in range(PLAY["chain_max"]):
        if k and deadline is not None and time.time() >= deadline:     # the epoch's budget is spent
            break
        rels = as_tuples(g0)
        cands = [(t, x, resolve_target(env, y, x)) for t in lib for x, y in bindings(env, lib[t][0])]
        cands = [c for c in cands if made_instance(lib[c[0]][0].kind, *c) not in rels]
        sens = env.sensors()
        views = {id(c): covered_view(env, sens, lib, c) for c in cands}
        cands = [c for c in cands if views[id(c)] is not None]
        if not cands:
            break
        ctx = {id(c): context(proto, rels, p0, c) for c in cands}
        rare = [c for c in cands if c[0] not in models or ctx_count[ctx[id(c)]] < PLAY["min_per_context"]
                or count[c[0]] < PLAY["min_per_prim"]]
        if rare and rng.random() < PLAY["rare_p"]:
            cands = rare
        scored = [c for c in cands if c[0] in models]
        if scored and rng.random() >= PLAY["random_frac"]:
            var = np.array([models[t].p_var(models[t].phi_now(rels, p0, x, _tgt(y))) for t, x, y in scored])
            call = scored[int(np.argmax(var + 1e-9 * rng.random(len(var))))]
        else:
            call = cands[int(rng.integers(len(cands)))]
        cx = ctx[id(call)]
        rec, start, g0, p0 = call_and_record(env, R, lib, call, g0, p0, views[id(call)])
        rec.update(context=[cx[0], list(cx[1])], episode=task["seed"], step=len(recs))
        recs.append(rec)
        starts.append(start)
        count[call[0]] += 1
        ctx_count[cx] += 1
        if _left_workspace(env, p0):
            break
    return {"recs": recs, "starts": starts}


class Player:
    """Play blocks on the pool; the records accumulate in the run's play.jsonl."""

    def __init__(self, run: Path, scene: str, seed: int = 0):
        self.run, self.scene, self.seed = Path(run), scene, seed
        self.path = self.run / "play.jsonl"
        self.mind_path = self.run / "mind.jsonl"
        self.history: list = []                  # the most recent PLAY['history_cap'] calls (what models are fit on)
        self.mind: list = []                     # the most recent MIND['cap'] simulated calls (dreamed)
        self.rev = 0                             # changes of the records (the fitted models' cache key)
        self._models: tuple = (None, {})
        self.scenes: list = []                   # the dream's states (episode starts; bep.learn sets them)
        self.epoch = 0                           # the learning's epoch (bep.learn sets it), recorded with each call
        if self.path.exists():
            self.add(load(self.path))
        if self.mind_path.exists():
            self.add_mind(load(self.mind_path), write=False)
        self.n = 0

    def add_mind(self, recs: list, write: bool = True) -> None:
        """Simulated calls (the dream's): appended to mind.jsonl and kept while among the latest MIND['cap']."""
        if write and recs:
            with open(self.mind_path, "a") as f:
                for r in recs:
                    f.write(json.dumps(r) + "\n")
        self.mind = keep_mind(self.mind + recs)
        self.rev += 1

    def compact(self) -> None:
        """Rewrite play.jsonl and mind.jsonl with the records kept (the files stay bounded, and a resume reads
        what the models are fitted on)."""
        for path, recs in ((self.path, self.history), (self.mind_path, self.mind)):
            tmp = path.with_suffix(".tmp")
            with open(tmp, "w") as f:
                for r in recs:
                    f.write(json.dumps(r) + "\n")
            tmp.replace(path)

    def models(self, R, targets) -> dict:
        """The effect models fitted on fit_records: once per change of the records, the relations or the schemas
        (play, the dream and the heuristic share one fit)."""
        key = (self.rev, tuple(sorted(targets)), tuple(sorted(r.key_hash() for r in R)))
        if self._models[0] != key:
            self._models = (key, fit_models(R, targets, self.fit_records()))
        return self._models[1]

    def fit_records(self) -> list:
        """What the models are fitted on: the executed calls, and the simulated ones (weighted, MIND)."""
        return self.history + self.mind

    def add(self, recs: list) -> None:
        """New calls (already written to play.jsonl): kept while among the latest history_cap."""
        self.history = cap_per_primitive(self.history + recs, PLAY["history_cap"])
        self.rev += 1

    def run_block(self, pool, deadline: float | None = None) -> tuple[dict, list]:
        """One block of episodes (each stops starting calls at ``deadline``, after its first); returns (statistics,
        the failed calls' starts)."""
        # the main process needs only the relations and which schemas are loaded (the workers build the library)
        from ..world.relations import RelationSet
        R = RelationSet.load(self.run / "relations")
        lib = [p["target"] for p in json.loads((self.run / "primitives.json").read_text())]
        version = library_version(self.run)
        models = self.models(R, lib)
        ref = write_models(self.run, models, self.fit_records())
        tasks = [{"run": str(self.run), "version": version, "scene": self.scene, "models": ref,
                  "scenes": self.scenes, "deadline": deadline, "seed": task_seed(self.seed + 7, self.n * 1000 + k)}
                 for k in range(pool.n)]
        self.n += 1
        outs = pool.map("bep.play.play:episode", tasks)
        recs = [r for o in outs for r in o["recs"]]
        for r in recs:
            r["epoch"] = self.epoch
        with open(self.path, "a") as f:
            for r in recs:
                f.write(json.dumps(r) + "\n")
        c = competence(models, recs)
        self.add(recs)
        by = Counter((r["primitive"], r["success"]) for r in recs)
        stats = {"calls": len(recs), "success": {t: f"{by[(t, True)]}/{by[(t, True)] + by[(t, False)]}" for t in lib},
                 "competence": None if c is None else round(c, 4)}
        return stats, [s for o in outs for s in o["starts"] if not s["ok"]]
