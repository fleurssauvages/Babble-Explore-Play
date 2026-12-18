"""Zero-shot tasks in a scene: a brain chooses primitive calls, Spike-MPPI executes them.

    python -m bep.brain.solve --scene cubes4 --task tower --episodes 5
    python -m bep.brain.solve --scene cubes6 --task tower --param FEDCBA --episodes 5

A task is a physical initial state and a goal *example* (the bodies arranged as they should end up,
bep.brain.tasks).  The discovered relations that hold among the task's bodies in the example are the
goal literals.  The tasks never occur during learning, so they are solved zero-shot from what babble,
explore and play learned (in the minimal scene the task's scene is learned from).

Motors (--motor): the robot (Franka arm + Spike-MPPI, the default) or the Hand of God (the floating hand
and its motor, as in learning: the brain's plans without the robot's execution gap).

Loop: read the relation graph -> the brain picks (primitive, X, target) -> Spike-MPPI runs the primitive
until done, stalled, timed out, or a relation it should keep breaks -> the brain learns from the real
outcome -> repeat until the goal holds.  Success is scored with the shape-aware support facts of the
example (ObjWorld.facts).

The brain (bep.brain.brain) searches the relation graphs the effect models predict toward the goal's
literals (a placement on the table aims at the body's own spot); planning is symbolic (nothing is simulated
before acting), and a failed call is learned from before planning again.  The schemas' fields use the cost-to-go
map (bep.explore.qmap, qmap.npz of the learning directory), in Python and in the native rollouts.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np

from ..config import CONTROL_DT, EXEC
from ..explore.library import bindings, learning_dirs, load_library, load_play
from ..motor.execute import execute_call
from ..play.effect import EffectModel, effect_classes, exclusive_pairs
from ..terminal import ProgressBar
from ..world.geometry import Spot
from ..world.graph import as_tuples, object_poses, relation_graph
from ..world.scenes import home_spots
from .brain import Brain
from .goal import success_test
from .model import name


def models_for(R, lib, play, env) -> dict:
    """One effect model per primitive, fitted on the play records, with the task world's shapes."""
    out = {}
    classes = effect_classes(play, R)
    # which instances never hold together: learned from every record's graphs (a fact of the world, not of a call)
    exclusive = exclusive_pairs([{tuple(i) for i in r[k]} for r in play for k in ("before", "after")], classes)
    for t in lib:
        recs = [r for r in play if r.get("primitive") == t]
        if recs:
            out[t] = EffectModel.for_relations(R, t, classes).fit(recs).set_shapes({n: env.shape(n) for n in env.cubes},
                                                                          sorted(env.fixtures))
            out[t].exclusive = exclusive
    return out


def load_learning(d: Path):
    """(relations, library) of a learning directory, the schemas' fields on the cost-to-go map when it has one."""
    R, lib = load_library(d)
    if (d / "qmap.npz").exists():
        from ..explore.qmap import QMap, wrap_library
        wrap_library(lib, QMap(d / "qmap.npz", inference=True))
    return R, lib


def make_brain(env, lib, models, goal, saved: dict) -> Brain:
    """The brain over every binding of the library's primitives, with the learning's heuristic.pkl (``saved``)."""
    actions = [(t, x, y) for t in lib for x, y in bindings(env, lib[t][0])]
    return Brain(models, actions, goal, home_spots(env), saved["literal"], saved["regression"])


def call_target(env, key):
    """The call's target: a body, None, or X's own table spot (bep.world.scenes.home_spots) for "spot"."""
    _, x, tt = key
    return Spot(*home_spots(env)[x], 0.0) if tt == "spot" else tt


def covered_calls(env, lib, model) -> set:
    """Indices (in model.keys) of the calls whose primitive has validated experience from the current state
    (bep.explore.field.covered), as play requires of its calls."""
    from ..explore.field import covered
    from ..world.objects import VIEW_S
    out = set()
    sens = env.sensors()
    for i, key in enumerate(model.keys):
        t, x, _ = key
        prim, field, _ = lib[t]
        target = call_target(env, key)
        rel = prim.rel(env, env.pair_view(sens, x, prim.reference(env, x, target)), VIEW_S)
        if covered(prim, field, rel["z"], int(rel["mode"]), pair=prim.role_pair(env, x, target)):
            out.add(i)
    return out


def execute_brain_call(env, R, lib, ctl, key, *, timeout, rec=None, bar=None, elapsed=0.0) -> dict:
    """Run the brain's call (primitive, X, target)."""
    prim_name, x, _ = key
    show = bar is not None and bar.enabled
    action, start = name(key), env.data.time

    def on_step(_):
        if rec:
            rec.frame()
        if show:
            bar.update(elapsed + (env.data.time - start), action)

    prim, field, _ = lib[prim_name]
    out = execute_call(env, R, prim, field, ctl, x, call_target(env, key), timeout=timeout,
                       on_step=on_step if rec or show else None)
    out.pop("trace", None)                     # (the states before the goal held: the learning's, not a task's)
    return out


def rest(env, ctl, seconds: float = 0.5) -> float:
    """Hold the hand still with the fingers open for a moment (the goal's relations already hold)."""
    import mujoco
    env.data.ctrl[env.gi] = 255.0
    mujoco.mj_step(env.model, env.data, nstep=int(round(seconds / env.model.opt.timestep)))
    if ctl is not None:
        ctl.reset(g_cmd=env.gripper_width())
    return seconds


def settled_graph(env, R, ctl, *, rec=None) -> tuple[frozenset, float]:
    """The relation graph once the world has settled after a call: the commands are held (the arm or hand stays
    where the call left it, the gripper as it was) and the graph is read every EXEC['watch_s'] until it has
    stayed the same for EXEC['hold_s'], or EXEC['settle_max_s'] at most (persistence: a body still landing or
    rocking is not the state the next decision starts from).  Returns (graph, seconds spent)."""
    import mujoco
    n_watch = max(1, int(round(EXEC["watch_s"] / CONTROL_DT)))
    nstep = max(1, int(round(CONTROL_DT / env.model.opt.timestep)))
    g = as_tuples(relation_graph(env, R))
    stable = t = 0.0
    k = 0
    while stable < EXEC["hold_s"] - 1e-9 and t < EXEC["settle_max_s"] - 1e-9:
        mujoco.mj_step(env.model, env.data, nstep=nstep)
        t += CONTROL_DT
        k += 1
        if rec:
            rec.frame()
        if k % n_watch == 0:
            g2 = as_tuples(relation_graph(env, R))
            stable = stable + n_watch * CONTROL_DT if g2 == g else 0.0
            g = g2
    if ctl is not None and t > 0:
        ctl.reset(g_cmd=env.gripper_width())
    return g, t


def refined_now(env, R, parents) -> set:
    """The relations among ``parents`` (absorbed now, RelationSet.absorb) a learned refinement of which holds in the
    current state, read on the learned patterns."""
    refs = {p: {r.name for r in R.refinements(p)} for p in parents}
    R.absorb(())
    try:
        held = {i.rel for i in relation_graph(env, R)}
    finally:
        R.absorb(parents)
    return {p for p, names in refs.items() if names & held}


def planning_progress(bar, elapsed):
    if bar is None or not bar.enabled:
        return None
    bar.update(elapsed, "planning")
    return lambda status, expanded, limit: bar.update_phase(expanded, limit, "states", status)


def run_task(env, R, lib, models, ctl, goal, support, saved, *, max_time, verbose=False, rec=None, bar=None):
    agent = make_brain(env, lib, models, goal, saved)
    if ctl is not None:
        ctl.reset(g_cmd=env.gripper_width())
    t, log, plan_wall, t_wall = 0.0, [], 0.0, time.time()

    def result(success, **kw):
        return dict(success=success, actions=log, decisions=len(log), plan_wall=round(plan_wall, 1),
                    wall=round(time.time() - t_wall, 1), **kw)

    absorbed: list = []                        # inclusion (EXEC['inclusion']): the relations read with their refinements
    try:
        while t < max_time - CONTROL_DT:
            rels = as_tuples(relation_graph(env, R))
            if goal.unmet(rels) == 0:
                if success_test(env, support):                                 # checked at once, no waiting
                    return result(True, time=round(t, 2))
                if bar:
                    bar.update(t, "settling")
                t += rest(env, ctl)                       # the relations are right: let go and let the scene settle
                if success_test(env, support):
                    return result(True, time=round(t, 2))
            tp = time.time()
            poses = object_poses(env)
            key, info = agent.decide(rels, poses, covered_calls(env, lib, agent.model),
                                     on_progress=planning_progress(bar, t))
            plan_wall += time.time() - tp
            if key is None:
                return result(False, time=None, reason="search limit" if info["state_limit_reached"] else "no plan",
                              info=info)
            call_absorbed = R.absorb(absorbed + [lib[key[0]][0].target]) if EXEC["inclusion"] else []
            out = execute_brain_call(env, R, lib, ctl, key, timeout=min(EXEC["timeout_s"], max_time - t),
                                     rec=rec, bar=bar, elapsed=t)
            t += out["time"]
            rels2, ts = settled_graph(env, R, ctl, rec=rec)
            t += ts
            entry = {"t0": round(t - out["time"] - ts, 2), "action": name(key), **out, "plan": info["plan"],
                     "plan_s": info["plan_s"], "p_planned": info["p_first"], "unmet_after": goal.unmet(rels2),
                     "ok": agent.observe(rels, key, out["time"], rels2, poses, out["result"], object_poses(env))}
            if call_absorbed:
                # kept: the relations a refinement of which holds now (made with an extra contact); all dropped when
                # the outcome is not what the brain expected (it plans again from the learned relations)
                absorbed = sorted(refined_now(env, R, call_absorbed)) if entry["ok"] else []
                entry["absorbed"] = absorbed
                R.absorb(absorbed)
            log.append(entry)
            if verbose:
                if bar:
                    bar.clear()
                print("   ", json.dumps(entry, default=str), flush=True)
    finally:
        R.absorb(())                              # the learned relations again (the library is shared by episodes)
    return result(False, time=None, reason="time")


def main() -> None:
    from ..motor.mppi import MPPIConfig, SpikeMPPI
    from ..replay import StateLog
    from ..world.objects import use_body
    from ..world.scenes import SCENES, build_scene, start_layout
    from .heuristic import load_heuristic
    from .tasks import BUILDERS

    tower_s_per_body = 10.0               # tower: 40 s for four bodies (cubes4), 60 s for six (cubes6)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scene", choices=list(SCENES), required=True)
    ap.add_argument("--task", choices=list(BUILDERS), required=True)
    ap.add_argument("--param", default=None, help="task parameter (default: the scene's default)")
    ap.add_argument("--learning", default=None,
                    help="learning directory (default: the latest saved learning under runs/ of the scene it learns "
                         "from: its own, cubes4 for cubes6)")
    ap.add_argument("--episodes", type=int, default=1)
    ap.add_argument("--max-time", type=float, default=None,
                    help=f"simulated seconds per episode (default {tower_s_per_body:g} s per body for tower, "
                         f"{EXEC['timeout_s']:g} s per body for other tasks)")
    ap.add_argument("--threads", type=int, default=os.cpu_count())
    ap.add_argument("--seed", type=int, default=100)
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--json", action="store_true", help="print machine-readable episode results and summary")
    ap.add_argument("--out", default=None, help="save detailed results to a JSON file")
    ap.add_argument("--save", default="runs/last_run.npz",
                    help="record each episode's simulation state for bep.replay ('' to skip; with several episodes and "
                         "no {ep} in the path, episode k is saved as <name>_ep<k>.npz)")
    ap.add_argument("--motor", choices=["robot", "hog"], default="robot",
                    help="robot: the Franka arm and Spike-MPPI; hog: the floating hand and the Hand-of-God motor")
    ap.add_argument("--vertical-hand", action="store_true",
                    help="keep the gripper pointing down (default: 6-DoF hand motions)")
    args = ap.parse_args()

    spec = SCENES[args.scene]
    param = args.param if args.param is not None else spec.tasks.get(args.task, (None, ""))[0]
    if param is None:
        ap.error(f"{args.task} requires --param for {args.scene}")
    try:
        learning = Path(learning_dirs(spec, args.learning)[0])
    except FileNotFoundError as exc:
        ap.error(str(exc))
    saved = load_heuristic(learning / "heuristic.pkl")
    if saved is None:
        ap.error(f"no heuristic.pkl in {learning} (written at every sleep of bep.learn)")
    use_body("float" if args.motor == "hog" else "robot")
    env = build_scene(spec, f"solve{os.getpid()}")
    R, lib = load_learning(learning)
    play = load_play(learning, R)
    ctl = None if args.motor == "hog" else \
        SpikeMPPI(env, MPPIConfig(threads=args.threads, seed=args.seed, free_tilt=not args.vertical_hand,
                                  horizon=EXEC["arm_horizon"], num_rollouts=EXEC["arm_rollouts"],
                                  replan_max=EXEC["arm_replan"], replan_drift=EXEC["arm_drift"],
                                  rollout_substeps=EXEC["arm_substeps"]))
    rng = np.random.default_rng(args.seed)
    results = []
    for ep in range(args.episodes):
        models = models_for(R, lib, play, env)           # fresh per episode: no learning carried across episodes
        start_layout(env, spec, rng)
        goal, support = BUILDERS[args.task](env, R, param)
        per_body = tower_s_per_body if args.task == "tower" else EXEC["timeout_s"]
        max_time = args.max_time or per_body * max(1, len(goal.bodies))
        init = env.facts()
        start_time = env.data.time
        with ProgressBar(f"{args.task} ep {ep}", max_time, "sim s") as bar:
            bar.update(0.0, "preparing")
            log = None
            if args.save:
                save_path = Path(args.save.format(ep=ep)) if "{ep}" in args.save else Path(args.save)
                if "{ep}" not in args.save and args.episodes > 1:
                    save_path = save_path.with_name(f"{save_path.stem}_ep{ep}{save_path.suffix}")
                log = StateLog(env, save_path, {"scene": args.scene, "body": "float" if args.motor == "hog" else "robot",
                                                "task": args.task, "param": param, "motor": args.motor,
                                                "seed": args.seed, "episode": ep, "learning": str(learning)})
                log.frame(force=True)
            r = run_task(env, R, lib, models, ctl, goal, support, saved, max_time=max_time, verbose=args.verbose,
                         rec=log, bar=bar)
            elapsed = r["time"] if r["time"] is not None else env.data.time - start_time
            if log:
                log.meta.update(success=bool(r["success"]), time=elapsed, actions=list(r["actions"]))
                bar.update(elapsed, "saving recording")
                log.hold(1.0)
                log.save()
            status = "solved" if r["success"] else r.get("reason", "unsolved")
            if status == "time":
                status = "time limit"
            if args.json:
                bar.update(elapsed, status)
            else:
                bar.clear()
        r.update(episode=ep, goal=sorted(map(list, goal.require)), goal_forbid=sorted(map(list, goal.forbid)),
                 initial=init["support"])
        results.append(r)
        if args.json:
            print(json.dumps({k: v for k, v in r.items() if k not in ("actions", "goal", "goal_forbid", "initial")}),
                  flush=True)
        else:
            outcome = "Solved" if r["success"] else "Unsolved"
            if status not in ("solved", "unsolved"):
                outcome += f" ({status})"
            actions = f"{r['decisions']} {'action' if r['decisions'] == 1 else 'actions'}"
            print(f"Episode {ep}  {outcome}  ·  {actions}  ·  {elapsed:.1f} s sim  ·  {r['wall']:.1f} s wall",
                  flush=True)
            if log is not None:
                print(f"  Recording  {log.path}  (python -m bep.replay --file {log.path})", flush=True)
    succ = [r["success"] for r in results]
    summary = {"scene": args.scene, "task": args.task, "param": param, "motor": args.motor,
               "heuristic": saved["literal"].report(), "free_tilt": not args.vertical_hand,
               "episodes": len(results),
               "success_rate": float(np.mean(succ)) if results else None,
               "median_time_s": float(np.median([r["time"] for r in results if r["success"]])) if any(succ) else None,
               "mean_decisions": float(np.mean([r["decisions"] for r in results])) if results else None,
               "mean_plan_wall_s": float(np.mean([r["plan_wall"] for r in results])) if results else None}
    if args.json:
        print("SUMMARY", json.dumps(summary))
    elif len(results) > 1:
        totals = f"Solved {sum(succ)}/{len(results)} episodes ({summary['success_rate']:.0%})"
        if summary["median_time_s"] is not None:
            totals += f"  ·  {summary['median_time_s']:.1f} s median sim time"
        print(f"\n{totals}")
    elif not results:
        print("No episodes ran.")
    if args.out:
        Path(args.out).write_text(json.dumps({"summary": summary, "episodes": results}, indent=1, default=str))


if __name__ == "__main__":
    from ..terminal import run_main
    run_main(main)
