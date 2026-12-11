"""Learn n seeds, then solve k towers and k de-stacks with each, and summarise.

    python test_scripts/learn_eval.py                          # 5 seeds, 10 towers and 10 de-stacks each
    python test_scripts/learn_eval.py --seeds 3 --episodes 5 --epochs 5 --root runs/test
    python test_scripts/learn_eval.py --stage summary          # only the summary of what is already there

Learning: ``bep.learn`` on cubes4, one seed after the other (each uses every core) -> <root>/s<seed>/.
Evaluation: ``bep.brain.solve`` (Hand-of-God motor) on the last epoch's snapshot of every seed, the tower DCBA and
the de-stack DCBA>D/C/B/A (the tower taken apart onto the table), all seeds in parallel ->
<root>/<task>_s<seed>.json.
Summary: per seed, the solved episodes; the calls onto the table (r0(X, table)) made without a grasp of X just
before (pushes) or after one; the solved episodes in which a call broke the stack (a topple by accident, not a
skill), and the solved ones without; from learning, the forward and backward hit rates of r0's exploration toward the table and the play and
mind calls onto the table from a stack -> <root>/summary.json.

Every stage skips what is already done: a stopped script is relaunched with the same command.  Long: launch it
outside VS Code, e.g.
    systemd-run --user --unit=learn-eval --working-directory=$PWD .venv/bin/python test_scripts/learn_eval.py
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

TASKS = {"tower": ("tower", "DCBA"), "destack": ("restack", "DCBA>D/C/B/A")}
TABLE = ("table", "spot")


def log(msg: str) -> None:
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def epochs_done(d: Path) -> int:
    p = d / "epochs.jsonl"
    return sum(1 for ln in p.read_text().splitlines() if ln.strip()) if p.exists() else 0


# ------------------------------------------------------------------ stages
def learn(args) -> None:
    for s in (args.only or range(args.seeds)):
        d = args.root / f"s{s}"
        if epochs_done(d) >= args.epochs:
            continue
        log(f"learning seed {s} ({args.epochs} epochs) -> {d}")
        cmd = [sys.executable, "-m", "bep.learn", "--epochs", args.epochs, "--seed", s, "--out", d]
        if args.workers:
            cmd += ["--workers", args.workers]
        with open(args.root / f"s{s}.log", "a") as f:
            code = subprocess.run(list(map(str, cmd)), stdout=f, stderr=subprocess.STDOUT).returncode
        if code != 0 and epochs_done(d) < args.epochs:
            log(f"seed {s} stopped (exit code {code}): see {args.root}/s{s}.log")


def evaluate(args) -> None:
    jobs = []
    for s in (args.only or range(args.seeds)):
        snap = (args.learned or args.root) / f"s{s}" / f"epoch_{args.epochs - 1}"
        if not snap.exists():
            log(f"seed {s}: no snapshot {snap}, not evaluated")
            continue
        for name, (task, param) in TASKS.items():
            if name not in args.tasks:
                continue
            out = args.root / f"{name}_s{s}.json"
            if out.exists():
                continue
            cmd = [sys.executable, "-m", "bep.brain.solve", "--scene", "cubes4", "--task", task, "--param", param,
                   "--motor", "hog", "--episodes", args.episodes, "--threads", args.threads, "--learning", snap,
                   "--out", out, "--save", ""]
            f = open(args.root / f"{name}_s{s}.log", "a")
            jobs.append((subprocess.Popen(list(map(str, cmd)), stdout=f, stderr=subprocess.STDOUT), f, out))
    log(f"{len(jobs)} evaluations running")
    for p, f, out in jobs:
        p.wait()
        f.close()
        if not out.exists():
            log(f"no result {out} (exit code {p.returncode})")


# ------------------------------------------------------------------ summary
def _call(text: str):
    name, args = text.split("(", 1)
    return name, [a.strip() for a in args.rstrip(")").split(",")]


def solve_stats(path: Path) -> dict:
    eps = json.loads(path.read_text())["episodes"]
    push = grasp = broken = 0
    for e in eps:
        held = None                                   # the body a grasp just took
        for a in e["actions"]:
            name, args = _call(a["action"])
            done = a["result"] == "done"
            if name.startswith("g"):
                held = args[0] if done else None
                continue
            if name == "r0" and args[1] in TABLE and done:
                if args[0] == held:
                    grasp += 1
                else:
                    push += 1
            held = None
        broken += bool(e["success"]) and any(a["result"] == "broken" for a in e["actions"])
    solved = sum(bool(e["success"]) for e in eps)
    return {"solved": solved, "episodes": len(eps), "table_calls_push": push,
            "table_calls_after_grasp": grasp, "solved_with_broken_call": broken,
            "solved_without_broken_call": solved - broken}


def onto_table(path: Path) -> dict:
    """Play or mind records: r0 calls onto the table with X resting on another body, with or without a grasp of X."""
    out = defaultdict(Counter)
    if not path.exists():
        return {}
    for ln in path.read_text().splitlines():
        r = json.loads(ln)
        if r.get("primitive") != "r0" or isinstance(r.get("target"), str):
            continue
        before = [tuple(f) for f in r["before"]]
        x = r["x"]
        if not any(f[0] == "r0" and f[1] == x and f[2] != "table" for f in before):
            continue
        kind = "grasp" if any(f[0].startswith("g") and f[1] == "hand" and f[2] == x for f in before) else "push"
        out[kind]["calls"] += 1
        out[kind]["success"] += bool(r.get("success"))
    return {k: dict(v) for k, v in out.items()}


def explore_hits(d: Path) -> dict:
    hits = defaultdict(lambda: [0, 0])
    p = d / "epochs.jsonl"
    if not p.exists():
        return {}
    for ln in p.read_text().splitlines():
        for b in json.loads(ln)["blocks"]:
            if b["activity"] != "explore:r0":
                continue
            for pair, v in b.get("pairs", {}).items():
                for side in ("bwd", "fwd"):
                    h, n = map(int, v[side].split("/"))
                    hits[f"{pair} {side}"][0] += h
                    hits[f"{pair} {side}"][1] += n
    return {k: f"{h}/{n}" for k, (h, n) in sorted(hits.items())}


def summary(args) -> None:
    out = {}
    for s in (args.only or range(args.seeds)):
        d = (args.learned or args.root) / f"s{s}"
        row = {"epochs": epochs_done(d), "explore_r0": explore_hits(d),
               "play_onto_table": onto_table(d / "play.jsonl"), "mind_onto_table": onto_table(d / "mind.jsonl")}
        for name in TASKS:
            p = args.root / f"{name}_s{s}.json"
            if p.exists():
                row[name] = solve_stats(p)
        out[f"s{s}"] = row
        print(f"== seed {s}: {row['epochs']} epochs")
        print(f"   explore r0 hits: {row['explore_r0']}")
        print(f"   onto the table from a stack: play {row['play_onto_table']}, mind {row['mind_onto_table']}")
        for name in TASKS:
            if name in row:
                r = row[name]
                print(f"   {name}: {r['solved']}/{r['episodes']} solved; r0(X, table) done: {r['table_calls_push']} "
                      f"without a grasp, {r['table_calls_after_grasp']} after one; solved with a broken call: "
                      f"{r['solved_with_broken_call']}")
    for name in TASKS:
        rows = [r[name] for r in out.values() if name in r]
        if rows:
            print(f"{name}: {sum(r['solved'] for r in rows)}/{sum(r['episodes'] for r in rows)} solved over "
                  f"{len(rows)} seeds ({sum(r['solved_without_broken_call'] for r in rows)} without a broken call)")
    (args.root / "summary.json").write_text(json.dumps(out, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", type=int, default=5, help="learning seeds 0 .. n-1")
    ap.add_argument("--episodes", type=int, default=10, help="towers and de-stacks per seed")
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--root", type=Path, default=Path("runs/test"))
    ap.add_argument("--workers", type=int, default=None, help="learning worker processes (default: every core)")
    ap.add_argument("--threads", type=int, default=3, help="threads per evaluation (every seed and task in parallel)")
    ap.add_argument("--stage", choices=("all", "learn", "eval", "summary"), default="all")
    ap.add_argument("--learned", type=Path, default=None,
                    help="evaluate the seeds learned under this root (default: --root); results go to --root")
    ap.add_argument("--tasks", nargs="+", choices=tuple(TASKS), default=list(TASKS))
    ap.add_argument("--only", type=int, nargs="+", default=None, help="these seeds only (default: 0 .. --seeds - 1)")
    args = ap.parse_args()
    args.root.mkdir(parents=True, exist_ok=True)
    if args.stage in ("all", "learn"):
        learn(args)
    if args.stage in ("all", "eval"):
        evaluate(args)
    if args.stage in ("all", "summary"):
        summary(args)


if __name__ == "__main__":
    main()
