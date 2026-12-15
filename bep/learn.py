"""Learning: epochs of curiosity-driven activities (babble, explore, play), with sleep between them.

    python -m bep.learn --epochs 4                             # the learning scene cubes4, seed 0 -> runs/seed0/
    python -m bep.learn --epochs 4 --seed 3                    # -> runs/seed3/

Epoch k:
  * activities, until LOOP['epoch_s'] of wall time: the arbiter (bep.arbiter) picks babble, explore of a
    schema or play by learning progress; the first epoch babbles until the event store
    yields schemas;
  * sleep (between epochs only): the relations are re-read from every stored event (bep.babble.events) and the
    archives remapped to the new vocabulary; then the dream (bep.brain.mind), the cost-to-go map's refit
    (bep.explore.qmap), the schemas' preconditions, splits and merges (bep.play.schemas), the search's heuristic
    and the event predictor; the learning directory is snapshot in <out>/epoch_<k> (the format of the tasks:
    bep.brain.solve --learning <out>/epoch_<k> runs them on it).

Loops closed inside an epoch: play's failed calls become exploration start states; babble restarts from
states the schemas reached (their goal states) as well as from rare events.  Across sleeps: the dream's states
(its composed scenes, replayed starts and end states) are babble's, exploration's and play's scene starts.
"""
from __future__ import annotations

import argparse
import json
import pickle
import shutil
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from .arbiter import Arbiter
from .babble.discovery import babble_block, read_vocabulary, scene_info
from .babble.events import Events
from .config import BABBLE, LOOP, task_seed
from .explore.explore import Explorer, NoGoalSeed
from .explore.primitive import ctx_pair
from .play.play import Player
from .terminal import ProgressBar, ascii_bar
from .world.relations import RelationSet

SNAPSHOT = ("relations.json", "relations.npz", "relations_all.json", "relations_all.npz", "probes.npz",
            "primitives.json", "learning.json", "play.jsonl", "mind.jsonl", "mind_scenes.pkl", "dream_states.pkl",
            "dream_replays.pkl")


def epoch_summary(info: dict, elapsed: float) -> str:
    """One row per activity, using wall-time share and final mean arbiter progress."""
    seconds = defaultdict(float)
    blocks = Counter()
    for block in info["blocks"]:
        activity = block["activity"].partition(":")[0]
        seconds[activity] += block["wall_s"]
        blocks[activity] += 1

    curiosity = defaultdict(list)
    for name, stats in info["arbiter"].items():
        curiosity[name.partition(":")[0]].append(stats["progress"])

    activities = sorted(seconds.keys() | curiosity.keys())
    sleep = info["sleep"].get("sleep_s")
    if sleep is not None:
        seconds["sleep"] = sleep
        activities.append("sleep")
    overhead = elapsed - sum(seconds.values())
    if overhead >= 0.05:
        seconds["other"] = overhead
        activities.append("other")
    total = sum(seconds.values())

    width = max(map(len, ["Activity", *activities]))
    lines = [f"Epoch {info['epoch']}  {total:.1f}s",
             f"{'Activity':<{width}}  {'Blocks':>6}  {'Wall time':<27}  Curiosity"]
    for activity in activities:
        duration = seconds[activity]
        share = duration / total if total else 0.0
        time_bar = f"{ascii_bar(duration / 60.0, 12)} {duration:6.1f}s {share:4.0%}"
        score = "-"
        if activity in curiosity:
            progress = float(np.mean(curiosity[activity]))
            score = f"{ascii_bar(progress, 12)} {progress:.3f}"            # (learning progress: 0 ... 1)
        count = blocks[activity] if activity in blocks or activity in curiosity else "-"
        lines.append(f"{activity:<{width}}  {count:>6}  {time_bar}  {score}")
    slept = info.get("sleep") or {}
    if "relations" in slept:                 # what the sleep read from every event, and what got a schema
        lines.append(f"Relations  {len(slept['relations'])} discovered, {len(slept.get('schemas', []))} kept")
    return "\n".join(lines)


def remap_modes(archive, old_bits: list, new_bits: list) -> None:
    """Rewrite an archive's mode bitmasks from one vocabulary's bit order to another's (by relation name;
    bits of relations that no longer exist are dropped)."""
    if old_bits == new_bits:
        return
    where = {n: i for i, n in enumerate(new_bits)}

    def remap(m: int) -> int:
        if m < 0:
            return m
        out = 0
        for b, n in enumerate(old_bits):
            if m >> b & 1 and n in where:
                out |= 1 << where[n]
        return out
    for nd in archive.nodes:
        nd.mode = remap(int(nd.mode))
    archive.sM = [remap(int(m)) for m in archive.sM]


class Loop:
    def __init__(self, out: Path, scene: str, seed: int = 0, workers: int | None = None):
        from .workers import Pool
        from .world.scenes import scene_name
        scene = scene_name(scene)
        self.out, self.scene_name, self.seed = Path(out), scene, seed
        self.out.mkdir(parents=True, exist_ok=True)
        self.scene = scene_info(scene)
        self.pool = Pool(self.scene, workers or LOOP["workers"])
        self.rng = np.random.default_rng(seed)
        self.arbiter = Arbiter(np.random.default_rng(seed + 1))
        self.events = Events()
        self.explorers: dict[str, Explorer] = {}
        self.prims: list[dict] = []
        self.R_all: RelationSet | None = None
        self.vocab_version = 0
        self.player = Player(self.out, scene, seed)
        self.n_blocks = 0
        self.deadline = None                # the current epoch's end (time.time()), set by run_epoch
        self.extensions: list = []          # dreams, the map, schemas, heuristic, event predictor: sleep(loop) / ...
        state = self.out / "loop_state.pkl"
        if state.exists():                  # resume a run (next epochs after the saved ones)
            with open(state, "rb") as f:
                saved = pickle.load(f)
            from .world.objects import VIEW_DIM
            width = saved["events"].rows.views.shape[-1]
            if width != VIEW_DIM:           # recorded with another sensor layout: its states cannot be read now
                self.pool.close()
                raise SystemExit(f"{self.out} was learned with another sensor layout (pair views of {width} values, "
                                 f"now {VIEW_DIM}): it cannot be resumed. Pass another --out (or --seed) to start a "
                                 f"new run.")
            self.events, self.prims, self.epoch = saved["events"], saved["prims"], saved["epoch"]
            self.arbiter.hist = saved["arbiter"]
            self.R_all = RelationSet.load(self.out / "relations_all") if self.prims else None
            if self.prims:                  # stopped before the first schemas: no relations yet, babble resumes
                self._explorers()
        else:
            self.epoch = 0

    # --------------------------------------------------------- vocabulary and schemas
    def _chain(self, p: dict) -> dict:
        return {q["target"]: self.out / f"prim_{q['target']}" for q in self.prims if q["stage"] < p["stage"]}

    def _explorers(self) -> None:
        """One explorer per schema, its relations written in its folder; existing archives are kept (remapped
        to the current vocabulary's bits)."""
        from .babble.select import primitive_relations
        vocab = RelationSet.load(self.out / "relations")
        keep = {}
        for p in self.prims:
            folder = self.out / f"prim_{p['target']}"
            folder.mkdir(parents=True, exist_ok=True)
            rels = primitive_relations(vocab, p["target"])
            old_bits = old_keys = None
            if (folder / "relations.json").exists():
                prev = RelationSet.load(folder / "relations")
                old_bits = prev.bit_names()
                old_keys = {r.name: r.key() for r in prev}
            rels.save(folder / "relations")
            new_keys = {r.name: r.key() for r in rels}
            if old_bits is not None and (folder / "archive.npz").exists() and \
                    (old_bits != rels.bit_names() or old_keys != new_keys):
                # (unchanged bits and definitions: the archive and its cached fields stay; a relation redefined
                # under the same name: its goal flags and modes are re-read too)
                from .explore.archive import Archive
                a = Archive.load(folder / "archive.npz")
                remap_modes(a, old_bits, rels.bit_names())
                a.save(folder / "archive.npz")
                (folder / "remode").touch()               # the nodes' modes are re-read from their states (Explorer.load)
            ex = self.explorers.get(p["target"])
            try:
                keep[p["target"]] = Explorer(self.out, dict(p, scene=self.scene_name), self._chain(p), self.seed)
            except NoGoalSeed:                    # no goal state reproduced yet: not explored until a later sleep
                continue
            if ex is not None:                    # rebuilt at a sleep: its random streams continue
                keep[p["target"]].rng, keep[p["target"]].n_sub = ex.rng, ex.n_sub
                keep[p["target"]].fail_starts = ex.fail_starts
                keep[p["target"]].fail_infos = getattr(ex, "fail_infos", [None] * len(ex.fail_starts))
        self.explorers = keep

    def sleep(self) -> dict:
        """Between epochs: relations re-read from every event, schemas updated, archives remapped, then the
        extensions' sleep in order (the dream, the map, schema preconditions, splits and merges, the heuristic,
        the event predictor)."""
        t0 = time.time()
        old = self.R_all
        self.events.trim(BABBLE["max_probes"])
        R, vocab, prims, report = read_vocabulary(self.events, self.out, self.scene, old)
        for ext in self.extensions:                  # schemas merged into another stay merged
            if hasattr(ext, "keep_prims"):
                prims = ext.keep_prims(prims, R)
        self.R_all, self.prims = R, prims
        self.vocab_version += 1
        self._explorers()
        info = {"relations": [r.name for r in R], "schemas": [p["target"] for p in prims]}
        for ext in self.extensions:
            info.update(ext.sleep(self) or {})
        self.player.compact()
        self.pool.restart()                  # memory: fresh workers each epoch (their caches are rebuilt anyway)
        info["sleep_s"] = round(time.time() - t0, 1)
        self.arbiter.wake()
        return info

    # --------------------------------------------------------- activities
    def activities(self) -> list[str]:
        acts = ["babble"] + [f"explore:{t}" for t in self.explorers]
        if any((self.out / f"prim_{t}" / "archive.npz").exists() for t in self.explorers):
            acts.append("play")
        for ext in self.extensions:
            acts += ext.activities(self)
        return acts

    def schema_bases(self, n: int, dream: bool = False) -> list:
        """n babble restart states: those the schemas reached (their goal states: practising from new skills), or
        with ``dream`` the dream's states (its composed scenes and the starts it replayed: exploration's scene
        starts too).  A state explored in the scene is restored as it is (pair None), one of a two-body world
        embedded."""
        def pair_of(ex, nd):
            return None if ex.prim.scene is not None else ctx_pair(nd.B_pose)
        if dream:
            nodes = [(None, sc["state"], sc["ctrl"]) for ext in self.extensions if hasattr(ext, "pool")
                     for sc in ext.pool()]
            if not nodes or n <= 0:
                return []
            pick = self.rng.integers(len(nodes), size=n)
            return [{"pair": nodes[i][0], "state": nodes[i][1], "ctrl": nodes[i][2]} for i in pick]
        nodes = [(pair_of(ex, nd), nd.state, nd.ctrl) for ex in self.explorers.values()
                 for nd in ex.archive.nodes if nd.goal and ex.prim.kind == "object-object"]
        nodes += [(pair_of(ex, nd), nd.state, nd.ctrl) for ex in self.explorers.values()
                  for nd in ex.archive.nodes if nd.goal and ex.prim.kind != "object-object"
                  and ctx_pair(nd.B_pose)[1] != "spot"]
        if not nodes or n <= 0:
            return []
        pick = self.rng.integers(len(nodes), size=n)
        return [{"pair": nodes[i][0], "state": nodes[i][1], "ctrl": nodes[i][2]} for i in pick]

    def run_block(self, name: str) -> dict:
        t0 = time.time()
        self.n_blocks += 1
        measured = True
        if name == "babble":
            start = len(self.events)
            # little left to discover: shorter blocks (the time goes to the other activities)
            nov = getattr(self, "babble_novelty", 1.0)
            share = float(np.clip(nov / BABBLE["gate_novelty"], BABBLE["gate_min"], 1.0)) if self.prims else 1.0
            st = babble_block(self.pool, self.events, self.rng, task_seed(self.seed, 5000 + self.n_blocks),
                              n=max(8, int(BABBLE["block"] * share)),
                              schema_bases=self.schema_bases, table_dir=self.out, deadline=self.deadline)
            self.babble_novelty = st["novelty"]
            competence = 1.0 - st["novelty"]
            for ext in self.extensions:                      # how well the event predictor foresaw them
                c = ext.babble_competence(self.events, start) if hasattr(ext, "babble_competence") else None
                if c is not None:
                    competence = st["predicted"] = c
        elif name.startswith("explore:") and name.split(":", 1)[1] in self.explorers:
            t = name.split(":", 1)[1]
            st = self.explorers[t].run_block(self.pool, deadline=self.deadline)
            competence = st["competence"]
        elif name == "play":
            self._write_library()
            self.player.scenes = next((e.scenes for e in self.extensions if hasattr(e, "scenes")), [])
            st, fails = self.player.run_block(self.pool, deadline=self.deadline)
            self.add_failures([info for lst in fails.values() for *_, info in lst])
            competence = st["competence"]
            if competence is None and st["calls"]:   # calls made but none predicted yet (no earlier fit): no
                measured = False                     # measure, not a competence of 0 (play keeps its optimism)
        else:
            st, competence = next(e for e in self.extensions if name in e.activities(self)).run(self, name)
        if measured:                                 # (None: nothing to do for now, set aside until the sleep)
            self.arbiter.update(name, competence)
        st.update(activity=name, wall_s=round(time.time() - t0, 2),
                  competence=None if competence is None else round(float(competence), 4))
        return st

    def add_failures(self, starts: list) -> None:
        """Failed calls' starts (play's, or the dream's: ``start`` dicts of bep.play.play.call_and_record) become
        start states of their schema's exploration."""
        by: dict = {}
        for s in starts:
            if not s["ok"]:
                by.setdefault(s["primitive"], []).append(s)
        for t, lst in by.items():
            ex = self.explorers.get(t)
            if ex is not None:
                ex.add_failures([ex.prim.cfg_from_view(s["view"], s["ctrl"], s["pair"]) for s in lst], lst)

    def _write_library(self) -> None:
        """The files load_library reads are current (archives and metrics are saved by the explorers); written
        only when changed (the workers rebuild their library when its files change, bep.play.play.library_version)."""
        path = self.out / "primitives.json"
        text = json.dumps([p for p in self.prims if (self.out / f"prim_{p['target']}" / "archive.npz").exists()], indent=1)
        if not path.exists() or path.read_text() != text:
            path.write_text(text)

    # --------------------------------------------------------- epochs
    def run_epoch(self) -> dict:
        t0 = time.time()
        self.player.epoch = self.epoch
        blocks = []
        budget = LOOP["epoch_s"]
        self.deadline = t0 + budget          # blocks stop starting work at the budget's end
        with ProgressBar(f"Epoch {self.epoch}", budget, "s") as bar:
            def run_block(name):
                bar.update(time.time() - t0, name)
                blocks.append(self.run_block(name))

            read_at = BABBLE["min_probes"]
            while not self.prims and time.time() - t0 < budget:     # first epoch: babble until schemas
                run_block("babble")
                if len(self.events.recs) >= read_at:    # re-read as the store grows by half (not every block)
                    read_at = int(len(self.events.recs) * 1.5)
                    with bar.ticking("discovering schemas"):
                        R, vocab, prims, _ = read_vocabulary(self.events, self.out, self.scene, self.R_all)
                    if prims:
                        self.R_all, self.prims = R, prims
                        self._explorers()
            while self.prims and time.time() - t0 < budget:
                self.arbiter.set_activities(self.activities())
                run_block(self.arbiter.pick())
            wall = time.time() - t0
            bar.update(wall, "updating library")
            with bar.ticking("updating library"):
                self._write_library()
            info = {"epoch": self.epoch, "wall_s": round(wall, 1), "blocks": blocks, "arbiter": self.arbiter.summary(),
                    "competence": {t: (ex.history[-1]["success"] if ex.history else None) for t, ex in self.explorers.items()}}
            if self.prims:
                with bar.ticking("updating models"):
                    info["sleep"] = self.sleep()
            else:
                info["sleep"] = {}
            with bar.ticking("saving snapshot"):
                self._snapshot()
            with open(self.out / "epochs.jsonl", "a") as f:
                f.write(json.dumps(info, default=float) + "\n")
            self.epoch += 1
            with open(self.out / "loop_state.pkl", "wb") as f:
                pickle.dump({"events": self.events, "prims": self.prims, "epoch": self.epoch, "arbiter": self.arbiter.hist}, f)
            bar.clear()
        return info

    def _snapshot(self) -> None:
        snap = self.out / f"epoch_{self.epoch}"
        if snap.exists():
            shutil.rmtree(snap)
        snap.mkdir()
        for name in SNAPSHOT:
            if (self.out / name).exists():
                shutil.copy2(self.out / name, snap / name)
        (snap / "primitives.json").write_text(json.dumps(
            [p for p in self.prims if (self.out / f"prim_{p['target']}" / "archive.npz").exists()], indent=1))
        for p in self.prims:
            src = self.out / f"prim_{p['target']}"
            if (src / "archive.npz").exists():
                shutil.copytree(src, snap / src.name)
        for ext in self.extensions:
            if hasattr(ext, "snapshot"):
                ext.snapshot(self, snap)
        if LOOP["snapshots"] > 0:                   # bounded disk: the latest snapshots only
            for k in range(self.epoch - LOOP["snapshots"], -1, -1):
                old = self.out / f"epoch_{k}"
                if not old.exists():
                    break
                shutil.rmtree(old)

    def close(self) -> None:
        self.pool.close()


def make_loop(args) -> Loop:
    """The loop with its sleep-time and activity extensions, in their order: dreams (replays of remembered calls,
    before the models are refit), the cost-to-go map, the schemas' preconditions (splits and merges), the search's
    learned heuristic, the event predictor (babble's competence)."""
    from .babble.predictor import PredictorExtension
    from .brain.mind import DreamExtension
    from .explore.qmap import MapExtension
    from .play.schemas import SchemaExtension
    loop = Loop(Path(args.out), args.scene, args.seed, args.workers)
    dream = DreamExtension()
    dream.load(loop)
    from .brain.heuristic import HeuristicExtension
    schemas = SchemaExtension()
    schemas.load(loop)
    loop.extensions += [dream, MapExtension(), schemas, HeuristicExtension(), PredictorExtension()]
    return loop


def set_mind(on: bool) -> None:
    """Dream on or off, in this process and in the
    pool's workers (BEP_CONFIG, read when they import the configuration)."""
    import os
    from .config import MIND
    MIND["enabled"] = on
    cfg = json.loads(os.environ.get("BEP_CONFIG", "{}") or "{}")
    cfg.setdefault("MIND", {})["enabled"] = on
    os.environ["BEP_CONFIG"] = json.dumps(cfg)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scene", default="cubes4", help="learning scene (bep.world.scenes.LEARNING)")
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--out", default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--mind", choices=("on", "off"), default="on",
                    help="dream (replays and composed scenes at sleep); off: no dream")
    args = ap.parse_args()
    args.out = args.out or f"runs/seed{args.seed}"
    set_mind(args.mind == "on")
    from .world.objects import use_body
    use_body("float")
    loop = make_loop(args)
    if loop.epoch >= args.epochs:
        print(f"{args.out} has already learned {loop.epoch} epochs (--epochs {args.epochs}): nothing to do. "
              f"Pass a larger --epochs to continue it, or another --out to start a new run.", flush=True)
    elif loop.epoch > 0:
        print(f"Resuming {args.out} at epoch {loop.epoch} (epochs 0-{loop.epoch - 1} already done), "
              f"up to epoch {args.epochs - 1}.", flush=True)
    try:
        while loop.epoch < args.epochs:
            started = time.monotonic()
            info = loop.run_epoch()
            print(epoch_summary(info, time.monotonic() - started), flush=True)
    finally:
        loop.close()


if __name__ == "__main__":
    from .terminal import run_main
    run_main(main)
