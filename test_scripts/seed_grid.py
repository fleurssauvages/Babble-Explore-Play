"""Solve one task episode per seed, then show them all in one grid video.

    python test_scripts/seed_grid.py                                   # seeds 0-15, tower on cubes4, robot -> runs/seed_grid
    python test_scripts/seed_grid.py --stage video                     # only the video of what is already there
    python test_scripts/seed_grid.py --seeds 9 --task restack --param "DCBA>D/C/B/A" --root runs/destack_grid

Run: ``bep.brain.solve --seed k`` for k = 0..n-1, one after the other (each uses every core) ->
<root>/seed<k>.npz (the recording), <root>/seed<k>.json (the result), <root>/seed<k>.log.
Video: a sqrt(n) x sqrt(n) grid of the recordings in real time, one tile per seed; when an episode ends its tile
stays on its last frame and turns green (solved), red (no plan, search limit or error) or grey (time limit); the
whole grid is held still for --hold seconds at the end -> <root>/grid.mp4.

Every stage skips what is already done: a stopped script is relaunched with the same command.  Long: launch it
outside VS Code, e.g.
    systemd-run --user --unit=seed-grid --working-directory=$PWD .venv/bin/python test_scripts/seed_grid.py
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

GREEN, RED, GREY = (40, 200, 70), (225, 45, 45), None


def log(msg: str) -> None:
    print(time.strftime("%H:%M:%S"), msg, flush=True)


# ------------------------------------------------------------------ run
def run(args) -> None:
    for s in range(args.seeds):
        res = args.root / f"seed{s}.json"
        if res.exists():
            continue
        log(f"seed {s}: solving {args.task} on {args.scene} ({args.motor})")
        cmd = [sys.executable, "-m", "bep.brain.solve", "--scene", args.scene, "--task", args.task,
               "--motor", args.motor, "--seed", s, "--episodes", 1, "--save", args.root / f"seed{s}.npz",
               "--out", args.root / f"seed{s}.out.json"]
        cmd += ["--param", args.param] if args.param else []
        cmd += ["--learning", args.learning] if args.learning else []
        t0 = time.time()
        with open(args.root / f"seed{s}.log", "w") as f:
            code = subprocess.run(list(map(str, cmd)), stdout=f, stderr=subprocess.STDOUT).returncode
        out = args.root / f"seed{s}.out.json"
        if code == 0 and out.exists():
            ep = json.loads(out.read_text())["episodes"][0]
            r = {"status": "solved" if ep["success"] else ep.get("reason", "unsolved"), "time": ep.get("time"),
                 "decisions": ep.get("decisions")}
            out.unlink()
        else:
            r = {"status": "error", "exit_code": code}
        r["wall"] = round(time.time() - t0, 1)
        res.write_text(json.dumps(r))
        log(f"seed {s}: {r['status']} ({r['wall']:.0f} s wall)")


# ------------------------------------------------------------------ video
def outcome(status: str) -> tuple:
    """(colour, label): green solved, grey time limit, red anything else (no plan, search limit, error)."""
    if status == "solved":
        return GREEN, "solved"
    if status == "time":
        return GREY, "time out"
    return RED, {"no plan": "no plan", "search limit": "no plan (search limit)"}.get(status, status)


def goal_support(env, rec) -> dict:
    """The support of every body in the task's goal example (as bep.brain.solve builds it: the yardstick of its
    success test), rebuilt from the recording's task, parameter and learning."""
    from bep.brain.tasks import BUILDERS
    from bep.world.relations import RelationSet
    R = RelationSet.load(Path(str(rec["meta_learning"])) / "relations")
    return BUILDERS[str(rec["meta_task"])](env, R, str(rec["meta_param"]))[1]


def max_height(env, rec, set_state, support: dict | None = None) -> int:
    """The highest stack the episode reached, in bodies: per recorded state, the longest chain of bodies resting
    on one another down to the table (the task's support facts, ObjWorld.facts; a held body ends a chain), kept
    only when it lasted EXEC['hold_s'] (a body passing through is not a stack).  With ``support`` (the goal's,
    goal_support) only bodies on their goal support count: the stack the task builds, not the one it starts
    from (a restack)."""
    from bep.config import EXEC
    t = rec["state_time"]
    heights = np.zeros(len(t), int)
    for i in range(len(t)):
        set_state(env, rec, i)
        sup = env.facts()["support"]

        def depth(n, seen=()):
            s = sup.get(n)
            if support is not None and support.get(n) != s:
                return 0
            if s == "table":
                return 1
            if s in sup and s not in seen:
                d = depth(s, seen + (n,))
                return d + 1 if d else 0
            return 0
        heights[i] = max((depth(n) for n in sup), default=0)
    best = 0
    for h in sorted(set(heights.tolist()), reverse=True):
        run, start = False, 0.0
        for i in range(len(t)):
            if heights[i] >= h:
                start = t[i] if not run else start
                run = True
                if t[i] - start >= EXEC["hold_s"] - 1e-9:
                    return h
            else:
                run = False
    return best


def finish(img: np.ndarray, colour, border: int) -> np.ndarray:
    """A tile's last frame once its episode is over: tinted and framed (green, red), or greyed out."""
    f = img.astype(np.float32)
    if colour is GREY:
        g = f @ np.array([0.299, 0.587, 0.114], np.float32)
        f = np.repeat((0.45 * g + 70.0)[..., None], 3, axis=-1)
    else:
        c = np.array(colour, np.float32)
        f = 0.6 * f + 0.4 * c
        f[:border], f[-border:], f[:, :border], f[:, -border:] = c, c, c, c
    return np.clip(f, 0, 255).astype(np.uint8)


def video(args) -> Path:
    os.environ.setdefault("MUJOCO_GL", "egl")
    import imageio.v2 as imageio
    import mujoco
    from PIL import Image, ImageDraw, ImageFont
    from bep.replay import _camera, _set_state, _world, load_recording

    n, side = args.seeds, math.ceil(math.sqrt(args.seeds))
    W, H = args.width, args.height
    font = lambda size: ImageFont.truetype(args.font, size) if Path(args.font).exists() else ImageFont.load_default(size)  # noqa: E731
    f_seed, f_status = font(int(H * 0.07)), font(int(H * 0.11))
    tiles = []
    for s in range(n):
        res = args.root / f"seed{s}.json"
        r = json.loads(res.read_text()) if res.exists() else {"status": "missing"}
        colour, label = outcome(r["status"])
        if r["status"] == "solved" and r.get("time") is not None:
            label += f"  {r['time']:.1f} s"
        tile = {"seed": s, "colour": colour, "label": label, "rec": None}
        npz = args.root / f"seed{s}.npz"
        if npz.exists():
            rec = load_recording(npz)
            env = _world(rec)
            m = env.model
            m.vis.global_.offwidth, m.vis.global_.offheight = max(m.vis.global_.offwidth, W), max(m.vis.global_.offheight, H)
            cam = mujoco.MjvCamera()
            mujoco.mjv_defaultCamera(cam)
            _camera(cam)
            tile.update(rec=rec, env=env, cam=cam, rel=rec["state_time"] - rec["state_time"][0],
                        renderer=mujoco.Renderer(m, height=H, width=W, max_geom=max(10000, m.ngeom + 512)))
            if colour is GREY:                          # a time out: how high it got
                _set_state(env, rec, 0)
                h = max_height(env, rec, _set_state, goal_support(env, rec))
                tile["label"] += f" · max {h} cube{'s' if h != 1 else ''}"
                log(f"seed {s}: highest stack {h}")
        tiles.append(tile)
    end = max([t["rel"][-1] for t in tiles if t["rec"] is not None] or [0.0])
    times = np.arange(0.0, end + 0.5 / args.fps, 1.0 / args.fps)

    def caption(img: np.ndarray, t: dict, done: bool) -> np.ndarray:
        im = Image.fromarray(img)
        d = ImageDraw.Draw(im)
        pad = int(H * 0.03) + args.border
        d.text((pad, pad), f"seed {t['seed']}", font=f_seed, fill=(255, 255, 255), stroke_width=3, stroke_fill=(0, 0, 0))
        if done:
            d.text((W // 2, H - 2 * pad), t["label"], font=f_status, anchor="ms", fill=(255, 255, 255), stroke_width=4,
                   stroke_fill=(0, 0, 0))
        return np.asarray(im)

    def tile_frame(t: dict, time_s: float) -> np.ndarray:
        if t["rec"] is None:                           # no recording (the episode crashed): its colour from the start
            return caption(finish(np.zeros((H, W, 3), np.uint8), t["colour"], args.border), t, True)
        done = time_s >= t["rel"][-1]
        if done and "last" in t:
            return t["last"]
        i = min(len(t["rel"]) - 1, int(np.searchsorted(t["rel"], time_s, side="left")))
        _set_state(t["env"], t["rec"], i)
        t["renderer"].update_scene(t["env"].data, camera=t["cam"])
        img = np.asarray(t["renderer"].render(), dtype=np.uint8)
        if not done:
            return caption(img, t, False)
        t["last"] = caption(finish(img, t["colour"], args.border), t, True)
        return t["last"]

    out = args.root / "grid.mp4"
    grid = np.zeros((side * H, side * W, 3), np.uint8)
    writer = imageio.get_writer(out, format="FFMPEG", mode="I", fps=args.fps, codec="libx264", pixelformat="yuv420p",
                                macro_block_size=1, output_params=["-crf", str(args.crf), "-preset", "medium"])
    log(f"video: {n} tiles, {end:.1f} s + {args.hold:g} s still, {side * W}x{side * H} at {args.fps:g} fps -> {out}")
    with writer:
        for k, ts in enumerate(times):
            for j, t in enumerate(tiles):
                r, c = divmod(j, side)
                grid[r * H:(r + 1) * H, c * W:(c + 1) * W] = tile_frame(t, ts)
            writer.append_data(grid)
            if k % int(10 * args.fps) == 0:
                log(f"  {ts:5.1f} / {end:.1f} s")
        last = np.zeros_like(grid)                     # every tile in its final state, held still
        for j, t in enumerate(tiles):
            r, c = divmod(j, side)
            last[r * H:(r + 1) * H, c * W:(c + 1) * W] = tile_frame(t, end + 1.0)
        for _ in range(int(round(args.hold * args.fps))):
            writer.append_data(last)
    for t in tiles:
        if t["rec"] is not None:
            t["renderer"].close()
    counts = {}
    for t in tiles:
        key = t["label"].split("  ")[0].split(" · ")[0]
        counts[key] = counts.get(key, 0) + 1
    log(f"wrote {out}: {counts}")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=["all", "run", "video"], default="all")
    ap.add_argument("--seeds", type=int, default=16, help="seeds 0..n-1 (a square number fills the grid)")
    ap.add_argument("--scene", default="cubes4")
    ap.add_argument("--task", default="tower")
    ap.add_argument("--param", default=None)
    ap.add_argument("--motor", choices=["robot", "hog"], default="robot")
    ap.add_argument("--learning", default="runs/seed0/epoch_2")
    ap.add_argument("--root", type=Path, default=Path("runs/seed_grid"))
    ap.add_argument("--width", type=int, default=960, help="tile width (even)")
    ap.add_argument("--height", type=int, default=540, help="tile height (even)")
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--crf", type=int, default=18, help="H.264 quality (lower: better, larger)")
    ap.add_argument("--hold", type=float, default=5.0, help="seconds of still image at the end")
    ap.add_argument("--border", type=int, default=12, help="width of a finished tile's frame (pixels)")
    ap.add_argument("--font", default="/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf")
    args = ap.parse_args()
    args.root.mkdir(parents=True, exist_ok=True)
    if args.stage in ("all", "run"):
        run(args)
    if args.stage in ("all", "video"):
        video(args)


if __name__ == "__main__":
    main()
