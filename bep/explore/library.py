"""The library of a scene's learning: its relations and explored primitives, and how to call them.

* ``load_library``: the explored primitives of a learning directory (relations, primitive, field, goal states).
* ``bindings``: every way to call a primitive in a world: subject X of the primitive's X kind, target a
  body of its Y kind or a table spot (object-object), none otherwise.
* ``load_play``: the play records of the learning.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ..world.geometry import Spot
from ..world.objects import is_fixture
from ..world.relations import CC, RelationSet
from ..world.scenes import home_spots
from .archive import Archive
from .primitive import DiscoveredPrimitive, file_sig


def _one(scene) -> Path:
    """A learning directory, given as such or as the one-element list learning_dirs returns."""
    if isinstance(scene, (list, tuple)):
        (scene,) = scene
    return Path(scene)


def load_library(scene, cache: dict | None = None) -> tuple:
    """(relations, target -> (primitive, field, goal states)) of one learning directory.

    ``cache``: primitives and fields kept from the previous load, reused while the files they are built from are
    unchanged (a worker reloading after one schema's exploration rebuilds only that schema's field)."""
    from .field import field_for
    from .goal_quality import load_model
    scene = _one(scene)
    R = RelationSet.load(scene / "relations")
    lib, specs = {}, json.loads((scene / "primitives.json").read_text())
    info = json.loads((scene / "learning.json").read_text())
    covered = {tuple(p) for p in info["pairs"]}           # the (X kind, Y kind) pairs the learning was probed on
    used = set()
    shared = file_sig(scene / "relations.json", scene / "relations.npz", scene / "probes.npz", scene / "learning.json")
    for p in specs:
        relation = R.get(p["target"])
        relation.kinds = {tuple(k) for k in p["roles"]}
        relation.covered = covered
        folder = scene / f"prim_{p['target']}"
        arc = folder / "archive.npz"
        if not arc.exists():
            continue
        pkey = ("prim", json.dumps(p, sort_keys=True), shared)
        fkey = ("field", pkey, file_sig(arc, folder / "metric.json"))
        used |= {pkey, fkey}
        if cache is not None and pkey in cache:
            prim = cache[pkey]
        else:
            prim = DiscoveredPrimitive(R, p["target"], kinds=tuple(p["kinds"]), probes=str(scene / "probes.npz"),
                                       scene=info["scene"])
            if cache is not None:
                cache[pkey] = prim
        prim.roles = {tuple(k) for k in p["roles"]}
        prim.persistence = load_model(folder, relation)     # the goal reward's weights (bep.explore.goal_quality)
        mt = folder / "metric.json"
        if mt.exists():                   # the distance learned during exploration (before the roadmap is built)
            prim.set_metric({int(m): w for m, w in json.loads(mt.read_text()).items()})
        if cache is not None and fkey in cache:
            field, goals = cache[fkey]
        else:
            A = Archive.load(arc)
            field, goals = field_for(arc, prim, archive=A), np.array([nd.z for nd in A.nodes if nd.goal])
            if cache is not None:
                cache[fkey] = (field, goals)
        lib[p["target"]] = (prim, field, goals)
    if cache is not None:
        for k in [k for k in cache if k not in used]:
            del cache[k]
    # roles any primitive of the library was learned in, per relation kind (a primitive extrapolates only to
    # roles no primitive of its kind covers)
    roles: dict = {}
    for prim, _, _ in lib.values():
        roles.setdefault(prim.kind, set()).update(prim.roles)
    for prim, _, _ in lib.values():
        prim.covered = roles[prim.kind]
    return R, lib


def learning_dirs(spec, given: str | None = None, scenes: list[str] | None = None) -> list[Path]:
    """The learning directory given, or the latest saved learning of each source scene under runs/ (``scenes``:
    the source scenes, default the scene's own ``learned_from``; a learning or one of its epoch snapshots)."""
    if given:
        return [Path(given)]
    runs = Path("runs")
    scenes = scenes or spec.learned_from or [spec.name]
    roots = {metadata.parent for metadata in runs.rglob("learning.json")}
    candidates = roots | {epoch for root in roots for epoch in root.glob("epoch_*")}
    latest = {scene: {} for scene in scenes}
    for path in candidates:
        primitives = path / "primitives.json"
        if not all(file.is_file() for file in (primitives, path / "relations.json", path / "relations.npz")):
            continue
        epoch_suffix = path.name.removeprefix("epoch_")
        is_snapshot = path.name.startswith("epoch_") and epoch_suffix.isdecimal()
        root, epoch = (path.parent, int(epoch_suffix)) if is_snapshot else (path, -1)
        metadata = path / "learning.json" if (path / "learning.json").is_file() else root / "learning.json"
        try:
            scene = json.loads(metadata.read_text())["scene"]
            if scene not in latest:
                continue
            if is_snapshot:
                # The writer saves the primitive list before copying the archives into the snapshot.
                specs = json.loads(primitives.read_text())
                if any(not (path / f"prim_{p['target']}" / "archive.npz").is_file() for p in specs):
                    continue
            saved_at = primitives.stat().st_mtime_ns
        except (FileNotFoundError, json.JSONDecodeError):
            continue
        by_run = latest[scene]
        candidate = (epoch, saved_at, path)
        if root not in by_run or candidate > by_run[root]:
            by_run[root] = candidate

    result = []
    for scene in scenes:
        if not latest[scene]:
            raise FileNotFoundError(f"No saved learning for {scene!r} under {runs}/. "
                                    "Pass --learning with a learning directory.")
        _, _, path = max(latest[scene].values(), key=lambda candidate: candidate[1:])
        result.append(path)
    return result


def load_play(scene, R=None) -> list[dict]:
    """Play records of one learning directory (``R`` is not read): of each primitive, the latest
    PLAY['history_cap'] records, as play's own models (a schema that improved during
    learning is not judged by its early failures), then the dream's simulated ones."""
    from ..config import PLAY
    from ..play.effect import load
    from ..play.play import cap_per_primitive, keep_mind
    d = _one(scene)
    out = cap_per_primitive(load(d / "play.jsonl"), PLAY["history_cap"]) if (d / "play.jsonl").exists() else []
    if (d / "mind.jsonl").exists():
        out += keep_mind(load(d / "mind.jsonl"))
    return out


def bindings(env, prim) -> list[tuple]:
    """(X, target) pairs a primitive can be called with in this world; target None, a body or "spot"."""
    def fits(n, kind):
        """A fixture needs its own kind; any free body may take a free body's role (a primitive learned on
        one shape is extrapolated to others)."""
        return env.kinds[n] == kind if is_fixture(kind) or is_fixture(env.kinds[n]) else True
    r = prim.rel_target
    roles, covered = getattr(prim, "roles", None), getattr(prim, "covered", set())

    def role_ok(kx, ky=None):
        """Learned in this role, or a role no primitive of its kind was learned in (extrapolation)."""
        if not roles:
            return True
        if ky is None:                                   # X alone (hand-object, state, or a table spot)
            return kx in {k[0] for k in roles} or kx not in {k[0] for k in covered}
        return (kx, ky) in roles or (kx, ky) not in covered
    kd = env.kinds
    xs = [n for n in env.cubes if fits(n, prim.kinds[0]) and r.applies(kd[n]) and role_ok(kd[n])]
    if prim.kind != CC:
        return [(x, None) for x in xs]
    out = []
    for x in xs:
        out += [(x, y) for y in env.cubes if y != x and fits(y, prim.kinds[1]) and r.applies(kd[x], kd[y])
                and role_ok(kd[x], kd[y])]
        if not is_fixture(prim.kinds[1]) and prim.accepts_spot:
            out.append((x, "spot"))
    return out


def resolve_target(env, target, x: str | None = None):
    """'spot' -> X's designated table spot (bep.world.scenes.home_spots); otherwise unchanged."""
    if target == "spot":
        return Spot(*home_spots(env)[x], 0.0)
    return target
