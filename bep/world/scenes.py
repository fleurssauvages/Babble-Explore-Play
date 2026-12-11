"""The scenes, as data: bodies, where they start, and the tasks that can be asked in them.

Learning uses a scene's bodies and layouts only.  Tasks are physical goal *examples* (the bodies arranged as
they should end up), built by bep.brain.tasks and read through the discovered relations at run time.

    cubes4      four cubes             the learning scene (babble and play in the scene, explore on pairs);
                                       tasks tower, arrange, restack
    cubes6      six cubes              tower, learned from cubes4 (bep.brain.solve --learned-from)
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np

from ..config import TABLE_ANGLE, TABLE_RHO
from .objects import FIXTURES, LIBRARY, ObjWorld, apply_layout, table_layout

FIXTURE_NAMES = "PQSTUV"


@dataclass
class SceneSpec:
    name: str
    objects: str                              # free bodies
    shapes: list                              # their shapes (cycled)
    fixtures: list = field(default_factory=list)          # fixture kinds, named P, Q, ...
    fixture_poses: list = field(default_factory=list)     # (x, y, yaw[, z]) of each fixture's base
    learned_from: list = field(default_factory=list)      # minimal scenes whose learning the scene reuses
    start_rho: tuple = TABLE_RHO              # where free bodies start (radial band on the table)
    tools: dict = field(default_factory=dict)  # name -> shape of free bodies placed within reach
    tasks: dict = field(default_factory=dict)  # task name -> (default parameter, help); builders: bep.brain.tasks


LEGACY = {"pair_cubes": "cubes4", "2cubes": "cubes4", "3cubes": "cubes4"}   # earlier learning scenes (saved
                                                                            # learnings name them)


def scene_name(name: str) -> str:
    """A scene's current name (learnings saved under an earlier name still resolve)."""
    return LEGACY.get(name, name)

SCENES = {
    "cubes4": SceneSpec("cubes4", "ABCD", ["cube"],
                        tasks={"tower": ("DCBA", "bottom -> top"),
                               "arrange": ("DC/BA", "one bottom-to-top order per group"),
                               "restack": ("DCBA>ABCD", "start tower > goal tower, bottom -> top")}),
    "cubes6": SceneSpec("cubes6", "ABCDEF", ["cube"], learned_from=["cubes4"],
                        tasks={"tower": ("FEDCBA", "bottom -> top")}),
}
LEARNING = sorted(n for n, s in SCENES.items() if not s.learned_from)     # scenes that learn from themselves


# ------------------------------------------------------------------ worlds
def build_scene(spec: SceneSpec, tag: str = "app", body: str | None = None) -> ObjWorld:
    shapes = {n: spec.tools.get(n, spec.shapes[i % len(spec.shapes)]) for i, n in enumerate(spec.objects)}
    fix = {FIXTURE_NAMES[i]: k for i, k in enumerate(spec.fixtures)}
    assert not set(shapes) & set(fix), "body names clash"
    env = ObjWorld({n: LIBRARY[k] for n, k in shapes.items()}, {n: FIXTURES[k] for n, k in fix.items()}, tag=tag,
                   body=body)
    env.kinds = {**shapes, **fix}
    env.fixture_poses = {FIXTURE_NAMES[i]: tuple(p) for i, p in enumerate(spec.fixture_poses)}
    return env


def scene_pairs(spec: SceneSpec) -> list[tuple[str, str]]:
    """The (X, Y) kind pairs that exist in a scene: X a free body or a fixture's moving part, Y another
    body (what the probe samples)."""
    kinds = {n: spec.tools.get(n, spec.shapes[i % len(spec.shapes)]) for i, n in enumerate(spec.objects)}
    kinds.update({FIXTURE_NAMES[i]: k for i, k in enumerate(spec.fixtures)})
    if len(kinds) == 1:                              # a single body: probed against the virtual reference
        return [(next(iter(kinds.values())), "spot")]
    return sorted({(kinds[x], kinds[y]) for x in kinds for y in kinds if x != y})


def scene_kinds(spec: SceneSpec) -> tuple[list, list]:
    """Kinds of free bodies and of fixtures in a scene (what the probe needs)."""
    free = sorted({spec.tools.get(n, spec.shapes[i % len(spec.shapes)]) for i, n in enumerate(spec.objects)})
    return free, sorted(set(spec.fixtures))


# ------------------------------------------------------------------ layouts
def _spot_fn(env, fix_poses):
    def fn(rng):
        for _ in range(1000):
            r, a = rng.uniform(*TABLE_RHO), rng.uniform(-TABLE_ANGLE, TABLE_ANGLE)
            p = np.array([r * np.cos(a), r * np.sin(a)])
            if all(np.linalg.norm(p - np.array(fp[:2])) > float(np.hypot(*env.fixtures[n].part.half[:2])) + 0.12
                   for n, fp in fix_poses.items()):
                return float(p[0]), float(p[1])
        raise RuntimeError("no free table spot")
    return fn


def home_spots(env, gap: float = 0.04) -> dict[str, tuple[float, float]]:
    """Each free body's designated table spot: the bodies in name order along the nearest ring of the table area in
    front of the robot (an ordered default scene), each clear of the fixtures and of the other bodies' spots by
    ``gap``.  Every placement of a body on the table aims at its own spot (bep.explore.library.resolve_target, the
    brains' ``spot``), so exploration, play and tasks read "X on the table" in one frame."""
    homes = getattr(env, "_homes", None)
    if homes is not None:
        return homes
    fix = {n: env.model.body_pos[env.fix_bid[n]][:2] for n in env.fixtures}
    radius = {n: float(np.hypot(*np.asarray(env.shape(n).half, float)[:2])) for n in env.free}
    homes, taken = {}, []
    step = 2 * max(radius.values(), default=0.03) + gap
    rings = np.arange(TABLE_RHO[0], TABLE_RHO[1] + 1e-9, step)
    for n in sorted(env.free):
        done = False
        for rho in rings:
            for a in np.arange(-TABLE_ANGLE, TABLE_ANGLE + 1e-9, 0.25 * step / rho):
                p = np.array([rho * np.cos(a), rho * np.sin(a)])
                if any(np.linalg.norm(p - np.asarray(fp[:2])) <= float(np.hypot(*env.fixtures[f].part.half[:2])) + 0.12
                       for f, fp in fix.items()):
                    continue
                if all(np.linalg.norm(p - q) > radius[n] + r + gap for q, r in taken):
                    homes[n] = (float(p[0]), float(p[1]))
                    taken.append((p, radius[n]))
                    done = True
                    break
            if done:
                break
        if not done:
            raise RuntimeError(f"no designated table spot for {n}")
    env._homes = homes
    return homes


def table_spot_fn(env):
    """Table spots clear of the scene's fixtures (at their current poses)."""
    poses = {n: env.model.body_pos[env.fix_bid[n]][:2] for n in env.fixtures}
    return _spot_fn(env, poses)


def random_layout(env, rng) -> tuple[dict, dict]:
    """Fixtures at the scene's poses (or anywhere in their regions), joints at random, free bodies apart."""
    layout, joints = {}, {}
    poses = getattr(env, "fixture_poses", {})
    for n, fx in env.fixtures.items():
        reg = fx.region
        layout[n] = poses.get(n) or (rng.uniform(*reg[0]), rng.uniform(*reg[1]), rng.uniform(*reg[2]))
        joints[n] = float(rng.integers(2)) if rng.random() < 0.5 else float(rng.random())
    layout.update(table_layout(rng, env.free, env.shapes, _spot_fn(env, layout)))
    return layout, joints


def _spots(rng, radii, rho, avoid, angle=TABLE_ANGLE):
    out = []
    for radius in radii:
        for _ in range(2000):
            r, a = rng.uniform(*rho), rng.uniform(-angle, angle)
            p = np.array([r * np.cos(a), r * np.sin(a)])
            if abs(p[1]) > 0.55 or p[0] > 0.97:
                continue
            if all(np.linalg.norm(p - q) > radius + other for q, other in (*out, *avoid)):
                out.append((p, radius))
                break
        else:
            raise RuntimeError("could not lay the scene out")
    return [p for p, _ in out]


def start_layout(env, spec: SceneSpec, rng):
    """Fixtures at their poses (joints closed), the free bodies apart in the scene's start band."""
    layout = {FIXTURE_NAMES[i]: p for i, p in enumerate(spec.fixture_poses)}
    radius = {n: float(np.linalg.norm(env.shape(n).half[:2])) for n in env.cubes}
    avoid = [(np.array(p[:2]), radius[n]) for n, p in layout.items()]
    names = [n for n in env.free if n not in spec.tools]
    for n, p in zip(names, _spots(rng, [radius[n] for n in names], spec.start_rho, avoid)):
        layout[n] = (float(p[0]), float(p[1]), env.shape(n).sample_yaw(rng))
    for n in spec.tools:
        occupied = avoid + [(np.array(layout[m][:2]), radius[m]) for m in layout if m in env.free]
        p = _spots(rng, [radius[n]], (0.38, 0.5), occupied, angle=0.5)[0]
        layout[n] = (float(p[0]), float(p[1]), env.shape(n).sample_yaw(rng))
    apply_layout(env, layout, joints={n: 0.0 for n in env.fixtures})
    return layout


# ------------------------------------------------------------------ a two-body state in a scene
_JSIZE = {0: (7, 6), 1: (4, 3), 2: (1, 1), 3: (1, 1)}         # mjtJoint: free, ball, slide, hinge -> (nq, nv)


def _joint_names(env) -> list[str]:
    import mujoco
    return [mujoco.mj_id2name(env.model, mujoco.mjtObj.mjOBJ_JOINT, j) for j in range(env.model.njnt)]


def embed_pair(scene, pair_env, rng, names: tuple[str, str] | None = None, *, settle_steps: int = 30,
               clearance: float = 0.06):
    """Put the state of a two-body world (bodies A, B and the hand, as ``pair_env`` holds it) into ``scene``:
    A and B become two scene bodies of their kinds (``names``, else drawn at random), the robot takes the pair
    world's posture and command, every other body is laid on the table apart from them and from the hand
    (``clearance`` m beyond their footprints).  A world without B (Y a table spot) gives one body.  Returns the
    names given to its roles, or None when their kinds are not in the scene or nothing fits without
    interpenetration."""
    import mujoco
    roles = [r for r in ("A", "B") if r in pair_env.free]
    if len(roles) < len(pair_env.cubes):              # (a fixture role: not embedded)
        return None
    kinds = [pair_env.kinds[r] for r in roles]
    if names is None:
        names = []
        for k in kinds:
            pool = [n for n in scene.free if scene.kinds.get(n) == k and n not in names]
            if not pool:
                return None
            names.append(str(pool[int(rng.integers(len(pool)))]))
    names = tuple(names)
    if any(n not in scene.free for n in names):
        return None
    layout, joints = random_layout(scene, rng)
    apply_layout(scene, layout, settle_steps=1, joints=joints)
    dp, ds = pair_env.data, scene.data
    rename = {f"cube{r}_free": f"cube{n}_free" for r, n in zip(roles, names)}
    m_s, m_p = scene.model, pair_env.model
    sid = {n: j for j, n in enumerate(_joint_names(scene))}
    for j, n in enumerate(_joint_names(pair_env)):
        if n is None or (n.startswith("cube") and n not in rename) or n.endswith("_joint") and n[0] in "AB":
            continue
        k = sid.get(rename.get(n, n))
        if k is None:
            continue
        nq, nv = _JSIZE[int(m_p.jnt_type[j])]
        a, b = int(m_p.jnt_qposadr[j]), int(m_s.jnt_qposadr[k])
        ds.qpos[b:b + nq] = dp.qpos[a:a + nq]
        a, b = int(m_p.jnt_dofadr[j]), int(m_s.jnt_dofadr[k])
        ds.qvel[b:b + nv] = dp.qvel[a:a + nv]
    nu = min(len(ds.ctrl), len(dp.ctrl))
    ds.ctrl[:nu] = dp.ctrl[:nu]
    if scene.floating:
        a = scene.hand_qadr
        ds.mocap_pos[scene.mocap_id] = ds.qpos[a:a + 3]
        ds.mocap_quat[scene.mocap_id] = ds.qpos[a + 3:a + 7]
    mujoco.mj_forward(scene.model, ds)
    # the other bodies: away from X, Y and the hand
    pinch, _ = scene.hand_pose()
    taken = [(ds.qpos[scene.cube_qadr[n]:scene.cube_qadr[n] + 2].copy(), float(np.hypot(*scene.shapes[n].half[:2])))
             for n in names] + [(pinch[:2].copy(), 0.05)]
    spot = table_spot_fn(scene)
    for n in scene.free:
        if n in names:
            continue
        r_n = float(np.hypot(*scene.shapes[n].half[:2]))
        for _ in range(200):
            p = np.array(spot(rng))
            if all(np.linalg.norm(p - q) > r_n + r + clearance for q, r in taken):
                break
        else:
            return None
        scene.place(n, float(p[0]), float(p[1]), scene.shapes[n].sample_yaw(rng))
        taken.append((p, r_n))
    mujoco.mj_forward(scene.model, ds)
    if scene.bad_penetration(ds):
        return None
    mujoco.mj_step(scene.model, ds, nstep=settle_steps)
    ds.time = 0.0
    return names


@lru_cache(maxsize=None)
def scene_world(name: str, body: str | None = None) -> ObjWorld:
    """The scene's world, one per process and scene (babble's probes and their reading)."""
    return build_scene(SCENES[scene_name(name)], f"scene_{name}", body=body)
