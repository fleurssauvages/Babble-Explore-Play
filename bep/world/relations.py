"""Discovered relations: classifiers over object-relative features + contacts.

Features are computed from the two-object pair view (``objects.VIEW_S``) of any
world, and are expressed in the objects' own units, so one relation can hold
between objects of different shapes:

* object-object, ordered pair (X, Y): X's centre in Y's gravity-aligned frame,
  divided per axis by the combined extents (x, y: Y's half extent + X's
  horizontal radius; z: the two half heights), so X resting on top of Y is
  z = 1 for every pair of shapes; contacts (X-Y, X-table, Y-table); tilts.
* hand-object (E, X): what fixes the contact points of the parallel gripper on X,
  and nothing else: the pinch point (between the finger pads) in X's frame
  divided by X's half extents, the closing axis (the line the fingers move along)
  in X's frame, without sign (the gripper is symmetric under a half turn) and
  folded by X's own symmetry (a cube grasped along x or along y is one grasp),
  and the finger opening divided by X's graspable width; contacts of each finger,
  of the hand body, and of X with its support (so grasping, pushing and carrying
  can be different signatures).  The rotation of the hand about its closing axis
  (approaching from above or from the side) leaves the contact points unchanged
  and is not part of the state: the controller chooses it.
* object state (X): the joint value of a moving part (drawer, door), normalised
  by its range; 0 for free bodies.
* yaw codes use each shape's own symmetry (none for a cylinder).

The features above are the state the motor and exploration work in.  A relation (what an action makes)
is described by contact faces only (``contact_faces``): which face of a body each contact touches, the
dominant signed axis (+x, -x, +y, -y, +z, -z) of the contact normal in the body's own frame:

* hand-object: the faces of X touched by the left finger, the right finger and the palm (none when the part
  does not touch X);
* object-object: the face of X and the face of Y of their contact (none when they do not touch), and
  whether the hand touches X, and Y (``flags``: c_hx, c_hy; those the probe needs to tell its states apart).

A relation is a pattern of faces found by the probe (an entry may be "any"); it holds when some symmetry of
the bodies maps the state's faces onto the pattern (X's, and Y's, own symmetry about its vertical axis, and
for the hand the exchange of its two fingers) and its contact flags hold.  Object-state relations stay a
cluster of joint values.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from ..config import PRIMS
from .geometry import DIST_CUTOFF, quat_to_mat, rotate_into_yaw_frame

CC, HC, SC = "object-object", "hand-object", "object-state"
CC_FLAGS = ("c_hx", "c_hy")                  # object-object contact flags: the hand touches X, the hand touches Y


# --------------------------------------------------------------- features
def tilt_of(R):
    """1 - |cos| of the angle between vertical and the body axis closest to it: 0 for a body resting on
    any face (a box on its side is not tipped), 1 for one standing on an edge at 45 degrees x 2."""
    return 1.0 - np.clip(np.abs(R[..., 2, :]).max(axis=-1), 0.0, 1.0)


def _yaw_tilt(R):
    return np.arctan2(R[..., 1, 0], R[..., 0, 0]), tilt_of(R)


def wrap_sym(theta, period):
    """Angle modulo a symmetry period (0 = full symmetry: the angle carries no information)."""
    period = np.asarray(period, float)
    safe = np.where(period > 0, period, 1.0)
    return np.where(period > 0, np.mod(theta + safe / 2, safe) - safe / 2, 0.0)


def sym_code(theta, period) -> np.ndarray:
    """2-D code of an angle with the given symmetry period, |d code| ~ |d theta| / 4 * (2 pi / period)."""
    period = np.asarray(period, float)
    k = np.where(period > 0, 2 * np.pi / np.where(period > 0, period, 1.0), 0.0)
    return np.stack([np.cos(k * theta) / 4.0, np.sin(k * theta) / 4.0], axis=-1)


def frames(sens: np.ndarray, S, roles: str = "AB") -> dict:
    """The rotations ``R<role>`` of the bodies of a pair view and their upright frames ``U<role>`` (upright), shared
    by the features of one view (pair_features)."""
    g = lambda k: sens[..., getattr(S, k)]  # noqa: E731
    out = {}
    for r in roles:
        out[f"R{r}"] = R = quat_to_mat(g(f"{r}_quat"))
        out[f"U{r}"] = upright(R, g(f"{r}_ext"), g(f"{r}_sym"), g(f"{r}_art"))
    return out


def cc_features(sens: np.ndarray, S, order: str = "AB", fr: dict | None = None) -> dict:
    """Ordered pair features; ``order='AB'`` gives X=A, Y=B, 'BA' the swap.  ``fr``: the view's frames."""
    fr = frames(sens, S) if fr is None else fr
    a, b = ("A", "B") if order == "AB" else ("B", "A")
    g = lambda k: sens[..., getattr(S, k)]  # noqa: E731
    pX, eX, symX, pY, eY = g(f"{a}_pos"), g(f"{a}_ext"), g(f"{a}_sym"), g(f"{b}_pos"), g(f"{b}_ext")
    yawX, tiltX = _yaw_tilt(fr[f"R{a}"])
    yawY, tiltY = _yaw_tilt(fr[f"R{b}"])
    d = rotate_into_yaw_frame(pX - pY, yawY)
    rX = np.maximum(eX[..., 0], eX[..., 1])
    scale = np.stack([eY[..., 0] + rX, eY[..., 1] + rX, eX[..., 2] + eY[..., 2]], axis=-1)
    tX, tY = sens[..., S.A_table] > 0, sens[..., S.B_table] > 0
    hX = (sens[..., S.lf_A] > 0) | (sens[..., S.rf_A] > 0) | (sens[..., S.hand_A] > 0)     # the hand touches X / Y
    hY = sens[..., S.hand_B] > 0
    faces = pair_faces(sens, S, fr)
    if order == "BA":
        tX, tY, hX, hY = tY, tX, hY, hX
        faces = {"c_face": faces["c_face"][..., ::-1], "c_near": faces["c_near"][..., ::-1],
                 "c_dist": faces["c_dist"], "symA": faces["symB"], "symB": faces["symA"]}
    return {"p": d / scale, "p_m": d, "yaw": wrap_sym(yawX - yawY, symX), "sym": symX,
            "c_xy": sens[..., S.A_B] > 0, "c_xt": tX, "c_hx": hX, "c_hy": hY,
            "tilt_x": tiltX, "tilt_y": tiltY, **faces}


CLOSING = 1                  # the fingers slide along the hand frame's y axis (column 1 of its rotation)


def axis_code(a, symA) -> np.ndarray:
    """Code of the gripper's closing axis ``a`` (unit, in X's yaw frame): without sign (half-turn symmetric
    gripper), and folded by X's symmetry about the vertical: a square section (period pi/2) does not tell x
    from y, a round one (period 0) keeps only the horizontal magnitude."""
    a = np.abs(np.asarray(a, float))
    symA = np.asarray(symA, float)
    hx, hy, az = a[..., 0], a[..., 1], a[..., 2]
    square = np.abs(symA - np.pi / 2) < 1e-6
    round_ = symA <= 0
    h = np.hypot(hx, hy)
    c0 = np.where(round_, h, np.where(square, np.maximum(hx, hy), hx))
    c1 = np.where(round_, 0.0, np.where(square, np.minimum(hx, hy), hy))
    return np.stack([c0, c1, az], axis=-1)


def hc_features(sens: np.ndarray, S, *, rotation: bool = True, fr: dict | None = None) -> dict:
    """Hand relative to object A (role X): pinch point, closing axis, opening (the contact points).  ``fr``: the
    view's frames."""
    fr = frames(sens, S, "A") if fr is None else fr
    pE, pA, eA, symA = sens[..., S.ee_pos], sens[..., S.A_pos], sens[..., S.A_ext], sens[..., S.A_sym]
    RA = fr["RA"]
    yawA = np.arctan2(RA[..., 1, 0], RA[..., 0, 0])
    RE = quat_to_mat(sens[..., S.ee_quat])
    width = sens[..., S.finger1] + sens[..., S.finger2]
    d = rotate_into_yaw_frame(pE - pA, yawA)
    axis = rotate_into_yaw_frame(RE[..., :, CLOSING], yawA)
    out = {"p": d / eA, "p_m": d, "axis": axis_code(axis, symA), "width": width / sens[..., S.A_gw], "width_m": width,
           # X on its support (the table; with a table spot as reference, any body under it: ObjWorld.support_spec)
           "c_xt": sens[..., S.A_table] > 0, **hand_faces(sens, S, fr)}
    if rotation:                                     # full hand rotation used to reconstruct configurations
        c, s_ = np.cos(yawA), np.sin(yawA)
        Ry = np.zeros(np.shape(yawA) + (3, 3))
        Ry[..., 0, 0], Ry[..., 0, 1], Ry[..., 1, 0], Ry[..., 1, 1], Ry[..., 2, 2] = c, s_, -s_, c, 1.0
        out["R_m"] = Ry @ RE
    return out


def joint_norm(sens, S, role: str = "A"):
    """Joint value of role A (or B) normalised by its range; 0 for bodies without a joint."""
    q, rng, art = sens[..., getattr(S, f"{role}_q")], sens[..., getattr(S, f"{role}_qrange")], \
        sens[..., getattr(S, f"{role}_art")]
    return np.where(art > 0, (q - rng[..., 0]) / np.maximum(rng[..., 1] - rng[..., 0], 1e-9), 0.0)


def sc_features(sens: np.ndarray, S, role: str = "A") -> dict:
    return {"q": joint_norm(sens, S, role), "art": sens[..., getattr(S, f"{role}_art")] > 0}


# --------------------------------------------------------------- contact faces
FACE_NONE, FACE_ANY = -1, -2                   # no contact; a pattern entry that accepts anything
FACE_NEVER = 6                                 # a pattern entry no face matches (RelationSet.absorb)
FACE_NAMES = ("+x", "-x", "+y", "-y", "+z", "-z")
_ID = np.arange(6)
_R90 = np.array([2, 3, 1, 0, 4, 5])            # a quarter turn about the body's vertical axis: +x -> +y -> -x -> -y
_ROUND = np.array([0, 0, 0, 0, 4, 5])          # a round section: every side face is one face


def face_maps(sym: float) -> list[np.ndarray]:
    """The face permutations of a body's symmetry about its vertical axis (period ``sym``; 0: round)."""
    if sym <= 0:
        return [_ROUND]
    if abs(sym - np.pi / 2) < 1e-6:
        return [_ID, _R90, _R90[_R90], _R90[_R90[_R90]]]
    if abs(sym - np.pi) < 1e-6:
        return [_ID, _R90[_R90]]
    return [_ID]


def face_name(f: int) -> str:
    return {FACE_NONE: "none", FACE_ANY: "any"}.get(int(f), FACE_NAMES[int(f)] if 0 <= f < 6 else "?")


def face_of(d) -> np.ndarray:
    """Face index of directions ``d`` (..., 3) in a body's frame: the dominant signed axis; none for ~0."""
    d = np.asarray(d, float)
    k = np.argmax(np.abs(d), axis=-1)
    v = np.take_along_axis(d, k[..., None], axis=-1)[..., 0]
    return np.where(np.linalg.norm(d, axis=-1) > 0.5, 2 * k + (v < 0), FACE_NONE).astype(np.int64)


# the box's own rotations that put a body axis up: column 2 is the new z, the frame stays right-handed
_UP = np.array([np.eye(3), np.diag([1.0, -1.0, -1.0]),                                  # +z, -z
                [[0, 0, 1], [1, 0, 0], [0, 1, 0]], [[0, 0, -1], [1, 0, 0], [0, -1, 0]],   # +x, -x
                [[0, 1, 0], [0, 0, 1], [1, 0, 0]], [[0, -1, 0], [0, 0, -1], [1, 0, 0]]], float)  # +y, -y


def upright(R, ext, sym, art) -> np.ndarray:
    """A body's upright frame: its rotation R re-labelled by one of its own symmetries so that the body axis
    nearest the world's up is its z.  A box may turn upside down, and lie on a side whose extent equals its
    height (a cube lying on any face is the same cube standing); round bodies, compounds and articulated
    fixtures keep their frame.  Faces are read in it: the contact's direction with respect to gravity stays
    in the faces (on top / beside), the face of the body that makes it does not."""
    ext, sym = np.asarray(ext, float), np.asarray(sym, float)
    box = ((np.abs(sym - np.pi / 2) < 1e-6) | (np.abs(sym - np.pi) < 1e-6)) & ~(np.asarray(art) > 0)
    eq = lambda i: np.abs(ext[..., i] - ext[..., 2]) <= 1e-6 * np.maximum(ext[..., i], ext[..., 2])  # noqa: E731
    up = np.einsum("...j,kj->...k", R[..., 2, :], _UP[:, :, 2])              # world height of each candidate z
    ok = np.stack([np.ones_like(box), box, box & eq(0), box & eq(0), box & eq(1), box & eq(1)], -1)
    k = np.argmax(np.where(ok, up, -np.inf), axis=-1)
    return R @ _UP[k]


def _in_frame(R, d) -> np.ndarray:
    """World directions d (..., 3) in a body's frame (rotation R)."""
    return np.einsum("...ji,...j->...i", R, d)


def _approach(n, found, dist, dn) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(touching, the direction from the first body to the second, distance >= 0): the contact normal while
    touching, else the direction of the nearest points within the distance sensors' cutoff (reversed when the
    bodies interpenetrate without a contact)."""
    touch = np.linalg.norm(n, axis=-1) > 0.5
    near = (dist < DIST_CUTOFF) & (np.linalg.norm(dn, axis=-1) > 0.5)
    d = np.where(touch[..., None], n, np.where(dist[..., None] >= 0, dn, -dn) * near[..., None])
    return touch & found, d, np.where(touch, 0.0, np.clip(dist, 0.0, DIST_CUTOFF))


def hand_faces(sens: np.ndarray, S, fr: dict) -> dict:
    """Contact faces of the hand on X in a pair view (see the module docstring): ``h_face`` (..., 3) the faces of
    X under the left finger, the right finger and the palm; ``h_near`` the faces the parts approach (touching,
    or within the distance sensors' cutoff), at distances ``h_dist`` (0 touching)."""
    g = lambda k: sens[..., getattr(S, k)]  # noqa: E731
    RA = fr["UA"]
    hf, hn, hd = [], [], []
    for pre, flag in (("lf", "lf_A"), ("rf", "rf_A"), ("p", "palm_A")):
        touch, d, dist = _approach(g(f"{pre}n_A"), g(flag) > 0, g(f"{pre}d_A"), g(f"{pre}dn_A"))
        face = face_of(_in_frame(RA, -d))                  # X's outward normal points back at the part
        hf.append(np.where(touch, face, FACE_NONE))
        hn.append(face)
        hd.append(dist)
    return {"h_face": np.stack(hf, -1), "h_near": np.stack(hn, -1), "h_dist": np.stack(hd, -1),
            "symA": g("A_sym"), "symB": g("B_sym")}


def pair_faces(sens: np.ndarray, S, fr: dict) -> dict:
    """Contact faces of X and Y in a pair view: ``c_face`` (..., 2) X's and Y's faces of their contact; ``c_near``
    the faces they approach, at distance ``c_dist`` (0 touching)."""
    g = lambda k: sens[..., getattr(S, k)]  # noqa: E731
    RA, RB = fr["UA"], fr["UB"]
    sign = g("AB_sign")[..., None]
    touch, d, dist = _approach(g("ABn") * sign, g("A_B") > 0, g("ABd"), g("ABdn") * sign)
    fx, fy = face_of(_in_frame(RA, d)), face_of(_in_frame(RB, -d))
    return {"c_face": np.where(touch[..., None], np.stack([fx, fy], -1), FACE_NONE),
            "c_near": np.stack([fx, fy], -1), "c_dist": dist, "symA": g("A_sym"), "symB": g("B_sym")}


def _elements(kind, sym_a, sym_b):
    """The symmetry elements of a pair of bodies: (map of X's faces, map of Y's faces, order of the entries)."""
    my = face_maps(sym_b) if kind == CC else [_ID]
    orders = ([0, 1, 2], [1, 0, 2]) if kind == HC else ([0, 1],)
    return [(a, b, o) for a in face_maps(sym_a) for b in my for o in orders]


def _apply(t, kind, a, b, o) -> np.ndarray:
    """One symmetry element applied to face tuples t (n, k)."""
    t = t.copy()
    maps = [a, a, a] if kind == HC else [a, b]
    for j, m in enumerate(maps):
        t[:, j] = np.where(t[:, j] >= 0, m[np.maximum(t[:, j], 0)], t[:, j])
    return t[:, o]


_IMAGES: list = []            # the last symmetry images computed (_images), with the arrays they were computed from


def _images(faces, kind, sym_a, sym_b) -> list:
    """The symmetry images of face tuples ``faces`` (..., k), the states grouped by their bodies' symmetry periods:
    [(flat indices, [(image (n, k), order of the entries) per symmetry element])].  The last two results are kept
    (by identity of the arrays): the relations read on one feature dict (holds, residuals) share them."""
    for c in _IMAGES:
        if c[0] is faces and c[1] == kind and c[2] is sym_a and c[3] is sym_b:
            return c[4]
    arr = np.asarray(faces, np.int64)
    flat = arr.reshape(-1, arr.shape[-1])
    sa = np.round(np.broadcast_to(np.asarray(sym_a, float), arr.shape[:-1]).reshape(-1), 6)
    sb = np.round(np.broadcast_to(np.asarray(sym_b, float), arr.shape[:-1]).reshape(-1), 6)
    keys = np.stack([sa, sb if kind == CC else np.zeros_like(sb)], -1)
    out = []
    for key in np.unique(keys, axis=0):
        idx = np.flatnonzero((keys == key).all(-1))
        out.append((idx, [(_apply(flat[idx], kind, *e), e[2]) for e in _elements(kind, float(key[0]), float(key[1]))]))
    _IMAGES[:] = [(faces, kind, sym_a, sym_b, out)] + _IMAGES[:1]
    return out


def canonical_faces(faces, kind, sym_a, sym_b) -> np.ndarray:
    """The representative of each face tuple under the symmetries: its smallest image (lexicographic)."""
    faces = np.asarray(faces, np.int64)
    k = faces.shape[-1]
    out = np.empty((int(np.prod(faces.shape[:-1])), k), np.int64)
    for idx, images in _images(faces, kind, sym_a, sym_b):
        im = np.stack([t for t, _ in images])
        code = sum((im[..., j] + 2) * 8 ** (k - 1 - j) for j in range(k))
        out[idx] = im[np.argmin(code, axis=0), np.arange(len(idx))]
    return out.reshape(faces.shape)


def match_faces(faces, pattern, kind, sym_a, sym_b) -> np.ndarray:
    """Whether some symmetry image of each face tuple matches ``pattern`` (any: anything; none: no contact)."""
    pat = np.asarray(pattern, np.int64)
    res = np.zeros(int(np.prod(np.shape(faces)[:-1])), bool)
    for idx, images in _images(faces, kind, sym_a, sym_b):
        for t, _ in images:
            res[idx] |= np.all((pat == FACE_ANY) | (t == pat), axis=-1)
    return res.reshape(np.shape(faces)[:-1])


def approach_residual(faces, near, dist, pattern, kind, sym_a, sym_b) -> np.ndarray:
    """How far the state is from the pattern's contacts, in units of the distance sensors' cutoff: over the
    symmetry images in which every required face is the one approached and no "none" part touches, the
    smallest of the largest distances of the required parts; inf when there is no such image (0: they touch)."""
    shape = np.shape(faces)[:-1]
    k = np.shape(faces)[-1]
    n = int(np.prod(shape))
    dflat = np.asarray(dist, float).reshape(n, -1)
    dflat = np.broadcast_to(dflat, (n, k)) if dflat.shape[1] == 1 else dflat
    pat = np.asarray(pattern, np.int64)
    req = pat >= 0
    res = np.full(n, np.inf)
    for (idx, touch), (_, approach) in zip(_images(faces, kind, sym_a, sym_b), _images(near, kind, sym_a, sym_b)):
        for (tf, order), (nf, _) in zip(touch, approach):
            ok = np.all(~req | (nf == pat), -1) & np.all((pat != FACE_NONE) | (tf == FACE_NONE), -1)
            r = np.where(req, dflat[idx][:, order], 0.0).max(-1) / DIST_CUTOFF if req.any() else np.zeros(len(idx))
            res[idx] = np.where(ok, np.minimum(res[idx], r), res[idx])
    return res.reshape(shape)


# layout of the relational state z (relational_z; 0:3 p_X^Y, 3:5 the yaw code)
Z_PEX, Z_AXIS, Z_OPEN, Z_QX, Z_QY = slice(5, 8), slice(8, 11), 11, 12, 13
ZDIM = 14


def to_metric_shapes(pn, pen, sx, sy):
    """Object-unit relative positions (X relative to Y, the hand relative to X) -> metres, for shapes sx, sy
    (inverse of the features)."""
    ex, ey = sx.ext, sy.ext
    rx = max(ex[0], ex[1])
    return (np.asarray(pn, float) * np.array([ey[0] + rx, ey[1] + rx, ex[2] + ey[2]]),
            np.asarray(pen, float) * ex)


def pair_features(sens: np.ndarray, S) -> tuple[dict, dict, dict, dict]:
    fr = frames(sens, S)
    return (cc_features(sens, S, fr=fr), hc_features(sens, S, rotation=False, fr=fr),
            sc_features(sens, S, "A"), sc_features(sens, S, "B"))


def relational_z(sens: np.ndarray, S, *, features=None) -> np.ndarray:
    """14-D relational state of roles (E, X=A, Y=B), in the bodies' own units:
    [p_X^Y (3), yaw_XY code (2), pinch point p_E^X (3), closing axis code (3), opening, joint X, joint Y]."""
    c, h, x, y = pair_features(sens, S) if features is None else features
    return np.concatenate([c["p"], sym_code(c["yaw"], c["sym"]), h["p"], h["axis"],
                           h["width"][..., None], x["q"][..., None], y["q"][..., None]], axis=-1)


# --------------------------------------------------------------- relations
@dataclass
class Relation:
    name: str                       # r0, r1, ... (no semantics)
    kind: str                       # CC, HC or SC
    faces: tuple = ()               # CC: (X's face, Y's face); HC: (left finger, right finger, palm); FACE_* or 0-5
    members: np.ndarray | None = None   # SC: joint values (M, 1)
    delta: float = 0.0              # SC: k-NN membership radius
    stats: dict = field(default_factory=dict)
    flags: dict = field(default_factory=dict)  # CC: contact flag (CC_FLAGS) -> required value

    def __post_init__(self):
        self.faces = tuple(int(f) for f in self.faces)
        self.flags = {k: bool(v) for k, v in self.flags.items()}
        if self.kind == SC:
            self.members = np.asarray(self.members, float).reshape(-1, 1)
            self._tree = cKDTree(self.members)

    kinds = None                    # (X kind, Y kind) pairs of the learning it comes from (None: any)
    covered = frozenset()           # pairs any merged learning saw (bep.explore.library.load_library)

    def key(self) -> tuple:
        """The relation's definition, independent of its name: kind, faces and required flags (an object-state
        relation: the range of its joint values).  Two readings of the vocabulary with the same key are the same
        relation."""
        if self.kind == SC and self.members is not None and len(self.members):
            lo, hi = np.round(np.quantile(self.members, [0.0, 1.0]), 2).tolist()
            return (self.kind, float(lo), float(hi))
        return (self.kind, *self.faces, *sorted((k, bool(v)) for k, v in self.flags.items()))

    def key_hash(self) -> str:
        """The relation's identity tag, which play and mind records keep for each relation they read: "name#v"
        as the vocabulary reading gave it (bep.babble.events._name: it changes only when the relation's meaning
        does, i.e. it holds on other states), else a short hash of ``key()``."""
        if "tag" in self.stats:
            return str(self.stats["tag"])
        return hashlib.md5(json.dumps(self.key()).encode()).hexdigest()[:8]

    @property
    def carries(self) -> bool:
        """A hand-object relation that persists while the hand moves X (bep.babble.events: the share of the hand's
        moves, from states where it holds, after which it still holds and X changed)."""
        return self.kind == HC and self.stats.get("persistence", 0.0) >= PRIMS["min_persistence"]

    @property
    def n_members(self) -> int:
        return int(self.stats.get("members", 0 if self.members is None else len(self.members)))

    def describe(self) -> str:
        if self.kind == SC:
            return "joint"
        parts = ("X", "Y") if self.kind == CC else ("left", "right", "palm")
        out = ", ".join(f"{p} {face_name(f)}" for p, f in zip(parts, self.faces))
        names = {"c_hx": "hand on X", "c_hy": "hand on Y"}
        return out + "".join(f", {'' if v else 'no '}{names[k]}" for k, v in self.flags.items())

    def _flags_hold(self, f: dict) -> np.ndarray:
        ok = np.ones(np.shape(f["c_face"])[:-1], bool)
        for k, v in self.flags.items():
            ok &= np.asarray(f[k], bool) == v
        return ok

    def applies(self, kx: str, ky: str | None = None) -> bool:
        """Is the relation read on bodies of these kinds?  Yes on kinds its learning saw, and on kinds no
        learning saw (extrapolation); not on kinds another learning owns.  Object-object relations look at
        the pair, the others at X's kind."""
        if not self.kinds:
            return True
        if self.kind == CC and ky is not None:
            return (kx, ky) in self.kinds or (kx, ky) not in self.covered
        return kx in {p[0] for p in self.kinds} or kx not in {p[0] for p in self.covered}

    def holds_f(self, f: dict) -> np.ndarray:
        """Whether the relation holds in features f (cc_features for CC, hc_features for HC, sc_features)."""
        if self.kind == SC:
            art = np.asarray(f["art"], bool)
            d, _ = self._tree.query(np.asarray(f["q"], float).reshape(-1, 1), k=1)
            return art & (d.reshape(art.shape) <= self.delta)
        if self.kind == CC:
            return match_faces(f["c_face"], self.faces, CC, f["symA"], f["symB"]) & self._flags_hold(f)
        return match_faces(f["h_face"], self.faces, HC, f["symA"], f["symB"])

    def residual_f(self, f: dict) -> np.ndarray:
        """How far the state is from the relation (0: holds): object-object and hand-object, the largest
        distance of the required contacts in units of the distance sensors' cutoff while every one approaches
        its face (inf otherwise, bep.world.relations.approach_residual); object-state, the joint value's
        distance to the members beyond the radius."""
        if self.kind == SC:
            d, _ = self._tree.query(np.asarray(f["q"], float).reshape(-1, 1), k=1)
            return np.maximum(d - self.delta, 0.0).reshape(np.shape(f["q"]))
        if self.kind == CC:                    # (its contact flags must hold: no edge to cross otherwise)
            r = approach_residual(f["c_face"], f["c_near"], np.asarray(f["c_dist"])[..., None], self.faces, CC,
                                  f["symA"], f["symB"])
            r = np.where(self._flags_hold(f), r, np.inf)
        else:
            r = approach_residual(f["h_face"], f["h_near"], f["h_dist"], self.faces, HC, f["symA"], f["symB"])
        return np.where(self.holds_f(f), 0.0, r)

    def to_json(self) -> dict:
        return {"name": self.name, "kind": self.kind, "faces": list(self.faces), "flags": self.flags,
                "describe": self.describe(),
                "delta": self.delta, "n_members": self.n_members, "stats": self.stats}


class RelationSet:
    def __init__(self, relations: list[Relation], rest_tilt: float) -> None:
        self.relations = list(relations)
        # tilt of an undisturbed resting object (learned from the probe); beyond it an object counts as knocked
        # over / not settled
        self.rest_tilt = float(rest_tilt)

    def __iter__(self):
        return iter(self.relations)

    def __len__(self):
        return len(self.relations)

    def get(self, name: str) -> Relation:
        return next(r for r in self.relations if r.name == name)

    @property
    def cc(self) -> list[Relation]:
        return [r for r in self.relations if r.kind == CC]

    @property
    def hc(self) -> list[Relation]:
        return [r for r in self.relations if r.kind == HC]

    @property
    def sc(self) -> list[Relation]:
        return [r for r in self.relations if r.kind == SC]

    def bit_names(self) -> list[str]:
        """Bit order of mode masks: object-object r(X,Y), hand-object g(E,X), state s(X), state s(Y)
        (state bits of Y are written "s@Y")."""
        return [r.name for r in self.cc] + [r.name for r in self.hc] + [r.name for r in self.sc] + \
            [f"{r.name}@Y" for r in self.sc]

    def holds_all(self, sens: np.ndarray, S, *, features=None) -> dict[str, np.ndarray]:
        fc, fh, fx, fy = pair_features(sens, S) if features is None else features
        out = {r.name: r.holds_f(fc if r.kind == CC else fh if r.kind == HC else fx) for r in self.relations}
        out.update({f"{r.name}@Y": r.holds_f(fy) for r in self.sc})
        return out

    def mode(self, sens: np.ndarray, S, *, features=None) -> np.ndarray:
        h = self.holds_all(sens, S, features=features)
        m = np.zeros(sens.shape[:-1], dtype=np.int64)
        for b, name in enumerate(self.bit_names()):
            m |= h[name].astype(np.int64) << b
        return m

    def bit(self, name: str) -> int:
        return 1 << self.bit_names().index(name)

    # ------------------------------------------------------------- inclusion (tasks only)
    def refinements(self, name: str) -> list[Relation]:
        """The relations that refine ``name``: of its kind, with its flags, the same faces except one or more parts
        that touch where it requires them not to (it says none, they a face): holding one, the hand or X makes
        the parent's contacts and more (e.g. a grasp with the palm on top refines the grasp with the palm free).
        Faces are compared as learned (absorb's changes aside), in their stored canonical form (canonical_faces)."""
        p = self.get(name)
        if p.kind == SC:
            return []
        pf, pfl = self._learned(p)
        out = []
        for r in self.relations:
            faces, flags = self._learned(r)
            if r.name == name or r.kind != p.kind or flags != pfl or len(faces) != len(pf):
                continue
            extra = [a >= 0 and b == FACE_NONE for a, b in zip(faces, pf)]
            if any(extra) and all(e or a == b or b == FACE_ANY for e, a, b in zip(extra, faces, pf)):
                out.append(r)
        return out

    def _learned(self, r: Relation) -> tuple:
        """(faces, flags) of r as learned, whatever absorb changed."""
        return getattr(self, "_orig", {}).get(r.name, (r.faces, r.flags))

    def absorb(self, parents) -> list[str]:
        """Read every refinement of the ``parents`` as its parent (in place, until the next call; absorb(()) restores
        the learned patterns): a parent's parts that its refinements touch become "any" (the extra contact is
        ignored: it holds, and its residual is read, wherever its own contacts are made), and the refinements never
        hold (their states are the parent's: one mode, one graph instance).  Only bep.brain.solve uses it, within
        one task episode (EXEC['inclusion']); the relation set the primitives share is the one changed, so the
        executor, the native rollout cost (built per call from these patterns), coverage and the graph agree.
        Returns the parents that have refinements."""
        for nm, (faces, flags) in getattr(self, "_orig", {}).items():
            r = self.get(nm)
            r.faces, r.flags = faces, flags
        self._orig = {}
        plan = {nm: self.refinements(nm) for nm in sorted(set(parents))}      # (read on the learned patterns)
        done = []
        for nm, refs in plan.items():
            if not refs:
                continue
            p = self.get(nm)
            self._orig.setdefault(nm, (p.faces, dict(p.flags)))
            pf = self._orig[nm][0]
            touched = {j for r in refs for j, (a, b) in enumerate(zip(self._learned(r)[0], pf))
                       if a >= 0 and b == FACE_NONE}
            p.faces = tuple(FACE_ANY if j in touched else f for j, f in enumerate(p.faces))
            for r in refs:
                self._orig.setdefault(r.name, (r.faces, dict(r.flags)))
                r.faces = (FACE_NEVER,) * len(r.faces)
            done.append(nm)
        return done

    # ------------------------------------------------------------- I/O
    def save(self, path: str | Path) -> None:
        path = Path(path)
        arrays = {f"members_{r.name}": r.members for r in self.relations if r.members is not None}
        np.savez_compressed(path.with_suffix(".npz"), **arrays)
        path.with_suffix(".json").write_text(json.dumps({"rest_tilt": self.rest_tilt,
                                                         "relations": [r.to_json() for r in self.relations]},
                                                        indent=1))

    @staticmethod
    def load(path: str | Path) -> "RelationSet":
        path = Path(path)
        meta = json.loads(path.with_suffix(".json").read_text())
        with np.load(path.with_suffix(".npz")) as arr:
            rels = [Relation(m["name"], m["kind"], tuple(m["faces"]), arr.get(f"members_{m['name']}"), m["delta"],
                             m["stats"], m["flags"]) for m in meta["relations"]]
        return RelationSet(rels, meta["rest_tilt"])
