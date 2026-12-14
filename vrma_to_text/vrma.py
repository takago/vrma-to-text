"""Read embedded glTF animation tracks on a normalized VRMA humanoid."""

import json
import struct

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

BONES = [
    "hips",
    "leftUpperLeg",
    "rightUpperLeg",
    "spine",
    "leftLowerLeg",
    "rightLowerLeg",
    "chest",
    "leftFoot",
    "rightFoot",
    "upperChest",
    "leftToes",
    "rightToes",
    "neck",
    "leftShoulder",
    "rightShoulder",
    "head",
    "leftUpperArm",
    "rightUpperArm",
    "leftLowerArm",
    "rightLowerArm",
    "leftHand",
    "rightHand",
]


def _glb(path):
    if path.stat().st_size > 128 * 1024**2:
        raise ValueError("GLB exceeds 128 MiB")
    data = path.read_bytes()
    if len(data) < 20 or struct.unpack_from("<4sII", data) != (b"glTF", 2, len(data)):
        raise ValueError("expected binary VRMA (glTF 2)")
    chunks = {}
    offset = 12
    while offset < len(data):
        size, kind = struct.unpack_from("<I4s", data, offset)
        offset += 8
        if offset + size > len(data) or kind in chunks:
            raise ValueError("invalid GLB chunk")
        chunks[kind] = data[offset : offset + size]
        offset += size
    return json.loads(chunks[b"JSON"]), chunks[b"BIN\0"]


def _item(seq, i):
    if not isinstance(i, int) or isinstance(i, bool) or not 0 <= i < len(seq):
        raise ValueError("invalid glTF index")
    return seq[i]


def _values(doc, buf, index, kind):
    a = _item(doc["accessors"], index)
    v = _item(doc["bufferViews"], a["bufferView"])
    if (
        a["type"] != kind
        or a["componentType"] != 5126
        or "sparse" in a
        or v["buffer"] != 0
        or "uri" in doc["buffers"][0]
    ):
        raise ValueError(f"expected embedded non-sparse float {kind}")
    width = {"SCALAR": 1, "VEC3": 3, "VEC4": 4}[kind]
    n, stride = a["count"], v.get("byteStride", width * 4)
    base, start = v.get("byteOffset", 0), a.get("byteOffset", 0)
    if (
        min(base, start) < 0
        or not 1 <= n <= 1000000
        or stride < width * 4
        or start + (n - 1) * stride + width * 4 > v["byteLength"]
        or base + v["byteLength"] > len(buf)
    ):
        raise ValueError("invalid glTF buffer bounds")
    x = np.ndarray((n, width), "<f4", buf, base + start, (stride, 4)).astype(float)
    if not np.isfinite(x).all():
        raise ValueError("non-finite keyframe")
    return x


def _sample(t, values, mode, grid, rotation):
    x = grid.clip(t[0], t[-1])
    if mode not in ("LINEAR", "STEP", "CUBICSPLINE"):
        raise ValueError(f"unsupported interpolation {mode}")
    cubic = mode == "CUBICSPLINE"
    if len(values) != len(t) * (3 if cubic else 1):
        raise ValueError("keyframe count mismatch")
    if len(t) == 1:
        return np.repeat(values[[int(cubic)]], len(x), axis=0)
    if mode == "STEP":
        return values[np.searchsorted(t, x, side="right") - 1]
    if not cubic and rotation:
        return Slerp(t, Rotation.from_quat(values))(x).as_quat()
    i = (np.searchsorted(t, x, side="right") - 1).clip(0, len(t) - 2)
    dt = (t[i + 1] - t[i])[:, None]
    u = (x - t[i])[:, None] / dt
    if not cubic:
        return values[i] * (1 - u) + values[i + 1] * u
    incoming, y, outgoing = values.reshape(len(t), 3, -1).transpose(1, 0, 2)
    w = u * u * (3 - 2 * u)
    return (
        y[i] * (1 - w)
        + y[i + 1] * w
        + dt * u * (1 - u) * ((1 - u) * outgoing[i] - u * incoming[i + 1])
    )


def read_motion(path, max_seconds=600):
    doc, buf = _glb(path)
    bones = doc["extensions"]["VRMC_vrm_animation"]["humanoid"]["humanBones"]
    nodes = doc["nodes"]
    lookup = {bones[b]["node"]: b for b in BONES if b in bones}
    hip = _item(nodes, bones["hips"]["node"])
    rest = np.asarray(hip.get("translation", [0, 0, 0]), float)
    if rest.shape != (3,) or not np.isfinite(rest).all():
        raise ValueError("invalid hips rest position")
    for idx in lookup:
        node = _item(nodes, idx)
        if "matrix" in node or not np.allclose(
            node.get("rotation", [0, 0, 0, 1]), [0, 0, 0, 1]
        ):
            raise ValueError("only normalized T-pose nodes are supported")
    anim = doc["animations"][0]
    tracks = {}
    for ch in anim["channels"]:
        target = ch["target"]
        bone, prop = lookup.get(target.get("node")), target["path"]
        if not bone or not (
            prop == "rotation" or (bone, prop) == ("hips", "translation")
        ):
            continue
        if (bone, prop) in tracks:
            raise ValueError("duplicate animation channel")
        s = _item(anim["samplers"], ch["sampler"])
        t = _values(doc, buf, s["input"], "SCALAR").ravel()
        if t[0] < 0 or np.any(np.diff(t) <= 0):
            raise ValueError("expected increasing key times")
        tracks[bone, prop] = t, s
    end = max((t[-1] for t, _ in tracks.values()), default=0)
    if not 0.05 - 1e-7 <= end <= max_seconds:
        raise ValueError(f"expected body motion of 0.05 to {max_seconds} seconds")
    grid = np.arange(round(end * 20) + 1) / 20
    root = np.tile(rest, (len(grid), 1))
    matrices = np.tile(np.eye(3), (len(grid), len(BONES), 1, 1))
    for (name, prop), (t, s) in tracks.items():
        rot = prop == "rotation"
        v = _values(doc, buf, s["output"], "VEC4" if rot else "VEC3")
        y = _sample(t, v, s.get("interpolation", "LINEAR"), grid, rot)
        if rot:
            matrices[:, BONES.index(name)] = Rotation.from_quat(y).as_matrix()
        else:
            root = y
    return root / (rest[1] if rest[1] > 0.1 else 1.0), matrices
