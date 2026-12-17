"""Approximate HumanML3D features from normalized, Y-up, +Z-facing VRMA."""

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation

from .vrma import read_motion

PARENT = [-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19]
# A fixed adult T-pose in metres. Animation files need not carry avatar geometry.
OFFSETS = np.array(
    [
        [0, 0, 0],
        [0.058, -0.085, -0.01],
        [-0.058, -0.085, -0.01],
        [0, 0.123, -0.03],
        [0, -0.41, 0],
        [0, -0.41, 0],
        [0, 0.135, 0.035],
        [0, -0.42, 0],
        [0, -0.42, 0],
        [0, 0.055, 0.015],
        [0, -0.055, 0.12],
        [0, -0.055, 0.12],
        [0, 0.215, 0.005],
        [0.075, 0.116, 0],
        [-0.075, 0.116, 0],
        [0, 0.08, 0.06],
        [0.125, 0, 0],
        [-0.125, 0, 0],
        [0.275, 0, 0],
        [-0.275, 0, 0],
        [0.255, 0, 0],
        [-0.255, 0, 0],
    ]
)
# Signed cardinal axes in the target skeleton (1=x, 2=y, 3=z).
AXES = [0, 1, -1, 2, -2, -2, 2, -2, -2, 2, 3, 3, 2, 1, -1, 3, -2, -2, -2, -2, -2, -2]


def positions(root, local):
    p = np.empty((len(root), 22, 3))
    p[:, 0] = root * 0.97
    world = local.copy()
    for j in range(1, 22):
        k = PARENT[j]
        p[:, j] = p[:, k] + world[:, k] @ OFFSETS[j]
        world[:, j] = world[:, k] @ local[:, j]
    return p


def _yaw(angle):
    if np.ndim(angle) == 0:
        return Rotation.from_euler("y", float(angle)).as_matrix()
    return Rotation.from_euler("y", np.asarray(angle)[..., None]).as_matrix()


def _align(axis, target):
    """Shortest rotation, including a deterministic antiparallel fallback."""
    a = np.eye(3)[abs(axis) - 1] * np.sign(axis)
    b = target / np.linalg.norm(target, axis=1, keepdims=True)
    q = np.column_stack((np.cross(a, b), 1 + b @ a))
    q[np.linalg.norm(q, axis=1) < 1e-8] = np.r_[np.eye(3)[abs(axis) % 3], 0]
    return Rotation.from_quat(q).as_matrix()


def _local6(p, heading):
    # The two collar chains start with the heading, as do hips and spine.
    absolute = [heading]
    parts = []
    for j in range(1, 22):
        k = PARENT[j]
        bone = _align(AXES[j], p[:, j] - p[:, k])
        parent = heading if k == 9 and j in (13, 14) else absolute[k]
        rel = parent.transpose(0, 2, 1) @ bone
        parts.append(rel.transpose(0, 2, 1)[:, :2].reshape(len(p), 6))
        absolute.append(bone)
    return np.concatenate(parts, axis=1)


def features(p):
    p = p.copy()
    p[:, :, 1] -= p[:, :, 1].min()
    p -= p[0, 0] * [1, 0, 1]
    across = p[:, 2] - p[:, 1] + p[:, 17] - p[:, 16]
    front = np.cross([0, 1, 0], across)
    initial = -np.arctan2(front[0, 0], front[0, 2])
    orient = _yaw(initial)
    p = p @ orient.T
    f = gaussian_filter1d(front @ orient.T, 20, axis=0, mode="nearest")
    angle = -np.unwrap(np.arctan2(f[:, 0], f[:, 2]))
    angle[0] = 0
    heading = _yaw(angle)
    delta = np.diff(p, axis=0)
    speed = (heading[1:] @ delta[:, 0, :, None])[:, :, 0]
    root = np.column_stack((np.diff(angle) / 2, speed[:, [0, 2]], p[:-1, 0, 1]))
    centered = p - p[:, 0:1] * [1, 0, 1]
    xyz = centered @ heading.transpose(0, 2, 1)
    vel = delta @ heading[:-1].transpose(0, 2, 1)
    contact = np.sum(delta[:, [7, 10, 8, 11]] ** 2, axis=2) < 0.002
    n = len(delta)
    return np.concatenate(
        (
            root,
            xyz[:-1, 1:].reshape(n, 63),
            _local6(p, heading)[:-1],
            vel.reshape(n, 66),
            contact,
        ),
        axis=1,
    ).astype(np.float32)


def convert(path):
    x = (
        np.load(path, allow_pickle=False)
        if path.suffix.lower() == ".npy"
        else features(positions(*read_motion(path)))
    )
    if (
        not isinstance(x, np.ndarray)
        or x.ndim != 2
        or x.shape[1] != 263
        or not 1 <= len(x) <= 12000
        or x.dtype.kind not in "fiu"
        or not np.isfinite(x).all()
    ):
        raise ValueError("expected 1..12000 finite rows of 263 features")
    return x


def from_live_positions(p):
    """Adapt body positions in a 0.9m rest-hip scale to the existing fixed model skeleton."""
    p=np.asarray(p,dtype=float)
    if p.ndim!=3 or p.shape[1:]!=(22,3) or not np.isfinite(p).all():raise ValueError('Invalid live positions')
    out=np.empty_like(p);out[:,0]=p[:,0]*(.97/.9)
    for j in range(1,22):
        parent=PARENT[j];v=p[:,j]-p[:,parent];length=np.linalg.norm(v,axis=1,keepdims=True)
        if np.any(length<1e-6):raise ValueError('Degenerate live bone')
        out[:,j]=out[:,parent]+v/length*np.linalg.norm(OFFSETS[j])
    return out
