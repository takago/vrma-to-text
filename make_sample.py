"""Generate a small animated test skeleton. No downloaded assets required."""

import json
import struct
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from vrma_to_text.features import OFFSETS, PARENT
from vrma_to_text.vrma import BONES


def sample(first=0, last=80):
    nodes = []
    for i, name in enumerate(BONES):
        node = {"name": name, "translation": OFFSETS[i].tolist() if i else [0, 0.97, 0]}
        children = [k for k, parent in enumerate(PARENT) if parent == i]
        if children:
            node["children"] = children
        nodes.append(node)
    data = bytearray()
    views, accessors, channels, samplers = [], [], [], []

    def track(v, kind):
        raw = np.asarray(v, "<f4").tobytes()
        views.append({"buffer": 0, "byteOffset": len(data), "byteLength": len(raw)})
        data.extend(raw)
        accessors.append(
            {
                "bufferView": len(views) - 1,
                "componentType": 5126,
                "count": len(v),
                "type": kind,
            }
        )
        return len(accessors) - 1

    t = np.arange(first, last + 1) / 20
    clock = track(t - t[0], "SCALAR")
    accessors[clock].update(min=[0], max=[(last - first) / 20])
    raised = np.clip(np.minimum(t, 4 - t) * 1.6, 0, 1)
    for bone, angle in [
        ("leftUpperArm", np.full_like(t, -82)),
        ("rightUpperArm", 82 - 56 * raised),
        ("rightLowerArm", (-114 + 29 * np.sin(2 * np.pi * 1.6 * t)) * raised),
    ]:
        q = Rotation.from_euler("z", angle[:, None], degrees=True).as_quat()
        channels.append(
            {
                "sampler": len(samplers),
                "target": {"node": BONES.index(bone), "path": "rotation"},
            }
        )
        samplers.append(
            {"input": clock, "output": track(q, "VEC4"), "interpolation": "LINEAR"}
        )
    ext = "VRMC_vrm_animation"
    human = {name: {"node": i} for i, name in enumerate(BONES)}
    doc = {
        "asset": {"version": "2.0"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": nodes,
        "extensionsUsed": [ext],
        "extensions": {ext: {"specVersion": "1.0", "humanoid": {"humanBones": human}}},
        "buffers": [{"byteLength": len(data)}],
        "bufferViews": views,
        "accessors": accessors,
        "animations": [{"channels": channels, "samplers": samplers}],
    }
    body = json.dumps(doc).encode()
    body += b" " * (-len(body) % 4)
    return (
        struct.pack(
            "<4sIIII", b"glTF", 2, 28 + len(body) + len(data), len(body), 0x4E4F534A
        )
        + body
        + struct.pack("<I4s", len(data), b"BIN\0")
        + data
    )


if __name__ == "__main__":
    with Path("wave.vrma").open("xb") as f:
        f.write(sample())
