"""Run from the private Compose network after both services are healthy."""

import io
import json

import requests


def check():
    with requests.Session() as client:
        client.trust_env = False
        generate = "http://text-to-vrma:8787"
        recognize = "http://vrma-to-text:28002"
        for base in (generate, recognize):
            health = client.get(base + "/health", timeout=10)
            health.raise_for_status()
            if health.json()["status"] != "ok":
                raise RuntimeError(f"Not ready: {base}")
            print("Ready", base, flush=True)
        modes = health.json()["models"]
        response = client.post(
            generate + "/v1/motions",
            json={
                "engine": "ardy",
                "format": "vrma",
                "prompt": "Wave the right hand",
                "planner": "none",
                "use_jev": False,
                "duration": 4,
                "steps": 4,
                "seed": 42,
                "stream": False,
            },
            timeout=(10, 600),
        )
        response.raise_for_status()
        if not response.content.startswith(b"glTF"):
            raise RuntimeError("Expected a binary VRMA from ARDY")
        print("Generated", len(response.content), "bytes", flush=True)
        with client.post(
            recognize + "/v1/motions/stream",
            files={"file": ("motion.vrma", io.BytesIO(response.content))},
            data={"detailed": "m2t" not in modes},
            stream=True,
            timeout=(10, 600),
        ) as result:
            result.raise_for_status()
            count = 0
            for line in result.iter_lines(chunk_size=1):
                if not line.startswith(b"data: "):
                    continue
                if line == b"data: [DONE]":
                    if count:
                        print("OK", count, "captions")
                        return
                    break
                row = json.loads(line[6:])
                if row.get("type") != "caption" or not row.get("text"):
                    raise RuntimeError(row)
                print(row["start"], row["end"], row["text"], flush=True)
                count += 1
        raise RuntimeError("Incomplete recognition stream")


if __name__ == "__main__":
    check()
