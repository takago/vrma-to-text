"""OpenAI-compatible Chat Completions client for a user-selected VRMA."""

import argparse
import json
import os
from pathlib import Path

import requests

TOOL = {
    "type": "function",
    "function": {
        "name": "describe_motion",
        "description": "Analyze the selected VRMA clip and return its motion in English. No path is needed.",
        "parameters": {
            "type": "object",
            "properties": {},
            "additionalProperties": False,
        },
    },
}


def headers(key):
    return {"Authorization": "Bearer " + key} if key else {}


def analyze(path, base, detailed=False):
    if (
        path.suffix.lower() != ".vrma"
        or not path.is_file()
        or path.stat().st_size > 16 * 1024**2
    ):
        raise ValueError("Expected a .vrma file of at most 16 MiB")
    with path.open("rb") as source:
        response = requests.post(
            base.rstrip("/") + "/v1/motions/describe",
            files={"file": ("motion.vrma", source, "application/octet-stream")},
            data={"detailed": str(detailed).lower()},
            headers=headers(os.getenv("VRMA_TO_TEXT_API_KEY", "").strip()),
            timeout=(10, 600),
            allow_redirects=False,
        )
    if response.status_code == 409:
        raise ValueError("Requested mode not loaded. Start server with --mode both")
    response.raise_for_status()
    return response.json()


def chat(path, question, model, llm_url, motion_url, detailed=False):
    messages = [
        {
            "role": "system",
            "content": "Call describe_motion for the selected clip. Answer in Japanese using only the tool result. The caption is an estimate. Avoid unsupported details.",
        },
        {"role": "user", "content": question},
    ]

    def complete(**extra):
        response = requests.post(
            llm_url.rstrip("/") + "/chat/completions",
            headers=headers(os.getenv("OPENAI_API_KEY", "")),
            json={"model": model, "messages": messages, "stream": False, **extra},
            timeout=(10, 180),
            allow_redirects=False,
        )
        response.raise_for_status()
        return response.json()["choices"][0]["message"]

    first = complete(tools=[TOOL], tool_choice="auto")
    calls = first.get("tool_calls") or []
    if len(calls) != 1:
        raise ValueError(
            "Expected one tool call. Check model tool support and chat template."
        )
    call = calls[0]
    fn = call["function"]
    if (
        call["type"] != "function"
        or fn["name"] != "describe_motion"
        or json.loads(fn["arguments"]) != {}
    ):
        raise ValueError("Unexpected tool call")
    messages.append(
        {"role": "assistant", "content": first.get("content"), "tool_calls": calls}
    )
    result = analyze(path, motion_url, detailed)
    summary = {k: result[k] for k in ("mode", "duration", "text")}
    summary["truncated"] = any(s["truncated"] for s in result["segments"])
    messages.append(
        {"role": "tool", "tool_call_id": call["id"], "content": json.dumps(summary)}
    )
    final = complete()
    if not final.get("content"):
        raise ValueError("No final answer from the LLM")
    return final["content"]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", type=Path)
    p.add_argument(
        "question",
        nargs="?",
        default="describe_motionを使って，この動作を日本語で説明してください．",
    )
    p.add_argument("--model", default=os.getenv("OPENAI_MODEL"))
    p.add_argument(
        "--base-url", default=os.getenv("OPENAI_BASE_URL", "http://127.0.0.1:28765/v1")
    )
    p.add_argument(
        "--motion-url", default=os.getenv("VRMA_TO_TEXT_URL", "http://127.0.0.1:28002")
    )
    p.add_argument("--detailed", action="store_true")
    a = p.parse_args()
    if not a.model:
        p.error("Set OPENAI_MODEL or --model")
    try:
        print(chat(a.input, a.question, a.model, a.base_url, a.motion_url, a.detailed))
    except (OSError, ValueError, KeyError, IndexError, TypeError) as e:
        p.exit(1, f"LLM client: {e}\n")


if __name__ == "__main__":
    main()
