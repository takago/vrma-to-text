import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from vrma_to_text import llm, server

WAVE = Path(__file__).resolve().parents[1] / "wave.vrma"


@pytest.fixture
def api(monkeypatch):
    calls = []

    class Dummy:
        def __init__(self, models, detailed, device):
            self.device = "cpu"
            calls.append(detailed)

        def run(self, x):
            return [
                {
                    "start": 0,
                    "end": len(x) / 20,
                    "text": "wave",
                    "truncated": False,
                    "tokens": [123],
                }
            ]

    monkeypatch.setattr(server, "Captioner", Dummy)
    with TestClient(server.create_app(key="key")) as client:
        yield client
    assert calls == [False]


def test_auth(api):
    assert api.get("/health").status_code == 401
    assert api.get("/health", headers={"Authorization": "Bearer key"}).json()[
        "models"
    ] == ["m2t"]


def test_api(api):
    api.headers.update({"Authorization": "Bearer key"})
    url = "/v1/motions/describe"
    files = {"file": ("sample.vrma", WAVE.read_bytes())}
    for _ in range(2):
        r = api.post(url, files=files)
        assert r.status_code == 200
        assert r.json()["duration"] == 4 and "tokens" not in r.text
    assert api.post(url, data={"detailed": "true"}, files=files).status_code == 409
    assert api.post(url, files={"file": ("x.vrma", b"bad")}).status_code == 422
    assert api.post(url, files={"file": ("x.npy", b"bad")}).status_code == 415
    assert (
        api.post(
            url, headers={"Content-Length": str(server.MAX_REQUEST + 1)}
        ).status_code
        == 413
    )


def test_chat(api, monkeypatch):
    monkeypatch.setenv("VRMA_TO_TEXT_API_KEY", "key")
    monkeypatch.setenv("OPENAI_API_KEY", "llm-key")

    def post(url, headers, **kw):
        if url == "http://motion/v1/motions/describe":
            assert headers["Authorization"] == "Bearer key"
            return api.post(
                "/v1/motions/describe",
                headers=headers,
                files=kw["files"],
                data=kw["data"],
            )
        assert url == "http://llm/v1/chat/completions"
        assert headers["Authorization"] == "Bearer llm-key"
        req = kw["json"]
        if "tools" in req:
            assert req["tools"] == [llm.TOOL]
            answer = {
                "tool_calls": [
                    {
                        "id": "abc",
                        "type": "function",
                        "function": {"name": "describe_motion", "arguments": "{}"},
                    }
                ]
            }
        else:
            msg = req["messages"][-1]
            assert msg["role"] == "tool" and msg["tool_call_id"] == "abc"
            assert json.loads(msg["content"])["text"] == "wave"
            answer = {"content": "手を振っています．"}
        return SimpleNamespace(
            status_code=200,
            raise_for_status=lambda: None,
            json=lambda: {"choices": [{"message": answer}]},
        )

    monkeypatch.setattr(llm.requests, "post", post)
    assert (
        llm.chat(WAVE, "動作は？", "model", "http://llm/v1", "http://motion")
        == "手を振っています．"
    )


def test_reject_file_argument(monkeypatch):
    calls = [
        {
            "type": "function",
            "function": {
                "name": "describe_motion",
                "arguments": '{"path":"other.vrma"}',
            },
        }
    ]
    monkeypatch.setattr(
        llm.requests,
        "post",
        lambda *a, **k: SimpleNamespace(
            raise_for_status=lambda: None,
            json=lambda: {"choices": [{"message": {"tool_calls": calls}}]},
        ),
    )
    with pytest.raises(ValueError, match="Unexpected tool"):
        llm.chat(WAVE, "動作は？", "model", "http://llm/v1", "http://motion")


def test_internal_mode(monkeypatch):
    from starlette.websockets import WebSocketDisconnect

    monkeypatch.setattr(
        server, "Captioner", lambda *args: SimpleNamespace(device="cpu")
    )
    with pytest.raises(ValueError):
        server.create_app(internal=True, key="conflict")
    with TestClient(
        server.create_app(internal=True), base_url="http://vrma-to-text:28002"
    ) as c:
        assert c.get("/health").status_code == 200
        assert (
            c.get("/health", headers={"Origin": "http://localhost"}).status_code == 403
        )
        assert c.get("/health", headers={"Host": "external.example"}).status_code == 403
        with pytest.raises(WebSocketDisconnect):
            with c.websocket_connect("ws://external.example/v1/motions/realtime"):
                pass
        with c.websocket_connect("ws://vrma-to-text:28002/v1/motions/realtime") as ws:
            assert ws.receive_json()["type"] == "ready"
            ws.send_json({"type": "end"})
            assert ws.receive_json()["type"] == "done"
            assert ws.receive()["code"] == 1000


def test_direct_positions(api):
    from vrma_to_text.features import positions
    from vrma_to_text.vrma import read_motion
    p=positions(*read_motion(WAVE))
    r=api.post('/v1/motions/describe-poses',json={'positions':p.tolist()},headers={'Authorization':'Bearer key'})
    assert r.status_code==200 and r.json()['text']=='wave'
    assert api.post('/v1/motions/describe-poses',json={'positions':[]},headers={'Authorization':'Bearer key'}).status_code==422
