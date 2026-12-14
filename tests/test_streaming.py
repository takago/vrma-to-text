import asyncio
import json

import numpy as np
import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from make_sample import sample
from vrma_to_text import server
from vrma_to_text.streaming import Live, Windows, decode

SSE = "/v1/motions/stream"
WS = "/v1/motions/realtime"
AUTH = {"Authorization": "Bearer test"}


@pytest.fixture
def client(monkeypatch):
    class Engine:
        device = "cpu"

        def __init__(self, *args):
            pass

        def run(self, x):
            return [{"text": str(len(x)), "truncated": False}]

    monkeypatch.setattr(server, "Captioner", Engine)
    with TestClient(server.create_app(key="test")) as c:
        yield c


def test_sse(client):
    r = client.post(
        SSE,
        files={"file": ("wave.vrma", sample())},
        headers=AUTH,
        data={"window": 2, "hop": 1.5},
    )
    assert r.headers["content-type"].startswith("text/event-stream")
    lines = [s[6:] for s in r.text.splitlines() if s]
    assert lines.pop() == "[DONE]"
    rows = list(map(json.loads, lines))
    assert [(r["start"], r["end"], r["text"]) for r in rows] == [
        (0, 1.5, "30"),
        (1, 3, "40"),
        (2, 4, "40"),
    ]


def test_validation(client):
    files = {"file": ("wave.vrma", sample())}
    assert client.post(SSE, files=files).status_code == 401
    for data in ({"window": 1}, {"hop": 0}, {"hop": 0.21}, {"window": 10}):
        assert client.post(SSE, files=files, headers=AUTH, data=data).status_code == 422
    assert (
        client.post(SSE, files=files, headers=AUTH, data={"detailed": True}).status_code
        == 409
    )
    assert (
        client.post(SSE, files={"file": ("x.vrma", b"bad")}, headers=AUTH).status_code
        == 422
    )


def test_boundary():
    w = Windows(4, 2)
    result = []
    for a, b in [(0, 17), (17, 53), (53, 80)]:
        result.extend(w.append(decode(sample(a, b), 10)))
    assert [t for t, p in result] == [40, 80]
    np.testing.assert_allclose(result[-1][1], decode(sample(), 10), atol=1e-6)
    assert list(w.finish()) == []


def test_ws(client):
    with client.websocket_connect(WS + "?policy=all", headers=AUTH) as ws:
        assert ws.receive_json()["type"] == "ready"
        ws.send_bytes(sample(0, 40))
        assert ws.receive_json()["text"] == "40"
        ws.send_bytes(sample(40, 65))
        ws.send_json({"type": "end"})
        assert ws.receive_json()["text"] == "65"
        assert ws.receive_json() == dict(type="done", duration=3.25, skipped=0)


def test_ws_errors(client):
    with pytest.raises(WebSocketDisconnect):
        with client.websocket_connect(WS):
            pass
    with client.websocket_connect(WS, headers=AUTH) as ws:
        ws.receive_json()
        ws.send_bytes(b"bad")
        assert ws.receive_json()["type"] == "error"


def test_latest():
    async def test():
        live = Live(None, Windows(4, 2), "latest", 0)
        for i in range(4):
            await live.enqueue(i)
        assert live.skipped == 3 and await live.queue.get() == 3

    asyncio.run(test())


def test_sliding():
    w = Windows(4, 2)
    poses = np.arange(203)
    rows = list(w.append(poses)) + list(w.finish())
    assert [(int(p[0]), t) for t, p in rows] == [
        (0, 40),
        (0, 80),
        (40, 120),
        (80, 160),
        (120, 200),
        (122, 202),
    ]


def test_capacity(client):
    from contextlib import ExitStack

    with ExitStack() as stack:
        sessions = []
        for i in range(4):
            ws = stack.enter_context(client.websocket_connect(WS, headers=AUTH))
            sessions.append(ws)
            assert ws.receive_json()["type"] == "ready"
        assert (
            client.post(
                SSE, headers=AUTH, files={"file": ("a.vrma", sample())}
            ).status_code
            == 429
        )
        assert client.get("/health", headers=AUTH).status_code == 200
        for session in sessions:
            session.send_json({"type": "end"})
            assert session.receive_json()["type"] == "done"
            assert session.receive()["code"] == 1000
    assert (
        client.post(SSE, headers=AUTH, files={"file": ("a.vrma", sample())}).status_code
        == 200
    )


def test_all_and_latest(client):
    for policy in ("all", "latest"):
        with client.websocket_connect(
            WS + "?hop=1&policy=" + policy, headers=AUTH
        ) as ws:
            ws.receive_json()
            ws.send_bytes(sample())
            ws.send_json({"type": "end"})
            ends = []
            while (msg := ws.receive_json())["type"] == "caption":
                ends.append(msg["end"])
            assert msg["type"] == "done"
            assert ends[-1] == 4
            assert len(ends) + msg["skipped"] == 4
            if policy == "all":
                assert ends == [1, 2, 3, 4]
            else:
                assert msg["skipped"] > 0


def test_long_file_and_short_tail(client):
    files = {"file": ("long.vrma", sample(0, 1250))}
    assert (
        client.post("/v1/motions/describe", files=files, headers=AUTH).status_code
        == 422
    )
    response = client.post(SSE, files=files, headers=AUTH)
    rows = [
        json.loads(line[6:])
        for line in response.text.splitlines()
        if line.startswith("data: {")
    ]
    assert len(rows) == 32
    assert rows[-1]["end"] == 62.5 and rows[-1]["start"] == 58.5
    with client.websocket_connect(WS, headers=AUTH) as ws:
        ws.receive_json()
        ws.send_bytes(files["file"][1])
        assert ws.receive_json()["type"] == "error"
