"""Deterministic tests for the Bistro Verbena local web chat server."""

from __future__ import annotations

import argparse
from http.server import ThreadingHTTPServer
import json
import os
import threading
import types
import unittest
from unittest import mock
import urllib.error
import urllib.request

import web_app


class _FakeStream:
    def __init__(self, events):
        self._events = events

    def __enter__(self):
        return iter(self._events)

    def __exit__(self, *exc):
        return False


def _chunk(*, content=None, tool_calls=None, finish_reason=None, model="fake-model"):
    delta = types.SimpleNamespace(content=content, tool_calls=tool_calls)
    choice = types.SimpleNamespace(delta=delta, finish_reason=finish_reason)
    return types.SimpleNamespace(model=model, choices=[choice], metadata={})


def _tool_delta(index, call_id, name, arguments):
    fn = types.SimpleNamespace(name=name, arguments=arguments)
    return types.SimpleNamespace(index=index, id=call_id, function=fn)


class _FakeModel:
    def __init__(self, rounds):
        self.model = "fake-model"
        self.role = "student"
        self.slm_id = "slm-test-1234"
        self.response_model = "fake-model"
        self.refuse_fallback = True
        self._rounds = list(rounds)
        self.seen_messages = []

    def stream(self, messages, *, allow_tools):
        self.seen_messages.append((list(messages), allow_tools))
        return _FakeStream(self._rounds.pop(0))


class _FakeLiveKitRunner:
    def __init__(self, store):
        self.model = "fake-livekit-model"
        self.role = "student"
        self.slm_id = "slm-lk-1234"
        self.backend = "livekit"
        self._store = store
        self.seen_inputs = []
        self.reset_calls = 0

    def run_turn(self, user_text):
        self.seen_inputs.append(user_text)
        result, tool_ms, state = self._store.execute("lookup_reservation", {"guest_name": "Alex Rivera"})
        return [
            {
                "type": "tool",
                "name": "lookup_reservation",
                "arguments": {"guest_name": "Alex Rivera"},
                "result": result,
                "tool_ms": tool_ms,
                "state": state,
            },
            {"type": "token", "text": "Found VB-1042 for Alex Rivera."},
            {"type": "done", "first_token_ms": 120.0, "total_ms": 150.0, "finish_reason": "stop", "state": state},
        ]

    def reset(self):
        self.reset_calls += 1
        return self._store.reset()


class WebAppTests(unittest.TestCase):
    def _start(self, model):
        store = web_app.ReservationStore()
        server = ThreadingHTTPServer(("127.0.0.1", 0), web_app.handler_for(store, model))
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(server.shutdown)
        self.addCleanup(server.server_close)
        return f"http://127.0.0.1:{server.server_port}", store

    def test_status_and_html_served(self):
        base, _ = self._start(_FakeModel([]))
        html = urllib.request.urlopen(f"{base}/").read().decode("utf-8")
        self.assertIn("Bistro Verbena", html)
        status = json.loads(urllib.request.urlopen(f"{base}/api/status").read())
        self.assertEqual(status["model"], "fake-model")
        self.assertEqual(len(status["tools"]), 4)
        self.assertIn("VB-1042", status["state"]["reservations"])

    def test_chat_executes_tool_updates_state_and_resets(self):
        rounds = [
            [
                _chunk(
                    tool_calls=[
                        _tool_delta(
                            0,
                            "call_1",
                            "create_reservation",
                            json.dumps(
                                {
                                    "guest_name": "Samira Patel",
                                    "phone": "555-0199",
                                    "date": "2026-05-16",
                                    "time": "19:30",
                                    "party_size": 4,
                                    "notes": "peanut allergy",
                                }
                            ),
                        )
                    ],
                    finish_reason="tool_calls",
                )
            ],
            [
                _chunk(content="You're all set for 4 on Saturday at 19:30. ", finish_reason=None),
                _chunk(content="We noted the peanut allergy.", finish_reason="stop"),
            ],
        ]
        model = _FakeModel(rounds)
        base, store = self._start(model)
        req = urllib.request.Request(
            f"{base}/api/chat",
            data=json.dumps({"messages": [{"role": "user", "content": "Yes, book it!"}]}).encode(),
            headers={"Content-Type": "application/json", "Origin": base},
            method="POST",
        )
        lines = [json.loads(line) for line in urllib.request.urlopen(req).read().decode().splitlines()]
        types_seen = [ev["type"] for ev in lines]
        self.assertEqual(types_seen, ["tool", "token", "token", "done"])
        self.assertEqual(lines[0]["name"], "create_reservation")
        self.assertEqual(lines[0]["result"]["guest_name"], "Samira Patel")
        self.assertEqual(len(store.snapshot()["reservations"]), 3)

        reset_req = urllib.request.Request(f"{base}/api/reset", data=b"", headers={"Origin": base}, method="POST")
        reset_data = json.loads(urllib.request.urlopen(reset_req).read())
        self.assertEqual(len(reset_data["state"]["reservations"]), 2)

    def test_rejects_foreign_origin(self):
        base, _ = self._start(_FakeModel([]))
        req = urllib.request.Request(
            f"{base}/api/chat",
            data=json.dumps({"messages": [{"role": "user", "content": "hi"}]}).encode(),
            headers={"Content-Type": "application/json", "Origin": "http://evil.example"},
            method="POST",
        )
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            urllib.request.urlopen(req)
        self.assertEqual(ctx.exception.code, 403)

    def test_accepts_localhost_host_and_origin(self):
        base, _ = self._start(_FakeModel([]))
        port = base.rsplit(":", 1)[1]
        localhost_base = f"http://localhost:{port}"
        ok_req = urllib.request.Request(
            f"{base}/api/reset",
            data=b"",
            headers={"Host": f"localhost:{port}", "Origin": localhost_base},
            method="POST",
        )
        ok_data = json.loads(urllib.request.urlopen(ok_req).read())
        self.assertEqual(len(ok_data["state"]["reservations"]), 2)

        bad_req = urllib.request.Request(
            f"{base}/api/reset",
            data=b"",
            headers={"Host": f"localhost:{port}", "Origin": "http://evil.example"},
            method="POST",
        )
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            urllib.request.urlopen(bad_req)
        self.assertEqual(ctx.exception.code, 403)

    def test_livekit_runner_status_chat_and_reset(self):
        store = web_app.ReservationStore()
        runner = _FakeLiveKitRunner(store)
        server = ThreadingHTTPServer(("127.0.0.1", 0), web_app.handler_for(store, runner))
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(server.shutdown)
        self.addCleanup(server.server_close)
        base = f"http://127.0.0.1:{server.server_port}"

        status = json.loads(urllib.request.urlopen(f"{base}/api/status").read())
        self.assertEqual(status["backend"], "livekit")

        req = urllib.request.Request(
            f"{base}/api/chat",
            data=json.dumps({"messages": [{"role": "user", "content": "Lookup Alex"}]}).encode(),
            headers={"Content-Type": "application/json", "Origin": base},
            method="POST",
        )
        events = [json.loads(line) for line in urllib.request.urlopen(req).read().decode().splitlines()]
        self.assertEqual([ev["type"] for ev in events], ["tool", "token", "done"])
        self.assertEqual(events[0]["result"]["reservations"][0]["confirmation_id"], "VB-1042")
        self.assertEqual(runner.seen_inputs, ["Lookup Alex"])

        reset_req = urllib.request.Request(f"{base}/api/reset", data=b"", headers={"Origin": base}, method="POST")
        urllib.request.urlopen(reset_req).read()
        self.assertEqual(runner.reset_calls, 1)

    def test_resolve_config_backend_auto_and_explicit(self):
        env = {"RECEPTIONIST_MODEL": "verbena-endpoint"}
        ns = lambda backend=None: argparse.Namespace(config=None, model=None, role=None, backend=backend)
        with mock.patch.dict(os.environ, env, clear=True):
            with mock.patch("importlib.util.find_spec", return_value=object()):
                self.assertEqual(web_app.resolve_config(ns())["backend"], "livekit")
                self.assertEqual(web_app.resolve_config(ns("openai"))["backend"], "openai")
            with mock.patch("importlib.util.find_spec", return_value=None):
                self.assertEqual(web_app.resolve_config(ns())["backend"], "openai")
                self.assertEqual(web_app.resolve_config(ns("livekit"))["backend"], "livekit")


if __name__ == "__main__":
    unittest.main()
