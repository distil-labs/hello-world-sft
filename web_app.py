"""Bistro Verbena local web chat UI: stdlib tools.py + streamed Distil/OpenAI replies.

Shares agent/job_description.json and agent/tools.py verbatim with Distil rollouts
and livekit_agent.py. Supports either:
  1. A Distil SLM connection JSON with model_client.py (same format as laptop_app.py),
  2. A direct OpenAI-compatible JSON (base_url, model, api_key_file, role), or
  3. Environment variables RECEPTIONIST_BASE_URL, RECEPTIONIST_API_KEY (or
     RECEPTIONIST_API_KEY_FILE), RECEPTIONIST_MODEL, RECEPTIONIST_MODEL_ROLE.
"""

from __future__ import annotations

import argparse
import copy
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import importlib.util
import json
import os
from pathlib import Path
import threading
import time

ROOT = Path(__file__).resolve().parent
CONTRACT = json.loads((ROOT / "agent" / "job_description.json").read_text(encoding="utf-8"))
PROMPT = CONTRACT["task_description"]
TOOL_SCHEMAS = CONTRACT["tools"]
ALLOWED_TOOLS = {entry["function"]["name"] for entry in TOOL_SCHEMAS}

_SPEC = importlib.util.spec_from_file_location("bistro_web_tools", ROOT / "agent" / "tools.py")
assert _SPEC and _SPEC.loader
TOOLS_MOD = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(TOOLS_MOD)

DEFAULT_INITIAL_STATE = {
    "capacity_per_slot": 16,
    "reservations": {
        "VB-1042": {
            "confirmation_id": "VB-1042",
            "guest_name": "Alex Rivera",
            "phone": "555-0142",
            "date": "2026-05-16",
            "time": "19:00",
            "party_size": 2,
            "notes": "",
            "status": "confirmed",
        },
        "VB-1088": {
            "confirmation_id": "VB-1088",
            "guest_name": "Maya Chen",
            "phone": "555-0188",
            "date": "2026-05-15",
            "time": "18:30",
            "party_size": 3,
            "notes": "",
            "status": "confirmed",
        },
    },
}


def model_messages(history: list[dict]) -> list[dict]:
    """Validate browser history and prepend the server-owned Bistro Verbena prompt."""
    if not isinstance(history, list) or not history:
        raise ValueError("A conversation is required")
    for item in history:
        if (
            not isinstance(item, dict)
            or item.get("role") not in ("user", "assistant")
            or not isinstance(item.get("content"), str)
        ):
            raise ValueError("Conversation must contain user/assistant text messages")
    if history[-1]["role"] != "user" or not history[-1]["content"].strip():
        raise ValueError("The latest message must be a nonempty message")
    messages = [{"role": "system", "content": PROMPT}]
    messages.extend({"role": item["role"], "content": item["content"]} for item in history)
    return messages


def load_api_key(config: dict) -> str:
    """Resolve an API key from api_key_file or api_key without logging secrets."""
    if config.get("api_key_file"):
        raw = Path(config["api_key_file"]).expanduser().read_text(encoding="utf-8").strip()
        if raw.startswith("{"):
            return str(json.loads(raw)["secret"])
        return raw
    if config.get("api_key"):
        return str(config["api_key"])
    raise ValueError("Provide api_key_file or api_key in config/env")


class ChatModel:
    """Stream completions via a downloaded Distil model_client.py or direct OpenAI client."""

    def __init__(self, config: dict):
        from openai import OpenAI

        key = load_api_key(config)
        self.model = str(config["model"])
        self.slm_id = config.get("slm_id")
        self.role = str(config.get("role") or ("student" if config.get("model_client") else "teacher"))
        self.max_tokens = int(config.get("max_tokens", 4096))
        self.response_model = config.get("response_model")
        self.refuse_fallback = bool(config.get("refuse_fallback", bool(config.get("model_client"))))
        self.module = None
        self.adapter = None

        if config.get("model_client"):
            spec = importlib.util.spec_from_file_location("distil_model_client", config["model_client"])
            assert spec and spec.loader
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            self.module = module
            self.adapter = module.DistilLabsLLM(self.model, config["base_url"], key)
            self.client = self.adapter.client
            if self.response_model is None:
                self.response_model = self.model
        else:
            self.client = OpenAI(base_url=config["base_url"], api_key=key)

    def stream(self, messages: list[dict], *, allow_tools: bool):
        """Stream one assistant turn with Bistro Verbena's 4 tool schemas."""
        if self.module is not None:
            response_kwargs = (
                {"response_format": self.module.RESPONSE_FORMAT}
                if getattr(self.module, "RESPONSE_FORMAT", None)
                else {}
            )
            tools = getattr(self.module, "TOOLS", None) or TOOL_SCHEMAS
            return self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                stream=True,
                tools=tools,
                tool_choice="auto" if allow_tools else "none",
                parallel_tool_calls=False,
                max_tokens=self.max_tokens,
                **self.module.SAMPLING,
                **response_kwargs,
                extra_body={
                    "chat_template_kwargs": {"enable_thinking": False},
                    **self.module.EXTRA_SAMPLING,
                },
            )

        kwargs: dict[str, object] = {
            "model": self.model,
            "messages": messages,
            "stream": True,
            "tools": TOOL_SCHEMAS,
            "tool_choice": "auto" if allow_tools else "none",
            "parallel_tool_calls": False,
            "temperature": 0.7,
            "max_tokens": self.max_tokens,
        }
        if self.role == "teacher":
            kwargs["reasoning_effort"] = "low"
        elif self.role == "student":
            kwargs["top_p"] = 0.8
            kwargs["extra_body"] = {
                "chat_template_kwargs": {"enable_thinking": False},
                "top_k": 20,
            }
        return self.client.chat.completions.create(**kwargs)

    def close(self) -> None:
        self.client.close()


class LiveKitChatRunner:
    """Run real LiveKit Agents 1.9.1 sessions backed by a Distil or OpenAI model."""

    def __init__(self, config: dict, store: "ReservationStore"):
        import asyncio
        import livekit_agent as lk_harness
        from livekit.agents import Agent, AgentSession
        from openai import AsyncOpenAI

        self._asyncio = asyncio
        self._lk_harness = lk_harness
        self._Agent = Agent
        self._AgentSession = AgentSession
        self._AsyncOpenAI = AsyncOpenAI

        self._config = dict(config)
        self._store = store
        self.model = str(config["model"])
        self.role = str(config.get("role") or "student")
        self.slm_id = config.get("slm_id")
        self.backend = "livekit"
        self._lock = threading.Lock()
        self._client = None
        self._session = None

        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self._run_loop, daemon=True)
        self._thread.start()
        self._submit(self._init_client_and_session(store._state))

    def _run_loop(self) -> None:
        self._asyncio.set_event_loop(self._loop)
        self._loop.run_forever()

    def _submit(self, coro):
        return self._asyncio.run_coroutine_threadsafe(coro, self._loop).result(timeout=200)

    async def _init_client_and_session(self, state: dict) -> None:
        key = load_api_key(self._config)
        self._client = self._AsyncOpenAI(base_url=self._config["base_url"], api_key=key)
        await self._start_session(state)

    async def _start_session(self, state: dict) -> None:
        llm = self._lk_harness.make_llm(self.model, self._client, role=self.role)
        session = self._AgentSession(llm=llm, max_tool_steps=8)
        agent = self._Agent(instructions=self._lk_harness.PROMPT, tools=self._lk_harness.make_tools(state))
        await session.start(agent=agent, record=False)
        self._session = session

    async def _close_session(self) -> None:
        if self._session is not None:
            await self._session.aclose()
            self._session = None

    @staticmethod
    def _parse_json(raw) -> dict:
        if isinstance(raw, dict):
            return raw
        if isinstance(raw, str) and raw.strip():
            try:
                parsed = json.loads(raw)
                return parsed if isinstance(parsed, dict) else {"value": parsed}
            except json.JSONDecodeError:
                return {"raw": raw}
        return {}

    def run_turn(self, user_text: str) -> list[dict]:
        """Run one user turn through LiveKit AgentSession and return NDJSON events."""
        with self._lock:
            started = time.perf_counter()

            async def _exec():
                return await self._asyncio.wait_for(self._session.run(user_input=user_text), timeout=180)

            res = self._submit(_exec())
            events: list[dict] = []
            pending_calls: dict[str, dict] = {}
            first_token_ms = None

            for ev in res.events:
                item = ev.item.model_dump(mode="json") if hasattr(ev.item, "model_dump") else dict(ev.item)
                if ev.type == "function_call":
                    call_id = str(item.get("call_id") or "")
                    pending_calls[call_id] = {
                        "name": str(item.get("name") or ""),
                        "arguments": self._parse_json(item.get("arguments")),
                        "created_at": item.get("created_at"),
                    }
                elif ev.type == "function_call_output":
                    call_id = str(item.get("call_id") or "")
                    call = pending_calls.pop(call_id, None) or {}
                    call_ts = call.get("created_at")
                    out_ts = item.get("created_at")
                    if isinstance(call_ts, (int, float)) and isinstance(out_ts, (int, float)):
                        tool_ms = round(max(0.0, (out_ts - call_ts) * 1000), 2)
                    else:
                        tool_ms = 0.0
                    events.append(
                        {
                            "type": "tool",
                            "name": str(call.get("name") or item.get("name") or ""),
                            "arguments": call.get("arguments") or {},
                            "result": self._parse_json(item.get("output")),
                            "tool_ms": tool_ms,
                            "state": self._store.snapshot(),
                        }
                    )
                elif ev.type == "message" and item.get("role") == "assistant":
                    metrics = item.get("metrics") or {}
                    ttft = metrics.get("llm_node_ttft") if isinstance(metrics, dict) else None
                    if first_token_ms is None and isinstance(ttft, (int, float)):
                        first_token_ms = round(float(ttft) * 1000, 1)
                    raw_content = item.get("content") or ""
                    if isinstance(raw_content, list):
                        text = "".join(str(part) for part in raw_content)
                    else:
                        text = str(raw_content)
                    if text:
                        events.append({"type": "token", "text": text})

            events.append(
                {
                    "type": "done",
                    "first_token_ms": first_token_ms,
                    "total_ms": round((time.perf_counter() - started) * 1000, 1),
                    "finish_reason": "stop",
                    "state": self._store.snapshot(),
                }
            )
            return events

    def reset(self) -> dict:
        with self._lock:
            self._submit(self._close_session())
            state = self._store.reset()
            self._submit(self._start_session(self._store._state))
            return state

    def close(self) -> None:
        async def _shutdown() -> None:
            await self._close_session()
            if self._client is not None:
                await self._client.close()
                self._client = None

        with self._lock:
            try:
                self._submit(_shutdown())
            finally:
                self._loop.call_soon_threadsafe(self._loop.stop)
                self._thread.join(timeout=5)


class ReservationStore:
    """Thread-safe wrapper around Bistro Verbena's stdlib tools.py dialogue state."""

    def __init__(self, initial_state: dict | None = None):
        self._initial = copy.deepcopy(initial_state if initial_state is not None else DEFAULT_INITIAL_STATE)
        self._lock = threading.Lock()
        self._state = TOOLS_MOD.init_state(self._initial)

    def snapshot(self) -> dict:
        with self._lock:
            return copy.deepcopy(self._state)

    def reset(self) -> dict:
        with self._lock:
            self._state = TOOLS_MOD.init_state(self._initial)
            return copy.deepcopy(self._state)

    def execute(self, name: str, arguments: dict) -> tuple[dict, float, dict]:
        if name not in ALLOWED_TOOLS:
            raise ValueError(f"Unknown tool: {name}")
        if not isinstance(arguments, dict):
            raise ValueError("Tool arguments must be a JSON object")
        fn = getattr(TOOLS_MOD, name)
        with self._lock:
            started = time.perf_counter()
            try:
                result = fn(self._state, **arguments)
            except TypeError as exc:
                result = {"error": f"Invalid arguments: {exc}"}
            elapsed_ms = round((time.perf_counter() - started) * 1000, 2)
            return result, elapsed_ms, copy.deepcopy(self._state)


def handler_for(store: ReservationStore, model, *, max_tool_rounds: int = 6):
    """Create loopback-only HTTP handlers keeping credentials server-side."""

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            """Avoid writing conversation text to access logs."""

        def _check_origin(self) -> bool:
            port = self.server.server_port
            allowed_hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}
            host = self.headers.get("Host")
            if host not in allowed_hosts:
                return False
            origin = self.headers.get("Origin")
            return origin in (None, f"http://{host}")

        def _send_bytes(self, body: bytes, content_type: str, status: int = 200) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/":
                body = (ROOT / "web" / "index.html").read_bytes()
                self._send_bytes(body, "text/html; charset=utf-8")
            elif self.path == "/api/status":
                payload = {
                    "model": model.model,
                    "role": getattr(model, "role", "student"),
                    "slm_id": getattr(model, "slm_id", None),
                    "backend": getattr(model, "backend", "openai"),
                    "tools": [entry["function"]["name"] for entry in TOOL_SCHEMAS],
                    "state": store.snapshot(),
                }
                self._send_bytes(json.dumps(payload).encode(), "application/json")
            else:
                self.send_error(404)

        def do_POST(self):
            if not self._check_origin():
                self.send_error(403)
                return

            if self.path == "/api/reset":
                state = model.reset() if hasattr(model, "reset") else store.reset()
                self._send_bytes(json.dumps({"state": state}).encode(), "application/json")
                return

            if self.path != "/api/chat":
                self.send_error(404)
                return

            try:
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size <= 1_000_000:
                    raise ValueError("Conversation is empty or too large")
                history = json.loads(self.rfile.read(size))["messages"]
                messages = model_messages(history)
            except (ValueError, KeyError, TypeError):
                self.send_error(400, "Invalid conversation")
                return

            self.send_response(200)
            self.send_header("Content-Type", "application/x-ndjson")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()

            try:
                if hasattr(model, "run_turn"):
                    for ev in model.run_turn(history[-1]["content"]):
                        self.emit(ev)
                    return

                started = time.perf_counter()
                first_token_ms = None
                finish_reason = None
                for round_number in range(max_tool_rounds):
                    calls: dict[int, dict] = {}
                    text = ""
                    allow_tools = round_number < max_tool_rounds - 1
                    with model.stream(messages, allow_tools=allow_tools) as stream:
                        for event in stream:
                            expected_model = getattr(model, "response_model", None)
                            if expected_model and getattr(event, "model", None) and event.model != expected_model:
                                raise ValueError("Unexpected model identity")
                            if (
                                getattr(model, "refuse_fallback", False)
                                and (getattr(event, "metadata", None) or {}).get("source") == "fallback"
                            ):
                                raise ValueError("Fallback response refused")
                            if not event.choices:
                                continue
                            choice = event.choices[0]
                            for delta in choice.delta.tool_calls or []:
                                call = calls.setdefault(
                                    delta.index,
                                    {
                                        "id": "",
                                        "type": "function",
                                        "function": {"name": "", "arguments": ""},
                                    },
                                )
                                if delta.id:
                                    call["id"] = delta.id
                                if delta.function:
                                    call["function"]["name"] += delta.function.name or ""
                                    call["function"]["arguments"] += delta.function.arguments or ""
                            if choice.delta.content:
                                text += choice.delta.content
                                if first_token_ms is None:
                                    first_token_ms = round((time.perf_counter() - started) * 1000, 1)
                                self.emit({"type": "token", "text": choice.delta.content})
                            if choice.finish_reason:
                                finish_reason = choice.finish_reason

                    if not calls:
                        break

                    ordered_calls = [calls[idx] for idx in sorted(calls)]
                    for idx, call in enumerate(ordered_calls):
                        if not call["id"]:
                            call["id"] = f"call_{round_number}_{idx}"
                    messages.append(
                        {
                            "role": "assistant",
                            "content": text or None,
                            "tool_calls": ordered_calls,
                        }
                    )
                    for call in ordered_calls:
                        name = call["function"]["name"]
                        raw_args = call["function"]["arguments"] or "{}"
                        arguments = json.loads(raw_args)
                        result, tool_ms, new_state = store.execute(name, arguments)
                        self.emit(
                            {
                                "type": "tool",
                                "name": name,
                                "arguments": arguments,
                                "result": result,
                                "tool_ms": tool_ms,
                                "state": new_state,
                            }
                        )
                        messages.append(
                            {
                                "role": "tool",
                                "tool_call_id": call["id"],
                                "content": json.dumps(result, ensure_ascii=False),
                            }
                        )

                self.emit(
                    {
                        "type": "done",
                        "first_token_ms": first_token_ms,
                        "total_ms": round((time.perf_counter() - started) * 1000, 1),
                        "finish_reason": finish_reason,
                        "state": store.snapshot(),
                    }
                )
            except (BrokenPipeError, ConnectionResetError):
                return
            except Exception as error:
                self.emit({"type": "error", "message": f"Request failed ({type(error).__name__})."})

        def emit(self, event: dict) -> None:
            self.wfile.write((json.dumps(event, ensure_ascii=False) + "\n").encode("utf-8"))
            self.wfile.flush()

    return Handler


def _default_backend() -> str:
    """Use the stateful LiveKit runner automatically when livekit-agents is installed."""
    if importlib.util.find_spec("livekit") is not None and importlib.util.find_spec("livekit.agents") is not None:
        return "livekit"
    return "openai"


def resolve_config(args: argparse.Namespace) -> dict:
    """Build runtime model config from --config JSON and/or environment variables."""
    if args.config:
        config = json.loads(args.config.expanduser().read_text(encoding="utf-8"))
    else:
        config = {
            "base_url": os.environ.get("RECEPTIONIST_BASE_URL", "https://inference.distillabs.ai/v1"),
            "model": os.environ["RECEPTIONIST_MODEL"],
            "role": os.environ.get("RECEPTIONIST_MODEL_ROLE", "student"),
        }
        if os.environ.get("RECEPTIONIST_API_KEY_FILE"):
            config["api_key_file"] = os.environ["RECEPTIONIST_API_KEY_FILE"]
        elif os.environ.get("RECEPTIONIST_API_KEY"):
            config["api_key"] = os.environ["RECEPTIONIST_API_KEY"]
        if os.environ.get("RECEPTIONIST_MODEL_CLIENT"):
            config["model_client"] = os.environ["RECEPTIONIST_MODEL_CLIENT"]
        if os.environ.get("RECEPTIONIST_SLM_ID"):
            config["slm_id"] = os.environ["RECEPTIONIST_SLM_ID"]
    if args.model:
        config["model"] = args.model
    if args.role:
        config["role"] = args.role
    if args.backend:
        config["backend"] = args.backend
    elif "backend" not in config:
        config["backend"] = os.environ.get("RECEPTIONIST_BACKEND", "auto")
    if config["backend"] == "auto":
        config["backend"] = _default_backend()
    return config


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, help="Private connection JSON file")
    parser.add_argument("--model", help="Override endpoint or model name")
    parser.add_argument("--role", choices=("student", "teacher"), help="Override sampling profile")
    parser.add_argument(
        "--backend",
        choices=("auto", "livekit", "openai"),
        help="Runtime backend: auto (LiveKit if installed, else OpenAI), livekit, or openai (default: auto)",
    )
    parser.add_argument("--port", default=8766, type=int, help="Loopback port (default: 8766)")
    args = parser.parse_args()

    config = resolve_config(args)
    store = ReservationStore()
    model = LiveKitChatRunner(config, store) if config["backend"] == "livekit" else ChatModel(config)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), handler_for(store, model))
    print(
        f"Bistro Verbena UI: http://127.0.0.1:{server.server_port} "
        f"(model={model.model}, role={model.role}, backend={getattr(model, 'backend', 'openai')})",
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        model.close()


if __name__ == "__main__":
    main()
