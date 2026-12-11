"""LiveKit Agents receptionist harness sharing agent/tools.py and job_description.json verbatim.

Run locally in text mode against a Distil inference endpoint (no LiveKit Cloud key needed):
  RECEPTIONIST_BASE_URL=https://inference.distillabs.ai/v1 \
  RECEPTIONIST_API_KEY=<distil-api-key> \
  RECEPTIONIST_MODEL=<endpoint-unique-name> \
  python3 livekit_agent.py console --text
"""

from __future__ import annotations

import copy
import importlib.util
import json
import os
from pathlib import Path

from livekit.agents import Agent, AgentServer, AgentSession, JobContext, RunContext, function_tool
from livekit.plugins import openai
from openai import AsyncOpenAI

ROOT = Path(__file__).resolve().parent
CONTRACT = json.loads((ROOT / "agent" / "job_description.json").read_text(encoding="utf-8"))
PROMPT = CONTRACT["task_description"]
TOOL_SCHEMAS = CONTRACT["tools"]

_SPEC = importlib.util.spec_from_file_location("bistro_tools", ROOT / "agent" / "tools.py")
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


def make_tools(state: dict) -> list:
    """Bind all Distil tool schemas verbatim to one session's live state."""
    bound = []
    for entry in TOOL_SCHEMAS:
        schema = copy.deepcopy(entry["function"])
        fn = getattr(TOOLS_MOD, schema["name"])

        def _make_handler(tool_fn):
            async def _handler(raw_arguments: dict[str, object], context: RunContext) -> str:
                return json.dumps(tool_fn(state, **raw_arguments), ensure_ascii=False)

            return _handler

        bound.append(function_tool(_make_handler(fn), raw_schema=schema))
    return bound


def make_llm(model: str, client: AsyncOpenAI, role: str = "student") -> openai.LLM:
    """Build an OpenAI-compatible LiveKit LLM pointing at a Distil endpoint or teacher."""
    options: dict[str, object] = {
        "temperature": 0.7,
        "max_completion_tokens": 4096,
        "parallel_tool_calls": False,
        "_strict_tool_schema": False,
    }
    if role == "teacher":
        options["reasoning_effort"] = "low"
    elif role == "student":
        options["extra_body"] = {"chat_template_kwargs": {"enable_thinking": False}, "top_k": 20}
        options["top_p"] = 0.8
    else:
        raise ValueError("RECEPTIONIST_MODEL_ROLE must be 'student' or 'teacher'")
    return openai.LLM(model=model, client=client, **options)


server = AgentServer()


@server.rtc_session()
async def entrypoint(ctx: JobContext) -> None:
    """Start a Bistro Verbena session (text console, or voice when STT/TTS are attached)."""
    client = AsyncOpenAI(
        base_url=os.environ["RECEPTIONIST_BASE_URL"],
        api_key=os.environ["RECEPTIONIST_API_KEY"],
    )
    role = os.environ.get("RECEPTIONIST_MODEL_ROLE", "student")
    model = make_llm(os.environ["RECEPTIONIST_MODEL"], client, role=role)
    session = AgentSession(max_tool_steps=8, llm=model)
    agent = Agent(instructions=PROMPT, tools=make_tools(TOOLS_MOD.init_state(DEFAULT_INITIAL_STATE)))
    try:
        await session.start(agent=agent, record=False)
    except BaseException:
        await client.close()
        raise

    async def _close() -> None:
        await client.close()

    ctx.add_shutdown_callback(_close)


if __name__ == "__main__":
    from livekit.agents import cli

    cli.run_app(server)
