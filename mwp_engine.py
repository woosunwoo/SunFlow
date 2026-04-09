#!/usr/bin/env python3
"""
mwp_engine.py — Model Workspace Protocol Engine  v1.0
======================================================

Drives multi-step LLM agent pipelines entirely from directory structure.
Zero hardcoded task logic — all behaviour is declared through files.

Expected workspace layout
─────────────────────────
  workspace/
  ├── mwp_engine.py
  ├── .env                       # DEFAULT_MODEL, API keys, MAX_TOOL_ROUNDS
  ├── _memory/                   # Global context injected into EVERY step
  │   └── *.md / *.txt
  ├── _state/                    # Auto-created; accumulates step outputs
  ├── 01_step_name/
  │   ├── instructions.md        # System prompt   (required)
  │   ├── model.txt              # Override model  (optional)
  │   ├── mcp_servers.json       # MCP servers     (optional)
  │   └── *.md / *.txt           # Local context   (optional)
  └── 02_next_step/
      └── ...

MCP servers are started fresh for each step, then cleanly shut down.
State from every step is saved to _state/ and re-injected into all
subsequent steps, giving agents a full transcript of prior work.
"""

import asyncio
import json
import os
import sys
from contextlib import AsyncExitStack
from datetime import datetime
from pathlib import Path
from typing import Any

import litellm
from dotenv import load_dotenv
from mcp import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client

# ── Bootstrap ──────────────────────────────────────────────────────────────────

WORKSPACE = Path(__file__).parent
MEMORY_DIR = WORKSPACE / "_memory"
STATE_DIR = WORKSPACE / "_state"

load_dotenv(WORKSPACE / ".env")

DEFAULT_MODEL: str = os.getenv("DEFAULT_MODEL", "gpt-4o-mini")
MAX_TOOL_ROUNDS: int = int(os.getenv("MAX_TOOL_ROUNDS", "10"))

litellm.set_verbose = os.getenv("LITELLM_VERBOSE", "false").lower() == "true"

# ── File helpers ───────────────────────────────────────────────────────────────

def read_text_files(
    directory: Path,
    skip: frozenset[str] = frozenset(),
) -> dict[str, str]:
    """Return {filename: content} for every .md / .txt file in directory."""
    if not directory.exists():
        return {}
    return {
        f.name: f.read_text(encoding="utf-8")
        for f in sorted(directory.iterdir())
        if f.is_file() and f.suffix in (".md", ".txt") and f.name not in skip
    }


def fmt_section(title: str, files: dict[str, str]) -> str:
    """Render a dict of files as a titled markdown section."""
    if not files:
        return ""
    body = "\n\n".join(
        f"### {name}\n{content.strip()}" for name, content in files.items()
    )
    return f"## {title}\n\n{body}"


# ── Memory & state ─────────────────────────────────────────────────────────────

def load_memory() -> str:
    return fmt_section("Global Memory", read_text_files(MEMORY_DIR))


def load_state() -> str:
    return fmt_section(
        "Prior Step Outputs (Transcript)", read_text_files(STATE_DIR)
    )


def save_state(step_name: str, content: str) -> None:
    STATE_DIR.mkdir(exist_ok=True)
    ts = datetime.now().strftime("%Y%m%dT%H%M%S")
    path = STATE_DIR / f"{step_name}_{ts}.md"
    path.write_text(content, encoding="utf-8")
    print(f"  → state saved: {path.name}")


# ── Step discovery ─────────────────────────────────────────────────────────────

def discover_steps() -> list[Path]:
    """
    Collect subdirectories whose names begin with NN_ (two digits + underscore).
    Returns them sorted by name so execution order matches folder numbering.
    """
    return sorted(
        d
        for d in WORKSPACE.iterdir()
        if d.is_dir() and len(d.name) > 2 and d.name[:2].isdigit() and d.name[2] == "_"
    )


# ── MCP server management ──────────────────────────────────────────────────────

def _mcp_tool_to_openai(tool: Any) -> dict:
    """Convert an MCP Tool descriptor into an OpenAI function-calling schema."""
    schema = tool.inputSchema or {"type": "object", "properties": {}}
    return {
        "type": "function",
        "function": {
            "name": tool.name,
            "description": (tool.description or "").strip(),
            "parameters": schema,
        },
    }


class StepMCP:
    """
    Async context manager that starts all MCP servers listed in
    mcp_servers.json, collects their tools, and tears them down on exit.

    Usage:
        async with StepMCP({"sqlite": {"command": "uvx", "args": [...]}}) as mcp:
            tools = mcp.tools          # OpenAI-format list
            result = await mcp.call("query_db", {"sql": "SELECT ..."})
    """

    def __init__(self, servers: dict[str, dict]) -> None:
        self._servers = servers          # {name: {command, args, env}}
        self._stack = AsyncExitStack()
        self.tools: list[dict] = []      # OpenAI-format tool specs
        self._dispatch: dict[str, ClientSession] = {}  # tool_name → session

    async def __aenter__(self) -> "StepMCP":
        await self._stack.__aenter__()
        for name, cfg in self._servers.items():
            merged_env = {**os.environ, **(cfg.get("env") or {})}
            params = StdioServerParameters(
                command=cfg["command"],
                args=cfg.get("args", []),
                env=merged_env,
            )
            # Each server needs its own stdio transport + session
            read, write = await self._stack.enter_async_context(
                stdio_client(params)
            )
            session: ClientSession = await self._stack.enter_async_context(
                ClientSession(read, write)
            )
            await session.initialize()

            result = await session.list_tools()
            registered = []
            for t in result.tools:
                self.tools.append(_mcp_tool_to_openai(t))
                self._dispatch[t.name] = session
                registered.append(t.name)

            print(f"  [mcp:{name}] registered {len(registered)} tool(s): {registered}")

        return self

    async def call(self, tool_name: str, arguments: dict) -> str:
        session = self._dispatch.get(tool_name)
        if session is None:
            return f"Error: tool '{tool_name}' is not registered for this step."
        try:
            result = await session.call_tool(tool_name, arguments)
            parts: list[str] = []
            for block in result.content:
                parts.append(block.text if hasattr(block, "text") else json.dumps(block))
            return "\n".join(parts)
        except Exception as exc:
            return f"Tool execution error: {exc}"

    async def __aexit__(self, *args: Any) -> None:
        await self._stack.__aexit__(*args)


# ── LLM agent loop ─────────────────────────────────────────────────────────────

def _serialise_message(msg: Any) -> dict:
    """
    Convert a litellm response message into a plain dict that can be appended
    to the messages list for the next round.  Handles tool_calls correctly.
    """
    d: dict[str, Any] = {"role": msg.role, "content": msg.content or None}
    if msg.tool_calls:
        d["tool_calls"] = [
            {
                "id": tc.id,
                "type": "function",
                "function": {
                    "name": tc.function.name,
                    "arguments": tc.function.arguments,
                },
            }
            for tc in msg.tool_calls
        ]
    return d


async def run_agent(
    *,
    model: str,
    system: str,
    user: str,
    mcp: StepMCP | None,
) -> str:
    """
    Drive a single LLM step with a tool-call loop.

    The loop continues until the model returns a response with no tool_calls
    (meaning it has produced its final answer) or MAX_TOOL_ROUNDS is hit.
    """
    messages: list[dict] = [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]
    tools = mcp.tools if (mcp and mcp.tools) else None

    for rnd in range(1, MAX_TOOL_ROUNDS + 1):
        kwargs: dict[str, Any] = {"model": model, "messages": messages}
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"

        print(f"  [llm] {model}  (round {rnd}/{MAX_TOOL_ROUNDS})")
        response = await asyncio.to_thread(litellm.completion, **kwargs)
        assistant_msg = response.choices[0].message

        # ── No tool calls → model is done ─────────────────────────────────
        if not assistant_msg.tool_calls:
            return assistant_msg.content or ""

        # ── Append assistant turn with its tool-call requests ──────────────
        messages.append(_serialise_message(assistant_msg))

        # ── Execute every tool call, append results ────────────────────────
        for tc in assistant_msg.tool_calls:
            fn_name = tc.function.name
            fn_args = json.loads(tc.function.arguments or "{}")
            arg_preview = json.dumps(fn_args)[:140]
            print(f"  [→tool] {fn_name}  args: {arg_preview}")

            result_text = await mcp.call(fn_name, fn_args)

            result_preview = result_text[:240].replace("\n", " ")
            print(f"  [←tool] {result_preview}")

            messages.append({
                "role": "tool",
                "tool_call_id": tc.id,
                "content": result_text,
            })

    return "⚠  Agent reached MAX_TOOL_ROUNDS without producing a final answer."


# ── Step runner ────────────────────────────────────────────────────────────────

async def run_step(step_dir: Path) -> str:
    name = step_dir.name
    print(f"\n{'─' * 62}")
    print(f"  STEP › {name}")
    print(f"{'─' * 62}")

    # ── Model ──────────────────────────────────────────────────────────────
    model_file = step_dir / "model.txt"
    model = model_file.read_text().strip() if model_file.exists() else DEFAULT_MODEL
    print(f"  model : {model}")

    # ── System prompt (required) ───────────────────────────────────────────
    inst_file = step_dir / "instructions.md"
    if not inst_file.exists():
        print("  [skip] instructions.md not found — skipping step.")
        return ""
    system_prompt = inst_file.read_text(encoding="utf-8").strip()

    # ── Local context files (anything else .md/.txt in the step folder) ────
    local_files = read_text_files(step_dir, skip=frozenset({"instructions.md"}))

    # ── Build user message ─────────────────────────────────────────────────
    # Order: global memory → transcript of prior steps → local step context
    sections = [
        s for s in [
            load_memory(),
            load_state(),
            fmt_section("Local Step Context", local_files),
        ]
        if s
    ]
    user_msg = "\n\n---\n\n".join(sections) if sections else "Begin."

    # ── Load MCP server config ─────────────────────────────────────────────
    mcp_file = step_dir / "mcp_servers.json"
    servers: dict[str, dict] = {}
    if mcp_file.exists():
        raw = json.loads(mcp_file.read_text(encoding="utf-8"))
        # Accept both {"mcp_servers": {...}} and flat {"name": {...}}
        servers = raw.get("mcp_servers", raw)

    # ── Run ────────────────────────────────────────────────────────────────
    if servers:
        async with StepMCP(servers) as mcp_ctx:
            output = await run_agent(
                model=model, system=system_prompt, user=user_msg, mcp=mcp_ctx
            )
    else:
        output = await run_agent(
            model=model, system=system_prompt, user=user_msg, mcp=None
        )

    # ── Persist output to _state/ ──────────────────────────────────────────
    save_state(name, output)
    preview = output[:600] + ("…" if len(output) > 600 else "")
    print(f"\n  [output]\n{preview}\n")
    return output


# ── Entry point ────────────────────────────────────────────────────────────────

async def main() -> None:
    print("=" * 62)
    print("  Model Workspace Protocol Engine")
    print(f"  workspace : {WORKSPACE}")
    print(f"  model     : {DEFAULT_MODEL}")
    print(f"  max rounds: {MAX_TOOL_ROUNDS}")
    print("=" * 62)

    MEMORY_DIR.mkdir(exist_ok=True)
    STATE_DIR.mkdir(exist_ok=True)

    steps = discover_steps()
    if not steps:
        print("\nNo step folders found.  Create directories named  01_name, 02_name …")
        sys.exit(1)

    print(f"\nDiscovered {len(steps)} step(s): {[s.name for s in steps]}\n")

    for step_dir in steps:
        await run_step(step_dir)

    print("\n" + "=" * 62)
    print("  Pipeline complete.")
    print("=" * 62)


if __name__ == "__main__":
    asyncio.run(main())
