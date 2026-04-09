#!/usr/bin/env python3
"""
mwp_scaffold.py — Natural-language MWP workspace generator
===========================================================

Describe a pipeline in plain English; get a ready-to-run MWP workspace.

Usage:
  python mwp_scaffold.py "MAD framework with 3 rounds and a judge"
  python mwp_scaffold.py "RAG pipeline: retriever, ranker, synthesizer"
  python mwp_scaffold.py --output ~/projects "debate: optimist vs pessimist"
  python mwp_scaffold.py --dry-run "code review with security and style agents"
  python mwp_scaffold.py --model claude-opus-4-6 "multi-expert research swarm"
"""

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

import litellm
from dotenv import load_dotenv

SCRIPT_DIR = Path(__file__).parent
load_dotenv(SCRIPT_DIR / ".env")

DEFAULT_MODEL = os.getenv("DEFAULT_MODEL", "gpt-4o-mini")
SCAFFOLD_MODEL = os.getenv("SCAFFOLD_MODEL", DEFAULT_MODEL)

# ── System prompt — the complete MWP spec fed to the designer LLM ─────────────

SYSTEM_PROMPT = """\
You are an expert pipeline architect for the Model Workspace Protocol (MWP).
Design multi-agent LLM pipelines by generating a complete workspace definition.

━━━ MWP SPECIFICATION ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

DIRECTORY LAYOUT
  workspace/
  ├── _memory/          Files here are injected into EVERY step's context
  ├── _state/           Auto-managed; each step's output is saved here
  ├── 01_step_name/     Steps run in sorted order by numeric prefix
  ├── 02_step_name/
  └── NN_step_name/     Pad to two digits: 01, 02 … 09, 10, 11

STEP FOLDER FILES
  instructions.md   System prompt for the LLM at this step        (REQUIRED)
  model.txt         litellm model string override, e.g. claude-sonnet-4-6  (optional)
  mcp_servers.json  MCP servers to start/stop for this step only   (optional)
  *.md / *.txt      Extra context injected into the user message   (optional)

AUTOMATIC STATE FLOW (zero wiring needed)
  Each step's user message is assembled from:
    1. Global Memory  — all files in _memory/
    2. Transcript     — outputs of ALL prior steps saved in _state/
    3. Local Context  — extra .md/.txt files in the current step folder

  Consequence: step 05 automatically reads everything steps 01–04 produced.
  Critics, judges, and synthesizers get prior work for free.

MCP SERVERS — only add when a step genuinely needs external tools
  SQLite     : {"command": "uvx",  "args": ["mcp-server-sqlite", "--db-path", "data.db"]}
  Filesystem : {"command": "npx",  "args": ["-y", "@modelcontextprotocol/server-filesystem", "."]}
  Web search : {"command": "npx",  "args": ["-y", "@modelcontextprotocol/server-brave-search"]}
  Postgres   : {"command": "npx",  "args": ["-y", "@modelcontextprotocol/server-postgres"],
                "env": {"DATABASE_URL": "postgresql://..."}}

━━━ WRITING HIGH-QUALITY instructions.md ━━━━━━━━━━━━━━━━━━━━━━━━━━

- State the agent's ROLE and PERSONA in one sentence.
- List the exact STEPS the agent must take (numbered).
- Specify the OUTPUT FORMAT precisely (headers, tables, length, tone).
- For agents that build on prior work, reference "Prior Step Outputs" by name.
- For judges/critics: give explicit scoring criteria (what makes a good response?).
- For debaters: assign a clear, unmovable position.
- For synthesizers: list which sources to combine and the output structure.
- End every instructions.md with a ## Rules section of 3–5 hard constraints.

━━━ RESPONSE FORMAT ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Return ONLY valid JSON — no markdown fences, no prose before or after.

{
  "workspace_name": "snake_case_name_max_30_chars",
  "description":    "One-line description of what this pipeline does",
  "files": [
    {"path": "_memory/context.md",              "content": "..."},
    {"path": "01_step_name/instructions.md",     "content": "..."},
    {"path": "01_step_name/model.txt",           "content": "claude-sonnet-4-6"},
    {"path": "02_step_name/instructions.md",     "content": "..."},
    {"path": "02_step_name/mcp_servers.json",    "content": "{...}"}
  ]
}

STRICT RULES:
- Every step folder MUST contain instructions.md — never omit it.
- Write COMPLETE, production-quality instructions.md — never use placeholders.
- Always include at least one _memory/ file that sets shared context.
- Only include model.txt / mcp_servers.json where genuinely needed.
- mcp_servers.json content must be valid JSON serialised as a string value.
- Step names must be descriptive: 01_pro_debater, 03_fact_checker, 07_judge.
"""

USER_TEMPLATE = """\
Design a complete MWP workspace for the following pipeline:

{description}

Write detailed, production-quality instructions.md for every step.
These will be used directly as LLM system prompts without modification."""


# ── Core logic ─────────────────────────────────────────────────────────────────

def generate_workspace(description: str, model: str) -> dict:
    """Send description to LLM, return parsed workspace dict."""
    print(f"  Calling {model}…")
    response = litellm.completion(
        model=model,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user",   "content": USER_TEMPLATE.format(description=description)},
        ],
        temperature=0.3,
    )
    raw = response.choices[0].message.content.strip()

    # Strip accidental markdown fences
    if raw.startswith("```"):
        lines = raw.splitlines()
        start = 1
        end = len(lines) - 1 if lines[-1].strip() == "```" else len(lines)
        raw = "\n".join(lines[start:end])

    try:
        return json.loads(raw)
    except json.JSONDecodeError as exc:
        print(f"\n[error] LLM returned invalid JSON: {exc}")
        print("Raw output (first 1200 chars):\n", raw[:1200])
        sys.exit(1)


def write_workspace(workspace: dict, parent: Path, dry_run: bool) -> Path:
    """Write all workspace files to disk, plus copy the engine."""
    name = workspace.get("workspace_name", "workspace")
    root = parent / name
    files: list[dict] = workspace.get("files", [])

    if not files:
        print("[error] LLM returned no files in workspace definition.")
        sys.exit(1)

    # ── Print file tree ────────────────────────────────────────────────────
    print()
    seen_dirs: set[str] = set()
    for f in sorted(files, key=lambda x: x["path"]):
        p = Path(f["path"])
        parts = p.parts
        for depth, part in enumerate(parts[:-1]):
            key = "/".join(parts[: depth + 1])
            if key not in seen_dirs:
                print("  " + "    " * depth + f"[{part}/]")
                seen_dirs.add(key)
        depth = len(parts) - 1
        print("  " + "    " * depth + p.name)

    # Engine + env will also be copied
    print("  mwp_engine.py   (copied from scaffolder)")
    print("  .env            (copied from scaffolder)")

    if dry_run:
        print("\n  [dry-run] Nothing written.")
        return root

    # ── Write generated files ──────────────────────────────────────────────
    for f in files:
        dest = root / f["path"]
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(f["content"], encoding="utf-8")

    # Ensure _state/ and _memory/ always exist
    (root / "_state").mkdir(exist_ok=True)
    (root / "_memory").mkdir(exist_ok=True)

    # ── Copy engine + env ──────────────────────────────────────────────────
    engine_src = SCRIPT_DIR / "mwp_engine.py"
    env_src    = SCRIPT_DIR / ".env"

    if engine_src.exists():
        shutil.copy2(engine_src, root / "mwp_engine.py")
    else:
        print("  [warn] mwp_engine.py not found next to scaffolder — copy it manually.")

    if env_src.exists():
        shutil.copy2(env_src, root / ".env")

    return root


def print_summary(workspace: dict) -> None:
    steps = sorted({
        Path(f["path"]).parts[0]
        for f in workspace.get("files", [])
        if Path(f["path"]).parts[0][:2].isdigit()
    })
    print(f"\n  Pipeline : {workspace.get('description', '')}")
    print(f"  Steps    : {len(steps)}")
    for s in steps:
        print(f"    {s}")


# ── CLI ────────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        prog="mwp_scaffold",
        description="Generate an MWP workspace from a natural language description.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""Examples:
  python mwp_scaffold.py "MAD framework: 2 debaters, 3 rounds, 1 judge"
  python mwp_scaffold.py "RAG pipeline: retriever, ranker, synthesizer"
  python mwp_scaffold.py "code review: style, security, performance agents then a merger"
  python mwp_scaffold.py --output ~/pipelines "customer support with sentiment and escalation"
  python mwp_scaffold.py --dry-run "fact checking pipeline with 3 specialists and an editor"
  python mwp_scaffold.py --model claude-opus-4-6 "complex multi-expert research swarm"
        """,
    )
    parser.add_argument(
        "description",
        nargs="?",
        help="Natural language description of the pipeline to build",
    )
    parser.add_argument(
        "--output", "-o",
        default=".",
        metavar="DIR",
        help="Parent directory for the new workspace folder (default: current dir)",
    )
    parser.add_argument(
        "--model", "-m",
        default=SCAFFOLD_MODEL,
        metavar="MODEL",
        help=f"litellm model to use for generation (default: {SCAFFOLD_MODEL})",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Preview the file tree without writing anything to disk",
    )
    args = parser.parse_args()

    # Interactive fallback
    description = args.description
    if not description:
        print("MWP Scaffold — describe the pipeline you want:\n")
        description = input("  > ").strip()
        if not description:
            print("No description provided.")
            sys.exit(1)

    print(f"\n{'─' * 60}")
    print(f"  Input  : {description}")
    print(f"  Model  : {args.model}")
    print(f"  Output : {Path(args.output).expanduser().resolve()}")
    if args.dry_run:
        print("  Mode   : DRY RUN")
    print(f"{'─' * 60}\n")

    workspace = generate_workspace(description, args.model)
    print_summary(workspace)
    print(f"\n{'─' * 60}")

    root = write_workspace(workspace, Path(args.output).expanduser(), args.dry_run)

    if not args.dry_run:
        print(f"\n  Workspace created at:  {root}")
        print(f"\n  Next steps:")
        print(f"    cd {root}")
        print(f"    # review and edit the instructions.md files")
        print(f"    python mwp_engine.py")


if __name__ == "__main__":
    main()
