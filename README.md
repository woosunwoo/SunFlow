# Model Workspace Protocol (MWP)

A framework-agnostic engine for running multi-step LLM agent pipelines defined entirely by folder structure. No code changes needed to build new pipelines — just add folders and markdown files.

---

## Quick Start

```bash
pip install litellm mcp python-dotenv
cp .env.example .env   # add your API key
python mwp_scaffold.py "MAD debate: 2 debaters, 3 rounds, 1 judge"
cd mad_debate/
python mwp_engine.py
```

---

## Two Scripts

| Script | Purpose |
|---|---|
| `mwp_scaffold.py` | Generate a new workspace from a natural language description |
| `mwp_engine.py` | Run an existing workspace |

---

## Generating a Workspace

```bash
python mwp_scaffold.py "describe your pipeline here"
```

**Examples:**
```bash
python mwp_scaffold.py "RAG pipeline: retriever, ranker, synthesizer"
python mwp_scaffold.py "code review with security, style, and performance agents"
python mwp_scaffold.py "3 domain experts research a topic, then a synthesizer merges findings"

# Options
python mwp_scaffold.py --dry-run "..."              # preview without writing files
python mwp_scaffold.py --output ~/projects "..."    # set parent directory
python mwp_scaffold.py --model claude-opus-4-6 "..." # use a smarter model to design
```

The scaffolder calls the LLM, gets back a full workspace definition, writes all files to disk, and copies `mwp_engine.py` + `.env` into the new folder.

---

## Workspace Layout

```
my_pipeline/
├── mwp_engine.py          # the runner
├── .env                   # model + API key config
│
├── _memory/               # injected into EVERY step
│   └── context.md
│
├── _state/                # auto-created; step outputs accumulate here
│
├── 01_first_agent/
│   ├── instructions.md    # system prompt     (required)
│   ├── model.txt          # model override    (optional)
│   ├── mcp_servers.json   # MCP tool servers  (optional)
│   └── extra_context.md   # local context     (optional)
│
└── 02_second_agent/
    └── instructions.md
```

Steps run in numeric order. Add a new step by creating a new numbered folder.

---

## How State Flows

Every agent's user message is automatically assembled from:

1. **Global Memory** — all files in `_memory/`
2. **Transcript** — outputs of all prior steps from `_state/`
3. **Local Context** — any extra `.md`/`.txt` files in the step folder

A judge at step 07 sees everything steps 01–06 produced with zero wiring.

---

## MCP Tools

Drop an `mcp_servers.json` into a step folder to give that agent tools. Servers start before the step and shut down after.

```json
{
  "mcp_servers": {
    "sqlite": {
      "command": "uvx",
      "args": ["mcp-server-sqlite", "--db-path", "data.db"]
    },
    "filesystem": {
      "command": "npx",
      "args": ["-y", "@modelcontextprotocol/server-filesystem", "_memory"]
    }
  }
}
```

---

## Configuration

**`.env`**
```
DEFAULT_MODEL=claude-sonnet-4-6
MAX_TOOL_ROUNDS=10
ANTHROPIC_API_KEY=...
```

**`model.txt`** (per-step override)
```
claude-opus-4-6
```

Any [litellm-compatible](https://docs.litellm.ai/docs/providers) model string works: `gpt-4o`, `claude-sonnet-4-6`, `gemini/gemini-1.5-pro`, etc.

---

## Included Example — Market Researcher

A two-step pipeline: a data analyst queries a SQLite database, saves findings to `_memory/`, then a writer produces a polished report.

```bash
python setup_demo_db.py   # create sample market_data.db
python mwp_engine.py
# outputs: _state/ transcripts + final_report.md
```

Steps:
- `01_data_researcher/` — uses SQLite MCP + filesystem MCP to query and save findings
- `02_writer/` — reads researcher output from state, writes a formatted analysis report
