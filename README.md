# ClaimSense

## Generate claims data

Requires Python 3.11+. From the repository root, create and activate a virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Then run the generator:

```powershell
python scripts/generate_claims_data.py
```

Install any dependencies required by the generator in the active environment before running it.

## Run the MCP server

Generate the claims data first, then install the server dependencies:

```powershell
python -m pip install -r mcp_server/requirements.txt
```

Set the bearer tokens and start the Streamable HTTP server:

```powershell
$env:MCP_READ_TOKEN = "dev-read-token"
$env:MCP_DECIDE_TOKEN = "dev-decide-token"
python -m uvicorn mcp_server.server:app --host 0.0.0.0 --port 8001
```

The server reads data from `DATA_DIR` (default: `./data`) and serves MCP at `/mcp`.

## Triage graph

The LangGraph workflow is defined in `api/app/agent/graph.py`. Configure the
variables in `.env.example`, then create the graph with `build_graph()` and
provide a checkpointer from `create_checkpointer()` so approval interrupts can
resume across requests. Keep the checkpointer context open while invoking the
graph.

`COVERED` and `NOT_COVERED` decisions pause for human approval before any
decision or payout write. Resume with an approval object containing
`approve: true`, `reviewer`, and `note`; `payout_override` is optional. Resume
with `reject: true` to finish without writing. `MCP_READ_TOKEN` is used for
reads, document requests, and SIU referrals; `MCP_DECIDE_TOKEN` is used only
for approved decision and payout writes.

## Run the API

Install the API dependencies and start the development server from the
repository root:

```powershell
python -m pip install -r api/requirements.txt
python -m uvicorn api.app.main:app --reload
```
