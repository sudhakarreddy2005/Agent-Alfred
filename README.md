# Alfred

Alfred is a terminal-based AI assistant built with [smolagents](https://github.com/huggingface/smolagents). It combines a local language model with tools for guest-record retrieval, web search, current weather, and Hugging Face model metadata.

## What the project does

- Runs an interactive command-line chat loop and keeps the general agent's conversation state between turns.
- Routes guest questions to a guest-record tool. It prefers exact name matches, then combines BM25 keyword retrieval and sentence-transformer semantic search with reciprocal-rank fusion.
- Supports guest follow-up questions using the last successfully retrieved guest.
- Handles requests that ask about a guest and recent web information separately, then presents the evidence and its relationship without asserting an unsupported connection.
- Provides web search through DuckDuckGo, current weather through Open-Meteo, and model metadata through the Hugging Face Hub API.
- Includes small executable smoke-test scripts for the model, retrieval, and external tools.

## Project layout

| File | Purpose |
| --- | --- |
| `app.py` | Configures the Ollama-backed smolagents agent, routes chat requests, and formats guest and multi-source responses. |
| `retriever.py` | Loads the invitee dataset and implements exact-name, BM25, semantic, and fused guest retrieval. |
| `tools.py` | Implements web search, weather, and Hugging Face model lookup tools. |
| `test_retriever.py` | Exercises guest retrieval with a few example queries. |
| `test_tools.py` | Calls each external tool with an example query. |
| `test_model.py` | Makes a basic Hugging Face Inference API request. |
| `.github/copilot-instructions.md` | Gives coding assistants a short project map and rules for using the code graph and reading source selectively. |
| `.mcp.json` | Configures the local CodeGraphContext MCP server for VS Code. |

## Requirements

- Windows, PowerShell, and Python 3.10 or newer.
- [Ollama](https://ollama.com/) running locally with the `qwen2.5:3b` model for the interactive Alfred application.
- Network access on first use to fetch the guest dataset and embedding model, and during web, weather, or Hugging Face requests.
- A Hugging Face token only when running `test_model.py`.

## Install and run

From the project root in PowerShell:

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
ollama pull qwen2.5:3b
python app.py
```

Start Ollama before launching Alfred. The application uses `ollama_chat/qwen2.5:3b` at `http://127.0.0.1:11434` and configures an 8,192-token context window.

At startup, Alfred loads the guest dataset and the `all-MiniLM-L6-v2` embedding model. This can take time and requires network access. Type `exit`, `quit`, or `bye` to leave the chat; Ctrl+C and end-of-input also exit.

## CodeGraphContext for code navigation

CodeGraphContext builds a local code graph that coding assistants can query for symbols and relationships. This project uses it to find relevant code before opening broad source files. It is an optional developer aid; it does not change Alfred's runtime behavior.

### Build or refresh the local graph

Activate this project's virtual environment, then run:

```powershell
.\venv\Scripts\Activate.ps1
pip install codegraphcontext
cgc index .
```

Re-run `cgc index .` after significant code changes so graph results stay current. The project MCP configuration expects the executable at `venv\Scripts\cgc.exe`.

### VS Code Agent Mode

The root `.mcp.json` starts CodeGraphContext over stdio. Open the workspace in VS Code, enable the `codegraph` MCP server when prompted, and check **MCP: List Servers** to confirm it is running. The `.github/copilot-instructions.md` file asks coding assistants to use graph lookups before broad source reads, and to fall back to focused searches and line ranges if the graph is unavailable.

VS Code search excludes the virtual environment, Python cache files, and the local graph database through `.vscode/settings.json`. These search exclusions do not control what CodeGraphContext indexes.

### Optional use from a smolagents script

The same graph server can be exposed as tools to a separate smolagents agent:

```python
import os
from pathlib import Path

from mcp import StdioServerParameters
from smolagents import CodeAgent, LiteLLMModel, MCPClient

server = StdioServerParameters(
    command=str(Path("venv/Scripts/cgc.exe").resolve()),
    args=["mcp", "start"],
    env=os.environ.copy(),
)

with MCPClient(server) as graph_tools:
    agent = CodeAgent(
        tools=graph_tools,
        model=LiteLLMModel(
            model_id="ollama_chat/qwen2.5:3b",
            api_base="http://127.0.0.1:11434",
            num_ctx=8192,
        ),
        add_base_tools=False,
    )
    print(agent.run("Find the guest retrieval flow and summarize its inputs."))
```

This is an integration example for another smolagents script; Alfred's `app.py` does not currently use the code graph as a runtime tool.

## Checks and smoke tests

The `test_*.py` files are standalone smoke tests rather than isolated, network-free unit tests. They may download models or datasets and call third-party services.

```powershell
python test_retriever.py
python test_tools.py
$env:HF_TOKEN = "your-hugging-face-token"
python test_model.py
```

`test_tools.py` makes live web, weather, and Hugging Face requests. `test_retriever.py` loads the dataset and embedding model. `test_model.py` requires a valid Hugging Face token with access to an inference provider.

## Current limitations

- Guest names and follow-up phrases are routed using keyword checks in `app.py`; this is intentionally simple and may not recognize every wording.
- Guest records and embeddings are loaded into memory at startup; they are not persisted locally by this application.
- External tool availability depends on the corresponding APIs and network access.
- The test scripts use live resources and currently do not provide automated offline coverage.
