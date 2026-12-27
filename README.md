# hybrid-agent-framework

Thin-slice arithmetic agent framework with safe AST execution, pre/post validation, JSONL checkpointing, and offline evaluation.

## Run tests and checks (Windows PowerShell)

```powershell
uv sync
uv run pytest
uv run ruff check .
```

## Run the fake evaluation (no Ollama required)

```powershell
uv run python -m hybrid_agent_framework.runner --planner fake
```

## Run the Ollama planner evaluation (collaborator setup, Windows PowerShell)

1. Install and start Ollama on your machine, then pull a model that supports structured output:

```powershell
ollama pull qwen3:8b
```

2. Clone the repo and switch to the `thin-slice` branch:

```powershell
git checkout thin-slice
uv sync
```

3. Set the model environment variable in PowerShell (replace with the model you pulled):

```powershell
$env:OLLAMA_MODEL = "qwen3:8b"
```

4. Run the evaluator with the Ollama planner:

```powershell
uv run python -m hybrid_agent_framework.runner --planner ollama
```

Each run writes a new UTF-8 JSON results file and matching JSONL checkpoint file under `artifacts/runs/`.
