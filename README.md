# Intelligent Agentic AI Platform

University project: **Intelligent Agentic AI Platform for Autonomous Task Execution and Decision Support**.

The project runs fully locally with Ollama and the `qwen3:4b` model. A prompt goes through a LangGraph workflow (input cleanup node, then model answer node, with an optional calculator step when the model decides it is needed). It can be used from the command line or through a FastAPI backend.

## Prerequisites

- Windows with PowerShell
- Python 3.13
- Ollama installed and running, with the `qwen3:4b` model

## Setup

Run these commands in PowerShell from the project folder:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Start Ollama from the Start menu (or keep it running) before using the CLI or `/chat`.

## Run the CLI

```powershell
.\.venv\Scripts\python.exe main.py "What is 2 + 3?"
```

Without a prompt, the program asks for one:

```powershell
.\.venv\Scripts\python.exe main.py
```

## Calculator tool

The model itself decides when a request needs the calculator. It supports decimal numbers, `+`, `-`, `*`, `/`, parentheses and unary `+`/`-`. The expression is parsed by the project's own parser without `eval`.

When a calculation succeeds, the response includes a `Calculator: <expression> = <result>` line built from the real tool output. Results are exact; only decimals that never end are rounded (`1 / 3` gives `0.33333333333`). A calculation needs two model calls, so it takes longer (about a minute on a 4 GB GPU).

For example, ask `What is (125 * 48 + 300) / 7?`. To see the executed steps:

```powershell
.\.venv\Scripts\python.exe -c "from workflow import build_workflow; [print(s) for s in build_workflow().stream({'user_input': 'What is (125 * 48 + 300) / 7?'}, stream_mode='updates')]"
```

## Run the API

```powershell
.\.venv\Scripts\python.exe -m uvicorn api:app --host 127.0.0.1 --port 8000 --reload
```

Interactive docs: http://127.0.0.1:8000/docs

### Try it from PowerShell

Health check:

```powershell
Invoke-RestMethod -Uri http://127.0.0.1:8000/health
```

Chat request:

```powershell
$body = @{ prompt = "What is 2 + 3? Reply with only the number." } | ConvertTo-Json
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/chat -ContentType "application/json" -Body $body
```

The returned object has a `response` field with the model's answer. An answer can take from a few seconds to over a minute.

For Bangla prompts, use the interactive docs page: Windows PowerShell 5.1 can garble non-English text in requests.

### Model timeout

`/chat` has a total response timeout, `MODEL_TIMEOUT_SECONDS`, with a default of 120 seconds. It limits the total time to produce an answer, including the model's thinking time. If the model does not answer in time, `/chat` returns `504`.

Set it only for the current PowerShell window before starting uvicorn:

```powershell
$env:MODEL_TIMEOUT_SECONDS = "60"
.\.venv\Scripts\python.exe -m uvicorn api:app --host 127.0.0.1 --port 8000 --reload
```

Restart the API after changing the value. A value that is not a positive number (for example `abc`, `0`, `-5`, `nan` or `inf`) stops startup with an error. The timeout does not apply to the CLI.

## Endpoints

| Method | Path | Request body | Response |
|---|---|---|---|
| GET | `/health` | none | `{"status": "ok"}` |
| POST | `/chat` | `{"prompt": "<text>"}` | `{"response": "<text>"}` |

`/health` only reports that the API is running and does not call the model.

### Error codes

| Status | Meaning |
|---|---|
| 422 | `prompt` is missing, empty or only whitespace |
| 502 | Ollama returned an error, for example the model is not installed |
| 503 | Ollama is not running or cannot be reached, or the connection was interrupted |
| 504 | The model did not answer within `MODEL_TIMEOUT_SECONDS` (default 120 seconds), including its thinking time |

## Run the tests

All tests (the `live` tests need Ollama running with `qwen3:4b`):

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

Only the tests that do not need Ollama:

```powershell
.\.venv\Scripts\python.exe -m pytest -v -k "not live"
```
