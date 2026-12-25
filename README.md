# Intelligent Agentic AI Platform

University project: **Intelligent Agentic AI Platform for Autonomous Task Execution and Decision Support**.

An AI agent that plans a request, chooses its tools, remembers the conversation and shows its sources. It runs fully locally with Ollama and the `qwen3:4b` model.

- **Plans**: breaks a request into up to three steps with LangGraph.
- **Uses tools**: an exact calculator, and a search in an uploaded PDF that shows the page and the sentence behind each answer.
- **Remembers**: understands follow-up questions; every session has its own memory.
- **Bangla and English**, on a local web page, through a REST API or from the command line.

![Architecture](docs/images/architecture.png)

The final report, the presentation and the demo script are in [`docs/`](docs).

## Prerequisites

- Windows with PowerShell
- Python 3.13
- Ollama installed and running, with the `qwen3:4b` model
- For questions about PDFs, also the embedding model (338 MB): `ollama pull embeddinggemma:300m-qat-q8_0`

## Setup

Run these commands in PowerShell from the project folder:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Start Ollama from the Start menu (or keep it running) before using the web page, the API or the CLI.

## Start the web page

```powershell
.\.venv\Scripts\python.exe -m uvicorn api:app --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000, then ask a question or upload a PDF first. The page shows the plan, every calculation, the source of each document answer and how long it took. **New chat** starts a new session and deletes the old conversation and its document.

The first answer takes longer, because Ollama loads the model. After that, most answers take 4 to 20 seconds on a 4 GB GPU. Keep a laptop plugged in: on battery it slows the GPU down.

## How the agent works

![Agent workflow](docs/images/workflow.png)

1. **recall** loads the last ten turns of the session.
2. **planner** writes the request as a complete English sentence and plans up to three steps. With a PDF, it also sees the passage closest to the request, so it can tell whether the document matters.
3. **calculator** and **document** run the planned steps in order. A step can use the result of an earlier one.
4. **answer** writes the reply. An answer to a calculation is only accepted if it states the calculator's result and no other new number.
5. **remember** saves the turn for this session.

If the PDF does not contain a number that a calculation needs, the agent says so instead of calculating with an invented one.

## Run the CLI

The command line uses the simple chat workflow: one question, with the calculator, without planning or memory.

```powershell
.\.venv\Scripts\python.exe main.py "What is 2 + 3?"
```

Without a prompt, the program asks for one:

```powershell
.\.venv\Scripts\python.exe main.py
```

## Calculator tool

In the CLI and in `/chat`, the model itself decides when a request needs the calculator. It supports decimal numbers, `+`, `-`, `*`, `/`, parentheses and unary `+`/`-`. The expression is parsed by the project's own parser without `eval`.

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

For Bangla prompts, use the web page or the interactive docs page: Windows PowerShell 5.1 can garble non-English text in requests.

Ask the agent, then ask a follow-up in the same session:

```powershell
$body = @{ message = "What is 15% of 240?" } | ConvertTo-Json
$first = Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/agent -ContentType "application/json" -Body $body
$body = @{ message = "Now divide that by 6." } | ConvertTo-Json
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/agent -Headers @{ "X-Session-ID" = $first.session_id } -ContentType "application/json" -Body $body | ConvertTo-Json -Depth 4
```

### Model timeout

`/agent`, `/chat` and document questions have a total response timeout, `MODEL_TIMEOUT_SECONDS`, with a default of 120 seconds. It limits the total time to produce an answer, including the model's thinking time. If the model does not answer in time, the API returns `504`.

Set it only for the current PowerShell window before starting uvicorn:

```powershell
$env:MODEL_TIMEOUT_SECONDS = "60"
.\.venv\Scripts\python.exe -m uvicorn api:app --host 127.0.0.1 --port 8000 --reload
```

Restart the API after changing the value. A value that is not a positive number (for example `abc`, `0`, `-5`, `nan` or `inf`) stops startup with an error.

### Thinking limit

`qwen3:4b` thinks before it answers, and sometimes it keeps thinking for minutes about a simple question. In `/chat`, each model call may therefore think for at most 40 seconds (`MAX_THINKING_SECONDS` in `workflow.py`). If it is still thinking then, the call is stopped and the model is asked again in a way that makes it answer directly. It can still use the calculator.

The model is never stopped while Ollama is loading it, and an answer that has started is not cut by this limit. The timeout and the thinking limit do not apply to the CLI.

## Ask questions about a PDF

Upload a PDF, then ask about it. If the document does not contain the answer, the API says so instead of guessing.

The easiest way is the web page. Without it, use the interactive docs page (http://127.0.0.1:8000/docs): open `POST /documents`, choose a file, and copy `session_id` and `document_id` from the response into `POST /documents/{document_id}/ask`. The docs page itself loads from the internet; everything else is local.

From PowerShell, with the sample PDF in this repository:

```powershell
$doc = curl.exe -s -F "file=@samples/nist-cloud-computing.pdf" http://127.0.0.1:8000/documents | ConvertFrom-Json
$body = @{ question = "Who is a private cloud provisioned for?" } | ConvertTo-Json
Invoke-RestMethod -Method Post -Uri "http://127.0.0.1:8000/documents/$($doc.document_id)/ask" -Headers @{ "X-Session-ID" = $doc.session_id } -ContentType "application/json" -Body $body | ConvertTo-Json
```

Uploading takes one to two seconds per page. An answer usually takes 5 to 30 seconds on a 4 GB GPU, and longer when the GPU is hot.

### How it works

1. The PDF is read in a separate process with a 30-second limit and split into parts of up to 900 characters. A part never crosses a page, so page numbers are exact.
2. `embeddinggemma` turns every part into a vector. It runs on the CPU, which leaves the GPU memory to `qwen3:4b`.
3. For a question, the LangGraph workflow runs an extra `retrieve` step that finds the four parts that fit best.
4. `qwen3:4b` answers from these parts only, and can use the calculator for totals or percentages. A Bangla question gets a Bangla sentence, then the same answer in English.
5. The API checks that the sentence quoted by the model really is in the document. If it is not, or if the model finds that the sentence is about something else, `found` is `false` and no answer is given.

Text inside a PDF is treated as data. Instructions hidden in a document are not followed, and the only tool the model can use is the calculator.

### Sessions and stored data

The first upload or the first `/agent` request returns a `session_id`. Send it as the `X-Session-ID` header: only that session can use its documents and its conversation, so treat it like a password. Send the same header with another upload to add a second PDF to the session.

The extracted text and the vectors are stored in `data/documents.db`, which is not in Git. The PDF file and its name are not saved. `DELETE /documents/{document_id}` removes the stored text.

Conversations are stored in `data/conversations.db`. `DELETE /conversation` removes the turns of the session.

### Limits

- At most 10 MB, 50 pages and 400 parts per PDF, and 500 characters per question.
- Scanned (image-only), password-protected and damaged PDFs are refused.
- Tested with English PDFs. Bangla questions find the right passages, but `qwen3:4b` sometimes picks a wrong Bangla word. The English line and the quoted source sentence are more reliable. A Bangla sentence with repeated phrases or letters from another script is left out.
- The model can mix up two nearly identical sentences, and the quoted sentence is sometimes a neighbouring one. For anything important, open the page it names.
- One PDF per question. `/documents/{document_id}/ask` does not remember earlier questions; `/agent` does.
- General questions without a tool are answered from the model's own knowledge. It is a small model and can be wrong.
- There are no user accounts. Keep the server on `127.0.0.1`.

## Endpoints

| Method | Path | Request body | Response |
|---|---|---|---|
| GET | `/` | none | The web page |
| GET | `/health` | none | `{"status": "ok"}` |
| POST | `/agent` | `{"message": "<text>", "document_id": "<id or null>"}` | `{"session_id", "response", "steps": [{"tool", "input", "result", "ok"}], "sources": [{"page", "text"}]}` |
| GET | `/conversation` | none | `{"turns": [{"message", "response"}]}`, the last 50 |
| DELETE | `/conversation` | none | `204` |
| POST | `/chat` | `{"prompt": "<text>"}` | `{"response": "<text>"}` |
| POST | `/documents` | form field `file` with a PDF | `201`, `{"session_id", "document_id", "pages", "chunks"}` |
| POST | `/documents/{document_id}/ask` | `{"question": "<text>"}` | `{"response": "<text>", "found": true, "sources": [{"page": 7, "text": "<sentence>"}]}` |
| DELETE | `/documents/{document_id}` | none | `204` |

`/conversation`, `/documents/{document_id}/ask` and `DELETE` need the `X-Session-ID` header. For `/agent` and uploads it is optional: without it, a new session starts.

`/health` only reports that the API is running and does not call the model.

### Error codes

For `/chat`:

| Status | Meaning |
|---|---|
| 422 | `prompt` is missing, empty or only whitespace |
| 502 | Ollama returned an error, for example the model is not installed |
| 503 | Ollama is not running or cannot be reached, or the connection was interrupted |
| 504 | The model did not answer within `MODEL_TIMEOUT_SECONDS` (default 120 seconds), including its thinking time, or its direct answer was unusable |

For `/agent`, `/conversation` and `/documents`:

| Status | Meaning |
|---|---|
| 404 | The document does not exist or belongs to another session |
| 411, 413 | The upload has no `Content-Length`, or is larger than 10 MB |
| 415 | The file is not a PDF |
| 422 | The PDF cannot be used (the message says why), the session header is missing or malformed, or the question is empty or too long (500 characters, 1000 for `/agent`) |
| 502 | Ollama returned an error, for example a model is not installed, or the model gave an unusable answer |
| 503 | Ollama is not running or cannot be reached, or the connection was interrupted |
| 504 | No answer within `MODEL_TIMEOUT_SECONDS`, or an upload took longer than 300 seconds |

## Run the tests

All tests (the `live` tests need Ollama running with both models):

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

Only the tests that do not need Ollama:

```powershell
.\.venv\Scripts\python.exe -m pytest -v -k "not live"
```

`samples/nist-cloud-computing.pdf` is NIST Special Publication 800-145, *The NIST Definition of Cloud Computing* by Peter Mell and Timothy Grance (2011). It is not subject to copyright.
