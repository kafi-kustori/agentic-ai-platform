<h1 align="center">Intelligent Agentic AI Platform</h1>

<p align="center">
  <b>An AI agent that plans, uses tools, remembers, and shows its sources.</b><br>
  It runs completely on your own laptop. No cloud, no API key.
</p>

<p align="center">
  <img alt="Python 3.13" src="https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white">
  <img alt="LangGraph" src="https://img.shields.io/badge/LangGraph-1.3-1C3C3C">
  <img alt="FastAPI" src="https://img.shields.io/badge/FastAPI-0.168-009688?logo=fastapi&logoColor=white">
  <img alt="Ollama" src="https://img.shields.io/badge/Ollama-local-000000?logo=ollama&logoColor=white">
  <img alt="335 tests" src="https://img.shields.io/badge/tests-335%20passed-2ea44f">
</p>

![One request that uses the document and the calculator](docs/images/screenshot-two-tools.png)

University project for **CSE 3200, Software Development Project II**, Department of Computer Science & Engineering, RUET.
Full title: *Intelligent Agentic AI Platform for Autonomous Task Execution and Decision Support*.

## Why this project?

A small language model can run on a laptop. But alone it makes mistakes in arithmetic, invents facts about documents, and forgets the last question. This project puts a planner, exact tools and checks around the model.

The same ten calculations, asked once each:

| | Right answers |
|---|---|
| Qwen3 4B alone (direct answer, no thinking) | 3 of 10 |
| **This agent, with the same model** | **10 of 10** |

## Features

| | |
|---|---|
| **Plans** | Splits a request into up to three steps. One step can use the result of another. |
| **Calculates exactly** | Own parser with exact fractions. No `eval`. |
| **Reads PDFs** | Answers from your PDF and shows the page and the original sentence. |
| **Checks itself** | A quoted sentence must really be in the PDF. A number must match the calculator. |
| **Remembers** | Understands follow-up questions like "Now divide that by 6". |
| **Speaks Bangla and English** | Ask in Bangla about an English PDF. |
| **Stays private** | The models, the documents and the conversations stay on your computer. |

## Screenshots

| Plan with two calculations | Answer with page and sentence |
|---|---|
| ![Plan](docs/images/screenshot-plan.png) | ![Document answer](docs/images/screenshot-document.png) |
| **Calculation and follow-up** | **Bangla question, English PDF** |
| ![Calculator](docs/images/screenshot-calculator.png) | ![Bangla question](docs/images/screenshot-bangla.png) |

## Quick start

You need Windows with PowerShell, Python 3.13 and [Ollama](https://ollama.com).

**1. Get the code and the models** (about 2.9 GB)

```powershell
git clone https://github.com/kafi-kustori/agentic-ai-platform.git
cd agentic-ai-platform
ollama pull qwen3:4b
ollama pull embeddinggemma:300m-qat-q8_0
```

**2. Install the packages**

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

**3. Start Ollama from the Start menu, then start the server**

```powershell
.\.venv\Scripts\python.exe -m uvicorn api:app --host 127.0.0.1 --port 8000
```

**4. Open http://127.0.0.1:8000**

The first answer takes longer, because Ollama loads the model. After that, most answers take 4 to 20 seconds on a 4 GB graphics card. Keep the laptop plugged in.

### Try these

Upload [`samples/nist-cloud-computing.pdf`](samples/nist-cloud-computing.pdf) first for the last three.

| Ask | You get |
|---|---|
| `What is 15% of 240?` | 36, from the calculator |
| `Now divide that by 6.` | 6, because it remembers |
| `A shop sells pens for 12.5 taka each. I buy 36 and get 40 taka off. How much do I pay?` | 410 taka, in two steps |
| `Who is a private cloud provisioned for?` | The answer with page 7 |
| `ব্যবহারকারী নিজে নিজে, কোনো মানুষের সাহায্য ছাড়া কীভাবে সার্ভার নিতে পারে?` | A Bangla and an English answer with page 6 |
| `How many essential characteristics does the cloud model have? Multiply that number by 25.` | 125, from the document and the calculator |

## How it works

![Agent workflow](docs/images/workflow.png)

1. **recall** loads the last ten turns of the session.
2. **planner** writes the request as a complete question and plans up to three steps.
3. **calculator** and **document** run the steps in order.
4. **answer** writes the reply. If a number does not match the calculator, the calculation itself is shown.
5. **remember** saves the turn.

<details>
<summary><b>Architecture</b></summary>

![Architecture](docs/images/architecture.png)

</details>

<details>
<summary><b>How the modules work together</b></summary>

The request in the first screenshot, step by step:

![Module interaction](docs/images/sequence.png)

</details>

<details>
<summary><b>Database</b></summary>

![Database](docs/images/er.png)

</details>

## Results

| Test | Result |
|---|---|
| Automated tests | 335 of 335 passed, 22 of them with the real models |
| Browser test with 11 requests | 11 right answers with the right tools, in 4.3 to 22.2 s |
| 33 questions about three PDFs | 30 right answers |
| 5 of these questions have no answer in the PDF | The agent said so 5 times |

Test laptop: Intel Core i5-11400H, 16 GB RAM, NVIDIA RTX 3050 Laptop GPU (4 GB).

## Project structure

```text
agent.py            Agent graph: recall, planner, tools, answer, remember
calculator.py       Exact calculator
pdf_reader.py       Reads a PDF and splits it into parts
document_store.py   Stores and searches the parts (SQLite and vectors)
document_agent.py   Answers from the PDF and checks the quoted sentence
memory.py           Conversation memory (SQLite)
workflow.py         Simple chat and single PDF questions
direct_answer.py    Direct answer when the model thinks for too long
api.py              REST API
static/index.html   Web page
main.py, llm.py     Command line, connection to Ollama
test_*.py           Tests
docs/               Images, usage guide, demo script
```

## Run the tests

```powershell
.\.venv\Scripts\python.exe -m pytest -v                  # all tests, needs Ollama
.\.venv\Scripts\python.exe -m pytest -v -k "not live"    # without Ollama
```

## Limits

- The model is small. General answers without a tool can be wrong.
- One PDF per question, at most 10 MB and 50 pages. Scanned pages are not supported.
- Short factual questions work best. Long lists and summaries do not work well.
- There are no user accounts. Keep the server on `127.0.0.1`.

## More documentation

- [Command line and API guide](docs/usage.md): endpoints, error codes, time limits, stored data
- [Demo script](docs/demo-script.md) (Bangla)
- [Progress log](PROGRESS.md) (Bangla)

## Credits

Built with [LangGraph](https://github.com/langchain-ai/langgraph), [LangChain](https://github.com/langchain-ai/langchain), [FastAPI](https://github.com/fastapi/fastapi), [Ollama](https://ollama.com), Qwen3 and EmbeddingGemma. AI coding assistants helped to write the code.

`samples/nist-cloud-computing.pdf` is NIST Special Publication 800-145, *The NIST Definition of Cloud Computing* by Peter Mell and Timothy Grance (2011). It is not subject to copyright.
