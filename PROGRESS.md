# Progress: Intelligent Agentic AI Platform

শেষ update: 2026-12-23

## এখন যা চলে

```
আপনার prompt → user_input node → ai_response node → উত্তর
                                   (qwen3:4b, local Ollama)
```

## কী কী হয়েছে

### ধাপ ১: Ollama (2026-12-21)
- [x] Ollama 0.40.25 install, `E:\Agentic AI\ollama\app`
- [x] Model রাখার জায়গা `E:\Agentic AI\ollama\models`
- [x] Cloud বন্ধ, auto-start বন্ধ, শুধু `127.0.0.1`-এ চলে
- [x] `qwen3:4b` model আছে (2.5 GB)

### ধাপ ২: Python project (2026-12-23)
- [x] Python 3.13.14 দিয়ে virtual environment (`.venv`)
- [x] Package install, কোনো conflict নেই
- [x] Python থেকে Ollama connection
- [x] LangGraph workflow, দুটো node
- [x] Test: ৪টার মধ্যে ৪টা pass

## File

| File | কাজ |
|---|---|
| `main.py` | App চালানোর file |
| `workflow.py` | LangGraph workflow |
| `llm.py` | Ollama connection |
| `test_workflow.py` | Test |
| `requirements.txt` | Package-এর version |

## Test-এর আসল output

| Prompt | উত্তর | সময় |
|---|---|---|
| What is 2 + 3? | `5` | 22.6 s |
| Capital of Bangladesh? | `Dhaka` | 8.7 s |
| In one sentence, what is an AI agent? | An AI agent is an autonomous system that interacts with its environment to achieve specific goals through decision-making and action execution. | 22.4 s |
| খালি prompt | `Error: The prompt is empty.` | |

## নিজে চালাতে

আগে Start menu থেকে Ollama চালু করুন। তারপর:

```powershell
cd "E:\Agentic AI\agentic-ai-platform"
.\.venv\Scripts\python.exe main.py "আপনার প্রশ্ন"
.\.venv\Scripts\python.exe -m pytest -v -s
```

## জানা সীমাবদ্ধতা

- `qwen3:4b` উত্তরের আগে সবসময় "চিন্তা" করে, তাই ছোট প্রশ্নেও কয়েক সেকেন্ড থেকে এক মিনিটের বেশি লাগতে পারে।
- Model-এর প্রায় ৩৪% CPU-তে চলে, কারণ VRAM 4 GB।
- FastAPI আর Uvicorn install করা আছে, কিন্তু API এখনও লেখা হয়নি।
