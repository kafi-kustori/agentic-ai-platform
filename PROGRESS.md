# Progress: Intelligent Agentic AI Platform

শেষ update: 2026-12-23

## এখন যা চলে

```
আপনার prompt → user_input → ai_response → উত্তর
(CLI বা API)               (qwen3:4b)
                             ↓     ↑
                            calculator   (model নিজে দরকার মনে করলে)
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

### ধাপ ৩: FastAPI backend (2026-12-23), সম্পন্ন, `main`-এ merge করা
- [x] `GET /health` আর `POST /chat`, আগের LangGraph workflow দিয়েই চলে
- [x] খালি prompt, Ollama বন্ধ, timeout আর model error সামলানো
- [x] `main.py`-এর bug ঠিক: Ollama বন্ধ থাকলে এখন পরিষ্কার message দেখায়
- [x] Test: ১৫টার মধ্যে ১৫টা pass (১৩টা model ছাড়া, ২টা আসল model দিয়ে)
- Branch `task/fastapi-backend`, worker Token Harbor coder, model `deepseek-v4.1-flash`, review Claude

### ধাপ ৪: Model timeout (2026-12-23), সম্পন্ন, `main`-এ merge করা
- [x] `/chat` মোট ১২০ সেকেন্ড পর্যন্ত অপেক্ষা করে, `MODEL_TIMEOUT_SECONDS` দিয়ে বদলানো যায়
- [x] সময় পার হলে `504`, আর Ollama-ও উত্তর বানানো থামায়
- [x] Model উত্তর বানানোর সময়ও `/health` সাড়া দেয়
- [x] Test: ২৮টার মধ্যে ২৮টা pass (২৬টা model ছাড়া, ২টা আসল model দিয়ে)
- Branch `task/chat-timeout`, worker Token Harbor coder, model `deepseek-v4.1-flash`, review Claude

### ধাপ ৫: Calculator tool (2026-12-23), সম্পন্ন, `main`-এ merge করা
- [x] Model নিজে ঠিক করে calculator লাগবে কি না (LangGraph tool selection)
- [x] `+ - * /`, বন্ধনী আর হিসাবের ক্রম, নিজেদের লেখা parser দিয়ে, `eval`/`exec` ছাড়া
- [x] উত্তরের নিচে `Calculator: ... = ...` লাইনে tool-এর আসল result থাকে
- [x] শূন্য দিয়ে ভাগ আর ভুল expression সামলানো
- [x] Test: ৯১টার মধ্যে ৯১টা pass (৮৭টা model ছাড়া, ৪টা আসল model দিয়ে)
- Branch `task/calculator-tool`, worker Token Harbor coder, model `deepseek-v4.1-flash`, review Claude

### ধাপ ৬: Workflow diagram ঠিক করা (2026-12-23), সম্পন্ন, `main`-এ merge করা
- [x] `draw_mermaid()`-এর ছবিতে এখন calculator-এ যাওয়া আর ফেরার তীর আসে
- [x] Workflow চলার নিয়ম বদলায়নি, আগে ও পরের ধাপ আর ফলাফল হুবহু এক
- [x] Test: ৯২টার মধ্যে ৯২টা pass (৮৮টা model ছাড়া, ৪টা আসল model দিয়ে)
- Branch `task/mermaid-diagram`, ছোট fix, Claude নিজে করেছে (model `claude-opus-5-6`)

## File

| File | কাজ |
|---|---|
| `main.py` | App চালানোর file |
| `workflow.py` | LangGraph workflow |
| `llm.py` | Ollama connection |
| `calculator.py` | Calculator tool |
| `api.py` | FastAPI backend |
| `test_workflow.py`, `test_api.py`, `test_calculator.py`, `test_tool_selection.py` | Test |
| `README.md` | Setup আর চালানোর নিয়ম |
| `requirements.txt` | Package-এর version |

## Test-এর আসল output

| Prompt | উত্তর | সময় |
|---|---|---|
| What is 2 + 3? | `5` | 22.6 s |
| Capital of Bangladesh? | `Dhaka` | 8.7 s |
| In one sentence, what is an AI agent? | An AI agent is an autonomous system that interacts with its environment to achieve specific goals through decision-making and action execution. | 22.4 s |
| API `/chat`: What is 2 + 3? | `{"response":"5"}` | 33.0 s |
| API `/chat`, সীমা ৩ সেকেন্ড, লম্বা essay | `504`, The model did not respond in time. | 3.7 s |
| API `/chat`: What is 4827.35 * 916 - 12877 / 8? | `4420242.975`, calculator চলেছে | 52.0 s |
| API `/chat`: In which year did Bangladesh become independent? | Bangladesh became independent in 1971. (calculator লাগেনি) | 26.8 s |
| API `/chat`: Use the calculator to work out 144 / (12 - 12). | ... division by zero, which is undefined. | 66.6 s |
| খালি prompt | `Error: The prompt is empty.` | |

## নিজে চালাতে

আগে Start menu থেকে Ollama চালু করুন। তারপর:

```powershell
cd "E:\Agentic AI\agentic-ai-platform"
.\.venv\Scripts\python.exe main.py "আপনার প্রশ্ন"
.\.venv\Scripts\python.exe -m uvicorn api:app --host 127.0.0.1 --port 8000
.\.venv\Scripts\python.exe -m pytest -v -s
```

## জানা সীমাবদ্ধতা

- `qwen3:4b` উত্তরের আগে সবসময় "চিন্তা" করে, তাই ছোট প্রশ্নেও কয়েক সেকেন্ড থেকে এক মিনিটের বেশি লাগতে পারে।
- হিসাবের প্রশ্নে model দুবার চলে, তাই প্রায় এক মিনিট লাগে। কঠিন প্রশ্নে ১২০ সেকেন্ডের সীমা পার হতে পারে।
- Model-এর প্রায় ৩৪% CPU-তে চলে, কারণ VRAM 4 GB।
- Timeout শুধু API-র `/chat`-এ কাজ করে, `main.py`-তে নয়।
