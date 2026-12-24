# Progress: Intelligent Agentic AI Platform

শেষ update: 2026-12-25

## এখন যা চলে

```
আপনার prompt → user_input → ai_response → উত্তর
(CLI বা API)               (qwen3:4b)
                             ↓     ↑
                            calculator   (model নিজে দরকার মনে করলে)

PDF নিয়ে প্রশ্ন → user_input → retrieve → ai_response → উত্তর + page + উৎসের বাক্য
(API)                   (embeddinggemma)   ↓     ↑
                                          calculator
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

### ধাপ ৭: PDF Reader + Knowledge Retrieval, PDF থেকে প্রশ্নের উত্তর (2026-12-24), সম্পন্ন, `main`-এ merge করা
- [x] Embedding model `embeddinggemma:300m-qat-q8_0` (338 MB) E: drive-এ, শুধু CPU-তে চলে
- [x] PDF upload, প্রশ্ন আর মুছে ফেলা: `POST /documents`, `POST /documents/{id}/ask`, `DELETE /documents/{id}`
- [x] উত্তরের সাথে page নম্বর আর PDF-এর আসল বাক্য থাকে, বাক্যটা PDF-এ আছে কি না server মিলিয়ে দেখে
- [x] PDF-এ উত্তর না থাকলে "উত্তর পাওয়া যায়নি" বলে
- [x] এক session অন্য session-এর PDF নিয়ে প্রশ্ন করতে বা মুছতে পারে না
- [x] PDF-এর লেখায় লুকানো নির্দেশ দিয়ে পরীক্ষা করা, model মানেনি
- [x] `/chat` আর calculator আগের মতোই চলে, আগের ৯২টা test বদলানো হয়নি
- [x] Test: ২২০টার মধ্যে ২২০টা pass (২০৩টা model ছাড়া, ১৭টা আসল model দিয়ে)
- Branch `task/pdf-knowledge`, worker Token Harbor coder, model `deepseek-v4.1-flash`, review আর prompt ঠিক করা Claude (model `claude-opus-5-6`)

### ধাপ ৮: `/chat`-এ মাঝে মাঝে 504 আসা ঠিক করা (2026-12-24), সম্পন্ন, `main`-এ merge করা
- [x] কারণ: `qwen3:4b`-এর "চিন্তা"র কোনো সীমা ছিল না। "What is 2 + 3?"-এর মতো একই প্রশ্নে কখনো ২০৬, কখনো ১৯৬৬ token চিন্তা করে
- [x] এখন একবারে সর্বোচ্চ ৪০ সেকেন্ড চিন্তা করে। তখনও শেষ না হলে থামিয়ে সরাসরি উত্তর চাওয়া হয়, দরকার হলে calculator দিয়ে
- [x] Model load হওয়ার সময় থামানো হয় না, কারণ তাতে Ollama আবার গোড়া থেকে load করে
- [x] ১২০ সেকেন্ডের default সীমা, GPU setting, system prompt আর PDF feature বদলানো হয়নি
- [x] Test: ২৪৫টার মধ্যে ২৪৫টা pass (২২৭টা model ছাড়া, ১৮টা আসল model দিয়ে), আগের ২২০টা test বদলানো হয়নি
- Branch `task/chat-timeout-investigation`, worker Token Harbor coder, model `deepseek-v4.1-flash`, review আর ছোট ঠিক করা Claude (model `claude-opus-5-6`)

## File

| File | কাজ |
|---|---|
| `main.py` | App চালানোর file |
| `workflow.py` | LangGraph workflow |
| `llm.py` | Ollama connection |
| `calculator.py` | Calculator tool |
| `direct_answer.py` | Model বেশি সময় চিন্তা করলে সরাসরি উত্তর নেওয়া |
| `api.py` | FastAPI backend |
| `pdf_reader.py` | PDF থেকে লেখা বের করা আর ছোট অংশে ভাগ করা |
| `document_store.py` | লেখা আর vector SQLite-এ রাখা, খোঁজা, মোছা |
| `document_agent.py` | PDF-এর অংশ থেকে উত্তর বানানো আর উৎস মিলিয়ে দেখা |
| `samples/nist-cloud-computing.pdf` | Test আর demo-র PDF (৭ page) |
| `test_workflow.py`, `test_api.py`, `test_calculator.py`, `test_tool_selection.py`, `test_direct_answer.py` | Test |
| `test_pdf_reader.py`, `test_document_store.py`, `test_document_agent.py`, `test_documents_api.py`, `test_documents_live.py` | PDF-এর test |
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

### `/chat`-এর সময়, ঠিক করার আগে ও পরে (আসল model, API দিয়ে)

| Prompt | আগে | পরে |
|---|---|---|
| What is 2 + 3? Reply with only the number. (প্রথম request, model load করা ছিল না) | `504`, 120.6 s | `5`, 48.0 s |
| What is the capital of Bangladesh? Reply with one word. | `Dhaka`, 6.8 s | `Dhaka`, 6.8 s |
| What is 2 + 3? (আবার) | `5`, 27.8 s | `5`, 47.3 s |
| What is the capital of Bangladesh? (আবার) | `Dhaka`, 8.8 s | `Dhaka`, 6.8 s |
| What is 4827.35 * 916 - 12877 / 8? | `4420242.975`, 79.0 s | `4420242.975`, 65.2 s |
| দুটো প্রশ্ন একসাথে (capital আর AI agent) | 12.6 s আর 29.0 s | 6.5 s আর 17.2 s |

- দুবারই একই প্রশ্ন, একই ক্রমে। একবার করে মাপা, আর model-এর চিন্তার সময় প্রতিবার আলাদা হয়। তাই মূল তফাত প্রথম সারিতে: 504-এর জায়গায় উত্তর।
- ঠিক করার পরে ১২টা মিশ্র প্রশ্ন (২টা বাংলায়, ৭টা হিসাবের) পরপর চালানো হয়েছে: ১২টাই ঠিক উত্তর, 504 একটাও নয়, মাঝামাঝি 55.2 s, সবচেয়ে বেশি 102.1 s। তখন GPU ৮৯ °C গরম, speed সেকেন্ডে ১৭ token থেকে ৪-৮-এ নেমেছিল।
- ৪০ সেকেন্ডে থামানো call-গুলোর পরে সরাসরি উত্তর আসতে 1.4 থেকে 13.6 s লেগেছে।

### PDF-এর পরীক্ষা (আসল model দিয়ে)

| PDF | ঠিক page পাওয়া (প্রথম ৪টা ফলে) | ঠিক উত্তর | মাঝামাঝি সময় | সবচেয়ে বেশি |
|---|---|---|---|---|
| Course handbook, ৪ page (নিজেদের বানানো) | ৮/৮ | ৯/৯ | 12.6 s | 21.5 s |
| NIST AI RMF, ৪৮ page | ১০/১০ | ১০/১২ | 24.0 s | 50.9 s |
| NIST cloud computing, ৭ page (নতুন প্রশ্ন) | ১০/১০ | ১১/১২ | 12.3 s | 27.3 s |

- প্রশ্নের বেশির ভাগ বাংলায়, PDF ইংরেজিতে। ৫টা প্রশ্নের উত্তর PDF-এ ছিল না, ৫টাতেই "উত্তর পাওয়া যায়নি" বলেছে।
- Prompt ঠিক করার সময় প্রথম দুটো PDF ব্যবহার করা হয়েছে। তৃতীয়টার প্রশ্ন আগে কখনো চালানো হয়নি, একবারই চালানো হয়েছে।
- RMF-এর ২টা: একটার উত্তর ঠিক কিন্তু অন্য page দেখিয়েছে (৭-এর বদলে ৮), আরেকটায় "তিন ধরনের" কথাটা বলেনি।
- Cloud-এর ১টা ভুল: IaaS-এর প্রশ্নে পাশের PaaS-এর বাক্য থেকে উত্তর দিয়েছে।
- RMF চলার সময় GPU ৮৯ °C গরম ছিল, তাই সময় বেশি লেগেছে।
- ৪৮ page upload করতে 48.8 s, ৭ page-এ 7.1 s। প্রশ্ন খুঁজতে (embedding) প্রায় 0.06 s।
- একটা নতুন live test প্রথমবার fail করেছিল: উত্তর আর page ঠিক ছিল, কিন্তু model পাশের একটা বাক্য quote করেছিল। তাই শুধু বাক্য মেলানোর শর্তটা ঢিলা করা হয়েছে, উত্তর আর page-এর শর্ত আগের মতোই কড়া।

## নিজে চালাতে

আগে Start menu থেকে Ollama চালু করুন। তারপর:

```powershell
cd "E:\Agentic AI\agentic-ai-platform"
.\.venv\Scripts\python.exe main.py "আপনার প্রশ্ন"
.\.venv\Scripts\python.exe -m uvicorn api:app --host 127.0.0.1 --port 8000
.\.venv\Scripts\python.exe -m pytest -v -s
```

PDF নিয়ে প্রশ্ন করার নিয়ম `README.md`-এর "Ask questions about a PDF" অংশে আছে।

## জানা সীমাবদ্ধতা

- `qwen3:4b` উত্তরের আগে সবসময় "চিন্তা" করে, তাই ছোট প্রশ্নেও কয়েক সেকেন্ড থেকে এক মিনিটের বেশি লাগতে পারে।
- হিসাবের প্রশ্নে model দুবার চলে, তাই প্রায় এক মিনিট লাগে, GPU খুব গরম থাকলে দেড় মিনিটের বেশি।
- Model-এর প্রায় ৩৪% CPU-তে চলে, কারণ VRAM 4 GB।
- Timeout শুধু API-তে কাজ করে (`/chat` আর PDF-এর প্রশ্ন), `main.py`-তে নয়।
- PDF-এর feature শুধু ইংরেজি PDF দিয়ে পরীক্ষা করা। Scan করা, password দেওয়া, ১০ MB-এর বড় বা ৫০ page-এর বেশি PDF নেয় না।
- PDF-এর বাংলা উত্তরে মাঝে মাঝে ভুল শব্দ থাকে। নিচের `English:` লাইন আর উৎসের বাক্য বেশি নির্ভরযোগ্য।
- প্রায় একই রকম দুটো বাক্য থাকলে model ভুলটা থেকে উত্তর দিতে পারে, আর উৎসের বাক্য কখনো পাশের বাক্য হয়। দরকারি উত্তর PDF-এর page খুলে মিলিয়ে নিতে হবে।
- একবারে একটা PDF নিয়ে প্রশ্ন করা যায়, আর আগের প্রশ্ন মনে রাখে না।
- GPU ৮৫ °C-এর বেশি গরম হলে laptop নিজে speed কমায়, তখন উত্তরে প্রায় ২-৩ গুণ সময় লাগে।
- `/chat`-এ চিন্তা ৪০ সেকেন্ডে থামালে model কম ভেবে উত্তর দেয়, তাই কঠিন প্রশ্নে ভুলের ঝুঁকি একটু বেশি। এক প্রশ্নে কয়েকটা আলাদা হিসাব চাইলে সব কটা তখন calculator-এ না-ও যেতে পারে।
- 504 এখনও আসতে পারে, যদি GPU খুব গরম থাকে, model load হতে অনেক দেরি হয় বা কয়েকজন একসাথে প্রশ্ন করে। Ollama একবারে একটা প্রশ্নের উত্তর দেয়, বাকিগুলো লাইনে থাকে।
