# Demo script (প্রায় ৭ মিনিট)

## Demo-র ৩০ মিনিট আগে

1. **Charger লাগান।** Battery-তে GPU অনেক ধীর হয়ে যায়, উত্তর ২-৩ গুণ দেরিতে আসে।
2. Laptop শক্ত, সমান জায়গায় রাখুন, যাতে গরম কম হয়।
3. VPN, game আর বাড়তি browser tab বন্ধ করুন।
4. Start menu থেকে Ollama চালু করুন। Taskbar-এ একটাই Ollama icon থাকবে।
5. PowerShell-এ server চালু করুন, আর এই window-টা খোলা রাখুন:

```powershell
cd "E:\Agentic AI\agentic-ai-platform"
.\.venv\Scripts\python.exe -m uvicorn api:app --host 127.0.0.1 --port 8000
```

6. Browser-এর InPrivate window-তে `http://127.0.0.1:8000` খুলুন, যাতে কোনো extension page-এর উপরে কিছু না দেখায়। উপরে সবুজ **Online** দেখাবে।
7. একবার `Hello!` লিখে পাঠান। প্রথম উত্তরে model load হয়, তাই ৩০-৬০ সেকেন্ড লাগতে পারে।
8. **New chat** চাপুন। এখন আপনি তৈরি।

## Demo

| ধাপ | কী লিখবেন বা করবেন | কী দেখা যাবে | কী বলবেন |
|---|---|---|---|
| 1 | `My name is Kafi.` | Nice to meet you, Kafi! | "নামটা একটু পরে আবার জিজ্ঞেস করব।" |
| 2 | `What is 15% of 240?` | 36, নিচে Calculator-এর হিসাব | "Agent নিজেই calculator বেছে নিয়েছে। গণনা model করেনি, করেছে calculator।" |
| 3 | `Now divide that by 6.` | 6, হিসাব `36 / 6` | "that মানে আগের ৩৬। আগের কথা মনে আছে বলেই বুঝেছে।" |
| 4 | `A shop sells pens for 12.5 taka each. I buy 36 and get 40 taka off. How much do I pay?` | 410 taka, দুই ধাপের **Plan** | "এটাই planner: এক প্রশ্ন ভেঙে দুই ধাপ, দ্বিতীয়টায় প্রথমটার ফল লাগে।" |
| 5 | **Upload PDF** চেপে `samples\nist-cloud-computing.pdf` দিন | ৭ page, কয়েক সেকেন্ডে upload | "PDF এই laptop-এর বাইরে যায় না।" |
| 6 | `Who is a private cloud provisioned for?` | উত্তর, **Source: page 7** আর মূল বাক্য | "Page আর বাক্যটা program নিজে PDF-এ খুঁজে মিলিয়ে নেয়।" |
| 7 | `And a community cloud?` | Community cloud-এর উত্তর, page 7 | "ছোট follow-up প্রশ্নও বোঝে।" |
| 8 | `ব্যবহারকারী নিজে নিজে, কোনো মানুষের সাহায্য ছাড়া কীভাবে সার্ভার নিতে পারে?` | বাংলা উত্তর, English লাইন, page 6 | "প্রশ্ন বাংলায়, PDF ইংরেজিতে।" |
| 9 | `How many essential characteristics does the cloud model have? Multiply that number by 25.` | Plan: document, তারপর calculator; 125 | "দুটো আলাদা tool একই প্রশ্নে।" |
| 10 | `What is my name?` | Your name is Kafi. | "এতগুলো প্রশ্নের পরেও মনে আছে।" |
| 11 | **New chat** চেপে আবার `What is my name?` | নাম জানে না | "নতুন session আগেরটার কিছু দেখে না।" |

## যে প্রশ্ন demo-তে করবেন না

- RUET, স্থানীয় মানুষ বা সাম্প্রতিক ঘটনা নিয়ে সাধারণ প্রশ্ন। Model ছোট, পরীক্ষায় সে RUET-কে ভারতের বলেছে।
- PDF-এর পুরো সারাংশ বা লম্বা তালিকা। এক বাক্যে উত্তর আছে, এমন প্রশ্ন সবচেয়ে ভালো কাজ করে।
- Scan করা (ছবির) PDF।

## কিছু ভুল হলে

| যা দেখবেন | কী করবেন |
|---|---|
| লাল **Offline** | Server-এর PowerShell window বন্ধ হয়েছে। ৫ নম্বর ধাপ আবার করুন। |
| `Cannot reach Ollama` | Start menu থেকে Ollama চালু করুন, তারপর **Retry**। |
| উত্তর আসতে দেরি | অপেক্ষা করুন, page-এ সেকেন্ড গোনে। ১২০ সেকেন্ডে না এলে error আসবে, তখন **Retry**। |
| ভুল বা অদ্ভুত উত্তর | লুকাবেন না: "ছোট model, তাই এমন হয়; report-এ লেখা আছে।" তারপর পরের ধাপে যান। |
| একেবারেই না চললে | Report-এর screenshot (Section 7.5) বা `docs\images`-এর ছবি দেখিয়ে বুঝিয়ে দিন। |

## সম্ভাব্য প্রশ্ন আর ছোট উত্তর

- **ChatGPT থেকে আলাদা কী?** সব local, document বাইরে যায় না; হিসাব আসল calculator করে; PDF-এর উত্তরের উৎস যাচাই করা হয়।
- **ChromaDB বা FAISS নেই কেন?** একটা PDF-এ সর্বোচ্চ ৪০০ অংশ। SQLite থেকে সব মিলিয়ে দেখতেও প্রায় ০.০৬ সেকেন্ড লাগে, তাই বাড়তি database দরকার হয়নি।
- **LangGraph কেন?** প্রতিটা ধাপ আলাদা node, তাই ধাপগুলো দেখা যায় আর আলাদা করে test করা যায়।
- **Agent ভুল করলে?** যা যাচাই করা যায়, program যাচাই করে: calculator-এর ফল আর PDF-এর বাক্য। সাধারণ জ্ঞানের উত্তর যাচাই হয় না।
- **Security?** প্রতিটা session-এর আলাদা গোপন key, `eval` নেই, PDF-এর লেখাকে নির্দেশ হিসেবে ধরা হয় না। User account নেই, তাই network-এ খোলা উচিত নয়।
