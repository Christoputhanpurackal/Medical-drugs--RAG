# 🏥 Medical Drug RAG API

An AI-powered Medical Drug Information System built using:

- ⚡ FastAPI (Backend API)
- 🧠 Ollama (Llama3 – Local LLM)
- 🔎 FAISS (Vector Database)
- 🤗 HuggingFace Embeddings
- 🌍 Multilingual Support
- 📚 Hybrid Retrieval (Local Dataset + Wikipedia Fallback)

---

## 🚀 Project Overview

This project allows users to query drug information such as:

- What the medicine is used for
- How it works
- Common side effects
- How to take it
- Important precautions

The system uses Retrieval-Augmented Generation (RAG):

1. Searches local drug dataset
2. Applies fuzzy matching & brand mapping
3. Falls back to Wikipedia if needed
4. Generates structured answers using Llama3
5. Returns multilingual responses with confidence score

---

## 🧠 System Architecture

User / Postman / Frontend  
⬇  
FastAPI Backend  
⬇  
Hybrid RAG Engine  
⬇  
FAISS Vector Search  
⬇  
Ollama (Llama3 Local Model)

---

## 📂 Project Structure


medical-drug-rag-api/
│
├── api.py # FastAPI backend
├── main_rag.py # RAG logic
├── DrugData.csv # Drug dataset
├── requirements.txt
└── README.md


---

## ⚙️ Installation Guide

### 1️⃣ Clone Repository

```bash
git clone https://github.com/YOUR_USERNAME/medical-drug-rag-api.git
cd medical-drug-rag-api
2️⃣ Create Virtual Environment
python -m venv rag_env

Activate:

Windows

rag_env\Scripts\activate

Mac/Linux

source rag_env/bin/activate
3️⃣ Install Dependencies
pip install -r requirements.txt
4️⃣ Install Ollama

Download from:

https://ollama.com

Pull Llama3 model:

ollama pull llama3

Test:

ollama run llama3
▶️ Run the API
python -m uvicorn api:app --reload

Server runs at:

http://127.0.0.1:8000
📘 API Documentation (Swagger)

Open in browser:

http://127.0.0.1:8000/docs
📩 Example API Request

POST /ask

{
  "query": "Why is paracetamol used?"
}
📤 Example Response
{
  "answer": "Structured medical explanation...",
  "confidence": 1.0
}
🌍 Multilingual Support

Supports:

English

Malayalam

Hindi

Other languages via auto translation

Example Malayalam Query:

പാരസിറ്റമോൾ എന്തിന് ഉപയോഗിക്കുന്നു?

Roman Malayalam:

paracetamol enthinanu use cheyune
🔍 Features

✔ Exact Drug Matching
✔ Brand Name Mapping (Dolo → Paracetamol)
✔ Fuzzy Matching
✔ Wikipedia Fallback
✔ Confidence Scoring
✔ Local LLM (No OpenAI API Required)
✔ Fully Offline Inference
✔ Structured Medical Response Format
✔ FastAPI Production Backend

⚠️ Disclaimer

This system is for educational purposes only.
Always consult a licensed physician before taking any medication.