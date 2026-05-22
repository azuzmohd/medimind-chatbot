# 🏥 MediMind — Medical AI Chatbot

A retrieval-augmented medical chatbot with long-term memory, built with Gemma 3, MongoDB Atlas, and Gradio.
Answers health questions grounded in real clinical Q&A data — no hallucinations.

---

## Project Structure

```
rag-chatbot/
├── ingest.py        # One-time: download medical dataset → chunk → embed → store
├── rag_engine.py    # All RAG logic (retrieval, memory, prompting, streaming)
├── app.py           # Gradio UI only — MediMind interface
├── .env             # Your secrets (never commit this)
├── requirements.txt
└── README.md
```

---

## Dataset

**MedAlpaca Medical Meadow MEDIQA** — ~14,000 real medical Q&A pairs from clinical sources.
Auto-downloaded from Hugging Face when you run `python ingest.py`.

Topics covered: symptoms, diagnoses, treatments, medications, lab results, and more.

---

## Setup — Run in Order

### 1. Install dependencies
```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Install & start Ollama
Download from https://ollama.com then:
```bash
ollama pull gemma3
ollama serve                    # Keep this running in a separate terminal
```

### 3. Configure MongoDB
Edit `.env` and fill in your MongoDB Atlas connection string:
```
MONGO_URI=mongodb+srv://<user>:<pass>@<cluster>.mongodb.net/
DB_NAME=medimind_db
CHUNKS_COLLECTION=medical_chunks
MESSAGES_COLLECTION=chat_messages
```

### 4. Ingest the medical dataset
```bash
python ingest.py                  # auto-downloads ~14k medical Q&A pairs
# or use your own file:
python ingest.py --file my_medical_book.pdf
```

### 5. Create Vector Search Indexes in MongoDB Atlas

Go to: **Atlas → your cluster → Atlas Search → Create Search Index → JSON Editor**

**Index 1 — for medical_chunks collection:**
- Collection: `medimind_db.medical_chunks`
- Index name: `vector_index`
```json
{
  "fields": [
    {
      "type": "vector",
      "path": "embedding",
      "numDimensions": 384,
      "similarity": "cosine"
    }
  ]
}
```

**Index 2 — for chat_messages collection:**
- Collection: `medimind_db.chat_messages`
- Index name: `messages_vector_index`
```json
{
  "fields": [
    {
      "type": "vector",
      "path": "embedding",
      "numDimensions": 384,
      "similarity": "cosine"
    }
  ]
}
```

Wait ~2 minutes for indexes to build.

### 6. Launch MediMind
```bash
python app.py
```
Open http://localhost:7860

---

## Verify Everything Works

```bash
# Check chunk count
python -c "
from pymongo import MongoClient; import os; from dotenv import load_dotenv
load_dotenv()
c = MongoClient(os.getenv('MONGO_URI'))
print('Medical chunks:', c.medimind_db.medical_chunks.count_documents({}))
print('Messages:', c.medimind_db.chat_messages.count_documents({}))
"

# Test medical retrieval
python -c "
from rag_engine import retrieve_chunks
results = retrieve_chunks('symptoms of diabetes')
for i, r in enumerate(results): print(f'[{i+1}]', r[:200], '\n')
"
```

---

## Sample Questions to Demo

- "What are the symptoms of diabetes?"
- "How is hypertension treated?"
- "What causes a urinary tract infection?"
- "What is the difference between Type 1 and Type 2 diabetes?"
- "What are common side effects of ibuprofen?"

---

## How It Works

1. **User asks a medical question**
2. Query is embedded → vector search retrieves top-5 relevant medical Q&A chunks
3. Query also vector-searches past messages → relevant earlier context surfaced (long-term memory)
4. Last 20 messages form the sliding-window conversation memory
5. All three combined into a medical-specific prompt sent to Gemma 3
6. Response streams token-by-token into the UI
7. Both user message and assistant response saved to MongoDB with embeddings

---

> ⚠️ MediMind is for educational purposes only. Always consult a qualified healthcare professional for personal medical advice.
