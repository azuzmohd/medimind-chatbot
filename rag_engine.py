"""
rag_engine.py — MediMind
All RAG logic: retrieval, memory, prompt building, LLM streaming.
No UI code lives here.
"""

import os
import datetime
from dotenv import load_dotenv
from pymongo import MongoClient
from sentence_transformers import SentenceTransformer
import ollama

load_dotenv()

# ── MongoDB setup ─────────────────────────────────────────────────────────────
client       = MongoClient(os.getenv("MONGO_URI"))
db           = client[os.getenv("DB_NAME")]
chunks_col   = db[os.getenv("CHUNKS_COLLECTION")]
messages_col = db[os.getenv("MESSAGES_COLLECTION")]

# ── Embedding model (must match ingest.py) ────────────────────────────────────
print("[MediMind] Loading embedding model...")
embedder = SentenceTransformer("all-MiniLM-L6-v2")


# ── Core helpers ───────────────────────────────────────────────────────────────

def embed(text: str) -> list:
    return embedder.encode(text).tolist()


# Words that signal a follow-up question referring to a previous topic
FOLLOWUP_WORDS = {"it", "this", "that", "they", "them", "its", "these", "those"}

def is_followup(query: str) -> bool:
    """True if query is short and contains a pronoun referring to a prior topic."""
    words = query.lower().strip("?. ").split()
    return len(words) <= 7 and bool(set(words) & FOLLOWUP_WORDS)


def get_last_user_message(recent_msgs: list) -> str:
    """Return the most recent user message to resolve follow-up references."""
    for m in reversed(recent_msgs):
        if m.get("role") == "user":
            return m.get("content", "")
    return ""


def build_search_query(query: str, recent_msgs: list) -> str:
    """
    For follow-up questions like 'What causes it?', expand the query
    with the last user topic so vector search finds the right chunks.
    e.g. 'What causes it?' + last topic 'symptoms of diabetes'
      -> 'What causes diabetes?'
    """
    if is_followup(query) and recent_msgs:
        last = get_last_user_message(recent_msgs)
        if last:
            return f"{query} {last}"
    return query


def retrieve_chunks(query: str, k: int = 5) -> list:
    """Vector-search the medical knowledge base for the k most relevant chunks."""
    try:
        results = chunks_col.aggregate([
            {
                "$vectorSearch": {
                    "index":         "vector_index",
                    "path":          "embedding",
                    "queryVector":   embed(query),
                    "numCandidates": 100,
                    "limit":         k,
                }
            },
            {"$project": {"text": 1, "_id": 0}}
        ])
        return [r["text"] for r in results]
    except Exception as e:
        print(f"[retrieve_chunks] error: {e}")
        return []


def retrieve_past_messages(query: str, session_id: str, k: int = 3) -> list:
    """
    Long-term memory: vector-search past messages in this session.
    Skips if fewer than 5 messages exist (not enough history yet).
    """
    try:
        count = messages_col.count_documents({"session_id": session_id})
        if count <= 4:
            return []

        results = list(messages_col.aggregate([
            {
                "$vectorSearch": {
                    "index":         "messages_vector_index",
                    "path":          "embedding",
                    "queryVector":   embed(query),
                    "numCandidates": 50,
                    "limit":         20,
                }
            },
            {"$project": {"role": 1, "content": 1, "session_id": 1, "_id": 0}}
        ]))

        filtered = [
            f"{r['role'].upper()}: {r['content']}"
            for r in results
            if r.get("session_id") == session_id
        ]
        return filtered[:k]

    except Exception as e:
        print(f"[retrieve_past_messages] error: {e}")
        return []


def save_message(session_id: str, role: str, content: str):
    """Persist a message with embedding and timestamp for future recall."""
    messages_col.insert_one({
        "session_id": session_id,
        "role":       role,
        "content":    content,
        "embedding":  embed(content),
        "timestamp":  datetime.datetime.utcnow(),
    })


def build_prompt(
    query:       str,
    chunks:      list,
    recent_msgs: list,
    past_msgs:   list,
) -> str:
    """Assemble the full MediMind prompt."""

    knowledge = "\n\n---\n\n".join(chunks) if chunks else "No relevant medical context found."
    recalled  = "\n".join(past_msgs) if past_msgs else "Nothing relevant recalled."

    history_lines = []
    for m in recent_msgs:
        history_lines.append(f"{m.get('role','user').upper()}: {m.get('content','')}")
    history = "\n".join(history_lines) if history_lines else "No previous messages."

    # For follow-up questions, explicitly tell the model what topic is being referred to
    followup_note = ""
    if is_followup(query):
        last_topic = get_last_user_message(recent_msgs)
        if last_topic:
            followup_note = (
                f"\n⚠️ FOLLOW-UP DETECTED: The user said \"{query}\". "
                f"This refers to their previous question: \"{last_topic}\". "
                f"Answer specifically about THAT topic only.\n"
            )

    return f"""You are MediMind, a knowledgeable medical assistant trained on clinical \
question-answer data. Provide clear, accurate medical information based on the context below.

Guidelines:
- Use the Medical Knowledge Base as your primary source
- ALWAYS check the conversation history to understand what "it", "this", or "that" refers to
- If context doesn't cover the question, say so honestly
- Always advise users to consult a real doctor for personal medical decisions
- Explain medical terms in plain language
{followup_note}
## Medical Knowledge Base (most relevant context):
{knowledge}

## Recalled Past Conversation (long-term memory):
{recalled}

## Recent Conversation (last 20 messages):
{history}

USER: {query}
MEDIMIND:"""


# ── Main streaming entry point ─────────────────────────────────────────────────

def stream_response(query: str, recent_msgs: list, session_id: str):
    """
    Full RAG pipeline — yields tokens for streaming.

    1. Save user message
    2. Expand query if follow-up (e.g. 'What causes it?' → 'What causes diabetes?')
    3. Retrieve top-5 medical chunks using expanded query
    4. Retrieve long-term memory (past messages)
    5. Build prompt and stream Gemma 3 response
    6. Save assistant response
    """
    save_message(session_id, "user", query)

    # Expand follow-up queries before searching
    search_query = build_search_query(query, recent_msgs)

    chunks    = retrieve_chunks(search_query, k=5)
    past_msgs = retrieve_past_messages(query, session_id, k=3)
    prompt    = build_prompt(query, chunks, recent_msgs, past_msgs)

    full_response = ""
    for part in ollama.chat(
        model="gemma3",
        messages=[{"role": "user", "content": prompt}],
        stream=True,
    ):
        token = part["message"]["content"]
        full_response += token
        yield token

    save_message(session_id, "assistant", full_response)