"""
app.py — MediMind UI (Gradio 6.0+). All RAG logic lives in rag_engine.py.

Gradio 6.0 uses messages format for chat history:
  [{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]
instead of the old [[user, bot], ...] pairs format.
"""

import uuid
import gradio as gr
from rag_engine import stream_response


SUGGESTIONS = [
    "What are the symptoms of diabetes?",
    "How is hypertension treated?",
    "What causes a urinary tract infection?",
]


# ── Helpers ───────────────────────────────────────────────────────────────────

def format_history(prompt_log: list) -> str:
    if not prompt_log:
        return "*No questions yet.*"
    return "\n\n".join(f"**{i+1}.** {q}" for i, q in enumerate(prompt_log))


def clear_chat():
    return [], str(uuid.uuid4()), [], "*No questions yet.*"


# ── Chat handler (Gradio 6.0 messages format) ─────────────────────────────────

def chat(user_msg: str, history: list, session_id: str, prompt_log: list):
    """
    history is a list of dicts: [{"role": "user"|"assistant", "content": "..."}]
    Yields (history, session_id, prompt_log, history_display).
    """
    if not user_msg.strip():
        yield history, session_id, prompt_log, format_history(prompt_log)
        return

    # Build recent_msgs for RAG engine (last 20 messages)
    recent_msgs = [
        {"role": m["role"], "content": m["content"]}
        for m in history[-20:]
    ]

    # Add user message to history
    history = history + [{"role": "user", "content": user_msg}]
    prompt_log = prompt_log + [user_msg]

    # Add empty assistant message to stream into
    history = history + [{"role": "assistant", "content": ""}]

    # Stream tokens
    for token in stream_response(user_msg, recent_msgs, session_id):
        history[-1]["content"] += token
        yield history, session_id, prompt_log, format_history(prompt_log)


# ── Gradio UI ─────────────────────────────────────────────────────────────────

CSS = """
    footer { display: none !important; }
"""

with gr.Blocks(title="MediMind — Medical AI Assistant") as demo:

    # ── State ─────────────────────────────────────────────────────────────────
    session_id = gr.State(str(uuid.uuid4()))
    prompt_log = gr.State([])

    # ── Header ────────────────────────────────────────────────────────────────
    gr.Markdown(
        """
        # 🏥 MediMind
        ### Your AI Medical Knowledge Assistant
        *Grounded in clinical Q&A data · Long-term memory · Session history*
        """
    )
    gr.Markdown(
        "⚠️ **Disclaimer:** MediMind provides general medical information only. "
        "Always consult a qualified healthcare professional for personal medical advice."
    )

    # ── Main layout ───────────────────────────────────────────────────────────
    with gr.Row():

        # Left — chat area
        with gr.Column(scale=3):
            chatbot = gr.Chatbot(
                label="MediMind Chat",
                height=460,
                
            )

            with gr.Row():
                sug_btn1 = gr.Button(SUGGESTIONS[0], size="sm")
                sug_btn2 = gr.Button(SUGGESTIONS[1], size="sm")
                sug_btn3 = gr.Button(SUGGESTIONS[2], size="sm")

            with gr.Row():
                msg_box  = gr.Textbox(
                    placeholder="e.g. What are the symptoms of high blood pressure?",
                    label="Your question",
                    scale=5,
                )
                send_btn = gr.Button("Ask ➤", variant="primary", scale=1)

            clear_btn = gr.Button("🗑 Clear conversation", variant="secondary")

        # Right — history panel
        with gr.Column(scale=1):
            gr.Markdown("### 📜 Session History")
            history_display = gr.Markdown(value="*No questions yet.*")
            gr.Markdown(
                "---\n**💡 Tip:** MediMind remembers relevant things "
                "you mentioned earlier in the conversation."
            )

    # ── Event wiring ──────────────────────────────────────────────────────────
    shared_inputs  = [msg_box, chatbot, session_id, prompt_log]
    shared_outputs = [chatbot, session_id, prompt_log, history_display]

    send_btn.click(
        fn=chat, inputs=shared_inputs, outputs=shared_outputs
    ).then(fn=lambda: "", outputs=msg_box)

    msg_box.submit(
        fn=chat, inputs=shared_inputs, outputs=shared_outputs
    ).then(fn=lambda: "", outputs=msg_box)

    clear_btn.click(fn=clear_chat,
        outputs=[chatbot, session_id, prompt_log, history_display])

    # Suggestion buttons
    def suggest0(h, s, p): yield from chat(SUGGESTIONS[0], h, s, p)
    def suggest1(h, s, p): yield from chat(SUGGESTIONS[1], h, s, p)
    def suggest2(h, s, p): yield from chat(SUGGESTIONS[2], h, s, p)

    sug_btn1.click(fn=suggest0, inputs=[chatbot, session_id, prompt_log], outputs=shared_outputs)
    sug_btn2.click(fn=suggest1, inputs=[chatbot, session_id, prompt_log], outputs=shared_outputs)
    sug_btn3.click(fn=suggest2, inputs=[chatbot, session_id, prompt_log], outputs=shared_outputs)

    # ── Footer ────────────────────────────────────────────────────────────────
    gr.Markdown(
        "_Powered by Gemma 3 via Ollama · Embeddings: all-MiniLM-L6-v2 · "
        "Dataset: MedAlpaca Medical Meadow MEDIQA · Vector DB: MongoDB Atlas_"
    )


if __name__ == "__main__":
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,
        show_error=True,
        theme=gr.themes.Soft(),
        css=CSS,
    )
