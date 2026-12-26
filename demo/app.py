"""
Bilingual (Urdu / English) chat demo for the CS 417 semester project.

Loads the fine-tuned model from Hugging Face and serves a Streamlit chat UI that
answers in the language of the question. Run locally from the repo root with:

    streamlit run demo/app.py

The model is `alyanmemon/qwen2.5-0.5b-urdu-en` (Qwen2.5-0.5B -> grafted tokenizer ->
CPT on Urdu+English -> SFT). On a machine with a CUDA GPU it uses the GPU; otherwise it
falls back to CPU (slower, but fine for short replies).

Look and feel: the theme (colours, self-hosted Inter + Noto Nastaliq Urdu fonts) lives
in .streamlit/config.toml at the repo root; the layout CSS is in APP_CSS below.
"""
from __future__ import annotations

import os
import torch
import streamlit as st
from transformers import AutoModelForCausalLM, AutoTokenizer

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
MODEL_ID = os.environ.get("MODEL_ID", "alyanmemon/qwen2.5-0.5b-urdu-en")
# Optional local copy to load instead (e.g. a bf16 conversion on a low-memory machine);
# the UI still shows and links MODEL_ID.
MODEL_PATH = os.environ.get("MODEL_PATH", MODEL_ID)
SYSTEM_PROMPT = (
    "You are a helpful bilingual assistant that answers in the language of the question."
)

EXAMPLES = [
    ("Urdu", "پاکستان کا دارالحکومت کون سا ہے؟"),
    ("Urdu", "پانی بچانے کے دو طریقے بتائیں۔"),
    ("English", "What is the capital of Pakistan?"),
    ("English", "Give two benefits of drinking water."),
    ("Urdu", "Translate to English: میں آج اسکول جا رہا ہوں۔"),
    ("English", "Explain photosynthesis in one sentence."),
]

# ---------------------------------------------------------------------------
# Styling (layout only; colours and fonts come from .streamlit/config.toml)
# ---------------------------------------------------------------------------
APP_CSS = """
<style>
:root {
  --ink: #111827;
  --ink-soft: #374151;
  --muted: #6B7280;
  --muted-strong: #4B5563;
  --line: #E5E7EB;
  --line-strong: #D1D5DB;
  --accent: #2563EB;
  --accent-hover: #1D4ED8;
  --bubble: #F3F4F6;
  --column: 48.75rem;  /* 780px reading column shared by the log and the input */
}
::selection { background: #DBEAFE; color: var(--ink); }

/* ---------- page chrome ---------- */
[data-testid="stDecoration"] { display: none; }
[data-testid="stMainBlockContainer"],
[data-testid="stBottomBlockContainer"] {
  max-width: calc(var(--column) + 3rem);
  padding-left: 1.5rem;
  padding-right: 1.5rem;
}
[data-testid="stMainBlockContainer"] { padding-top: 2.25rem; padding-bottom: 1.5rem; }
[data-testid="stBottom"] > div { background: #FFFFFF; }
[data-testid="stBottomBlockContainer"] { padding-top: 0.75rem; padding-bottom: 1.75rem; }

/* ---------- header ---------- */
/* the title stays pinned at the top while the conversation scrolls beneath it */
[data-testid="stLayoutWrapper"]:has(> .st-key-hero) {
  position: sticky; top: 0; z-index: 20;
  margin-top: -2.25rem; padding: 2.25rem 0 1rem;
  background: #FFFFFF;
}
[data-testid="stLayoutWrapper"]:has(> .st-key-hero)::after {
  content: ""; position: absolute; left: 0; right: 0; top: 100%; height: 1rem;
  background: linear-gradient(#FFFFFF, rgba(255, 255, 255, 0));
  pointer-events: none;
}
.st-key-hero { gap: 0.25rem; margin-bottom: 0.75rem; text-align: center; }
/* Streamlit pulls headings up with a -1rem bottom margin; undo it so the subtitle clears the title */
.st-key-hero [data-testid="stHeading"] [data-testid="stMarkdownContainer"] { margin-bottom: 0; }
.st-key-hero h1 {
  font-size: 1.5rem; font-weight: 650; line-height: 1.3; letter-spacing: -0.015em;
  text-align: center; padding: 0;
}
.st-key-hero [data-testid="stCaptionContainer"] { text-align: center; }
.st-key-hero [data-testid="stCaptionContainer"] p { font-size: 0.9375rem; color: var(--muted); }

/* captions: Streamlit fades them to 60%; keep full strength for contrast */
[data-testid="stCaptionContainer"] { opacity: 1; }

/* ---------- example prompts ---------- */
.st-key-examples { gap: 0.75rem; }
.st-key-examples > div:first-child [data-testid="stMarkdownContainer"] { margin-bottom: 0; }
.st-key-examples > div:first-child p {
  color: var(--muted); font-size: 0.75rem; font-weight: 600; letter-spacing: 0.04em;
  text-transform: uppercase; margin: 0 0 0.25rem;
}
.st-key-examples [data-testid="stHorizontalBlock"] { gap: 0.75rem; }
.st-key-examples [data-testid="stColumn"] > div { gap: 0.75rem; }
[class*="st-key-ex"] button {
  display: block;
  min-height: 0;
  padding: 0.75rem 1rem 0.8rem;
  background: #FFFFFF;
  border: 1px solid var(--line);
  border-radius: 12px;
  color: var(--ink);
  transition: background-color 150ms ease-out, border-color 150ms ease-out;
}
[class*="st-key-ex"] button > div,
[class*="st-key-ex"] button > div > span { display: block; width: 100%; }
/* the language tag sits on its own line; the prompt below takes its own direction */
[class*="st-key-ex"] button p {
  margin: 0; font-size: 0.9375rem; line-height: 1.6;
  unicode-bidi: plaintext; text-align: start;
}
[class*="st-key-ex"] button p strong {
  display: block; direction: ltr; text-align: left;
  font-size: 0.75rem; font-weight: 600; letter-spacing: 0.02em;
  color: var(--muted); margin-bottom: 0.125rem;
}
[class*="st-key-ex"] button:hover { background: #F9FAFB; border-color: var(--line-strong); color: var(--ink); }
[class*="st-key-ex"] button:focus-visible { outline: 2px solid var(--accent); outline-offset: 2px; }

/* ---------- chat log: no avatars, user on the right in the accent, assistant in grey ---------- */
[data-testid="stChatMessage"] { background: transparent; padding: 0; gap: 0; justify-content: flex-start; }
[data-testid="stChatMessageAvatarUser"],
[data-testid="stChatMessageAvatarAssistant"],
[data-testid="stChatMessageAvatarCustom"] { display: none; }
[data-testid="stChatMessageContent"] {
  flex: 0 1 auto;
  width: auto;
  max-width: 80%;
  margin: 0 auto 0 0;
  padding: 0.75rem 1rem;
  border-radius: 18px;
  background: var(--bubble);
  color: var(--ink);
}
[data-testid="stChatMessageContent"] [data-testid="stMarkdownContainer"] { margin-bottom: 0; }
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) [data-testid="stChatMessageContent"] {
  margin: 0 0 0 auto;
  background: var(--accent);
  color: #FFFFFF;
}
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) [data-testid="stChatMessageContent"] * { color: #FFFFFF; }
[data-testid="stChatMessageContent"] p { margin: 0 0 0.5rem; line-height: 1.6; }
[data-testid="stChatMessageContent"] p:last-child { margin-bottom: 0; }

/* script-aware text: Urdu right-to-left in Nastaliq, English with mixed-script safety */
[class*="st-key-msg-ur"] p, [class*="st-key-msg-ur"] li {
  direction: rtl; text-align: right; font-size: 1.1875rem; line-height: 2.1;
}
[class*="st-key-msg-en"] p, [class*="st-key-msg-en"] li { unicode-bidi: plaintext; }

/* ---------- chat input: 56px field, compact send button inset 12px from the edge ---------- */
[data-testid="stChatInput"] { border-radius: 16px; }
[data-testid="stChatInput"] > div {
  position: relative;
  min-height: 3.5rem;
  align-items: center;
  padding: 0 0 0 1.125rem;
  background: #FFFFFF;
  border: 1px solid var(--line-strong);
  border-radius: 16px;
  box-shadow: 0 2px 6px rgba(17, 24, 39, 0.06);
}
[data-testid="stChatInput"] > div:focus-within { border-color: #93C5FD; box-shadow: 0 0 0 3px rgba(37, 99, 235, 0.12); }
[data-testid="stChatInput"] > div div { background: transparent; }
[data-testid="stChatInput"] textarea {
  padding: 0.9rem 3.75rem 0.9rem 0;
  line-height: 1.5;
  unicode-bidi: plaintext;
}
[data-testid="stChatInput"] textarea::placeholder { color: var(--muted); opacity: 1; }
[data-testid="stChatInput"] > div > div:has(> [data-testid="stChatInputSubmitButton"]) {
  position: absolute; right: 0.75rem; top: 50%; transform: translateY(-50%);
  margin: 0; height: auto;
}
[data-testid="stChatInputSubmitButton"] {
  width: 2rem; height: 2rem; min-width: 0; padding: 0;
  display: grid; place-items: center;
  background: var(--accent); border-radius: 9px;
  transition: background-color 150ms ease-out;
}
[data-testid="stChatInputSubmitButton"] svg { width: 1.125rem; height: 1.125rem; color: #FFFFFF; fill: #FFFFFF; }
[data-testid="stChatInputSubmitButton"]:hover { background: var(--accent-hover); }
[data-testid="stChatInputSubmitButton"]:disabled { background: var(--line); }
[data-testid="stChatInputSubmitButton"]:disabled svg { color: #9CA3AF; fill: #9CA3AF; }

/* ---------- sidebar ---------- */
[data-testid="stSidebarHeader"] { height: 2.5rem; padding-top: 0.75rem; padding-bottom: 0; }
[data-testid="stSidebarUserContent"] { padding: 0.75rem 0 1.5rem; }
[data-testid="stSidebarUserContent"] > div > [data-testid="stVerticalBlock"] {
  min-height: calc(100vh - 4.75rem); gap: 0.75rem;
}
[data-testid="stSidebar"] [data-testid="stHeading"] [data-testid="stMarkdownContainer"] { margin-bottom: 0; }
[data-testid="stSidebar"] h3 {
  font-size: 0.75rem; font-weight: 600; letter-spacing: 0.04em; text-transform: uppercase;
  color: var(--muted); padding: 0;
}
.sb-card {
  background: #FFFFFF; border: 1px solid var(--line); border-radius: 12px;
  font-size: 0.8125rem; line-height: 1.5; color: var(--ink-soft);
}
.sb-card a {
  display: block; padding: 0.75rem 0.875rem;
  color: var(--accent-hover); font-weight: 600; font-size: 0.875rem; text-decoration: none;
  border-bottom: 1px solid var(--line);
}
.sb-card a:hover { text-decoration: underline; text-underline-offset: 2px; }
.sb-card dl { margin: 0; padding: 0.75rem 0.875rem; display: grid; gap: 0.625rem; }
.sb-card dt { font-size: 0.6875rem; font-weight: 600; letter-spacing: 0.04em; text-transform: uppercase; color: var(--muted); }
.sb-card dd { margin: 0.125rem 0 0; font-size: 0.8125rem; line-height: 1.5; color: var(--ink); }
.sb-card .nowrap { white-space: nowrap; }
[data-testid="stSidebar"] [data-testid="stExpander"] details {
  background: #FFFFFF; border-color: var(--line); border-radius: 12px;
}
[data-testid="stSidebar"] [data-testid="stExpander"] summary { padding: 0.75rem 0.875rem; }
[data-testid="stSidebar"] [data-testid="stExpander"] summary p { font-size: 0.875rem; font-weight: 600; color: var(--ink-soft); }
[data-testid="stLayoutWrapper"]:has(> .st-key-clear), .st-key-clear { margin-top: auto; }
.st-key-clear button { font-size: 0.875rem; font-weight: 500; border-color: var(--line-strong); background: #FFFFFF; color: var(--ink-soft); }
.st-key-clear button:hover { border-color: var(--muted); background: #F3F4F6; color: var(--ink); }

@media (max-width: 640px) {
  [data-testid="stMainBlockContainer"] { padding-top: 4rem; padding-left: 1rem; padding-right: 1rem; }
  [data-testid="stLayoutWrapper"]:has(> .st-key-hero) { margin-top: -4rem; padding-top: 4rem; }
  [data-testid="stBottomBlockContainer"] { padding-left: 1rem; padding-right: 1rem; padding-bottom: 1rem; }
  [data-testid="stChatMessageContent"] { max-width: 88%; }
}
</style>
"""


def is_urdu(text: str) -> bool:
    """True when Arabic-script letters outnumber Latin ones (decides RTL layout)."""
    arabic = sum(1 for c in text if "\u0600" <= c <= "\u06FF" or "\u0750" <= c <= "\u077F")
    latin = sum(1 for c in text if c.isascii() and c.isalpha())
    return arabic > latin


def render_text(text: str, key: str) -> None:
    """Show a chat message body with the right script direction."""
    script = "ur" if is_urdu(text) else "en"
    with st.container(key=f"msg-{script}-{key}"):
        st.markdown(text)


# ---------------------------------------------------------------------------
# Model loading (cached so it happens once per session)
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading model from Hugging Face ...")
def load_model(model_id: str):
    # half precision halves memory (about 1 GB instead of 2 GB): fp16 on GPU,
    # bf16 on CPU, where fp16 matmuls are poorly supported
    dtype = torch.float16 if torch.cuda.is_available() else torch.bfloat16
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    # device_map="auto" lets accelerate place the model on GPU when present, else CPU.
    try:
        model = AutoModelForCausalLM.from_pretrained(
            model_id, dtype=dtype, device_map="auto")
    except TypeError:
        # older transformers names this argument torch_dtype instead of dtype
        model = AutoModelForCausalLM.from_pretrained(
            model_id, torch_dtype=dtype, device_map="auto")
    model.eval()
    return model, tokenizer


def generate_reply(model, tokenizer, messages, max_new_tokens, temperature,
                   top_p, repetition_penalty):
    """Run one chat turn and return the assistant text."""
    encoded = tokenizer.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True, return_tensors="pt"
    )
    # transformers returns a BatchEncoding here; pull out the input_ids tensor.
    ids = (encoded if isinstance(encoded, torch.Tensor) else encoded["input_ids"]).to(model.device)

    do_sample = temperature > 0
    gen_kwargs = dict(
        max_new_tokens=max_new_tokens,
        do_sample=do_sample,
        repetition_penalty=repetition_penalty,
        pad_token_id=tokenizer.eos_token_id,
    )
    if do_sample:
        gen_kwargs["temperature"] = temperature
        gen_kwargs["top_p"] = top_p

    with torch.no_grad():
        out = model.generate(ids, **gen_kwargs)

    new_tokens = out[0, ids.shape[1]:]
    text = tokenizer.decode(new_tokens, skip_special_tokens=True)
    return text.strip()


# ---------------------------------------------------------------------------
# UI
# ---------------------------------------------------------------------------
def main():
    st.set_page_config(
        page_title="Urdu-English Bilingual Assistant",
        page_icon=":material/forum:",
        layout="centered",
    )
    st.markdown(APP_CSS, unsafe_allow_html=True)

    with st.container(key="hero"):
        st.title("Urdu-English Bilingual Assistant", anchor=False)
        st.caption("Ask in Urdu or English.")

    # ----- sidebar -----
    with st.sidebar:
        device = "GPU" if torch.cuda.is_available() else "CPU"
        st.subheader("Model", anchor=False)
        owner, name = MODEL_ID.split("/", 1) if "/" in MODEL_ID else ("", MODEL_ID)
        st.html(
            f'<div class="sb-card">'
            f'<a href="https://huggingface.co/{MODEL_ID}" target="_blank" rel="noopener">'
            f'{owner + "/<wbr>" if owner else ""}<span class="nowrap">{name}</span></a>'
            '<dl>'
            '<div><dt>Base</dt><dd>Qwen2.5-0.5B</dd></div>'
            '<div><dt>Tokenizer</dt><dd>Grafted Urdu tokenizer, vocab 161,665</dd></div>'
            '<div><dt>Training</dt><dd>Continual pre-training on Urdu+English '
            '(English replay) → supervised fine-tuning</dd></div>'
            f'<div><dt>Runtime device</dt><dd>{device}</dd></div>'
            '</dl></div>'
        )

        with st.expander("Advanced settings", icon=":material/tune:"):
            max_new_tokens = st.slider("Max new tokens", 32, 512, 192, step=32,
                                       help="Upper limit on the length of each reply.")
            temperature = st.slider("Temperature", 0.0, 1.5, 0.7, step=0.1,
                                    help="0 = greedy (deterministic). Higher = more varied.")
            top_p = st.slider("Top-p", 0.1, 1.0, 0.9, step=0.05,
                              help="Sample only from the most likely words whose "
                                   "probabilities add up to this value.")
            repetition_penalty = st.slider("Repetition penalty", 1.0, 2.0, 1.1, step=0.05,
                                           help="Values above 1 discourage repeating "
                                                "the same words.")

        with st.container(key="clear"):
            if st.button("Clear chat", icon=":material/delete_sweep:", width="stretch"):
                st.session_state.messages = []
                st.rerun()

    # ----- model -----
    try:
        model, tokenizer = load_model(MODEL_PATH)
    except Exception as exc:  # pragma: no cover
        st.error(f"Could not load the model: {exc}")
        st.stop()

    # ----- chat history -----
    if "messages" not in st.session_state:
        st.session_state.messages = []

    for i, msg in enumerate(st.session_state.messages):
        with st.chat_message(msg["role"]):
            render_text(msg["content"], str(i))

    # ----- example prompts -----
    if not st.session_state.messages:
        with st.container(key="examples"):
            st.write("Try an example")
            cols = st.columns(2)
            for i, (lang, text) in enumerate(EXAMPLES):
                if cols[i % 2].button(f"**{lang}** {text}", key=f"ex{i}", width="stretch"):
                    st.session_state.messages.append({"role": "user", "content": text})
                    with st.chat_message("user"):
                        render_text(text, "pending-user")
                    with st.chat_message("assistant"):
                        reply = generate_reply(
                            model, tokenizer,
                            [{"role": "system", "content": SYSTEM_PROMPT},
                             {"role": "user", "content": text}],
                            max_new_tokens, temperature, top_p, repetition_penalty,
                        )
                        render_text(reply, "pending-assistant")
                    st.session_state.messages.append({"role": "assistant", "content": reply})
                    st.rerun()

    # ----- chat input -----
    prompt = st.chat_input("Ask in Urdu or English ...")
    if prompt:
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            render_text(prompt, "pending-user")

        with st.chat_message("assistant"):
            reply = generate_reply(
                model, tokenizer,
                [{"role": "system", "content": SYSTEM_PROMPT}]
                + st.session_state.messages,
                max_new_tokens, temperature, top_p, repetition_penalty,
            )
            render_text(reply, "pending-assistant")

        st.session_state.messages.append({"role": "assistant", "content": reply})


if __name__ == "__main__":
    main()
