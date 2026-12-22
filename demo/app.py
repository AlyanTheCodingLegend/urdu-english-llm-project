"""
Bilingual (Urdu / English) chat demo for the CS 417 semester project.

Loads the fine-tuned model from Hugging Face and serves a Streamlit chat UI that
answers in the language of the question. Run locally with:

    streamlit run demo/app.py

The model is `alyanmemon/qwen2.5-0.5b-urdu-en` (Qwen2.5-0.5B -> grafted tokenizer ->
CPT on Urdu+English -> SFT). On a machine with a CUDA GPU it uses the GPU; otherwise it
falls back to CPU (slower, but fine for short replies).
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
# Model loading (cached so it happens once per session)
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading model from Hugging Face ...")
def load_model(model_id: str):
    dtype = torch.float16 if torch.cuda.is_available() else torch.float32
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
        page_icon="💬",
        layout="centered",
    )

    st.title("💬 Urdu–English Bilingual Assistant")
    st.caption(
        "Qwen2.5-0.5B adapted with a grafted Urdu tokenizer, continual pre-training on "
        "Urdu+English, and supervised fine-tuning. Ask in Urdu or English."
    )

    # ----- sidebar -----
    with st.sidebar:
        st.header("Settings")
        max_new_tokens = st.slider("Max new tokens", 32, 512, 192, step=32)
        temperature = st.slider("Temperature", 0.0, 1.5, 0.7, step=0.1,
                                help="0 = greedy (deterministic). Higher = more varied.")
        top_p = st.slider("Top-p", 0.1, 1.0, 0.9, step=0.05)
        repetition_penalty = st.slider("Repetition penalty", 1.0, 2.0, 1.1, step=0.05)

        st.divider()
        st.subheader("Model")
        st.code(MODEL_ID, language=None)
        st.caption(
            "Base: Qwen2.5-0.5B · grafted vocab 161,665 · CPT (Urdu/English replay) → SFT."
        )
        device = "GPU" if torch.cuda.is_available() else "CPU"
        st.caption(f"Runtime device: **{device}**")

        if st.button("🧹 Clear chat"):
            st.session_state.messages = []
            st.rerun()

    # ----- model -----
    try:
        model, tokenizer = load_model(MODEL_ID)
    except Exception as exc:  # pragma: no cover
        st.error(f"Could not load the model: {exc}")
        st.stop()

    # ----- chat history -----
    if "messages" not in st.session_state:
        st.session_state.messages = []

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    # ----- example prompts -----
    if not st.session_state.messages:
        st.write("**Try an example:**")
        cols = st.columns(2)
        for i, (lang, text) in enumerate(EXAMPLES):
            if cols[i % 2].button(f"{lang}: {text}", key=f"ex{i}"):
                st.session_state.messages.append({"role": "user", "content": text})
                with st.chat_message("user"):
                    st.markdown(text)
                with st.chat_message("assistant"):
                    placeholder = st.empty()
                    reply = generate_reply(
                        model, tokenizer,
                        [{"role": "system", "content": SYSTEM_PROMPT},
                         {"role": "user", "content": text}],
                        max_new_tokens, temperature, top_p, repetition_penalty,
                    )
                    placeholder.markdown(reply)
                st.session_state.messages.append({"role": "assistant", "content": reply})
                st.rerun()

    # ----- chat input -----
    prompt = st.chat_input("Ask in Urdu or English ...")
    if prompt:
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            placeholder = st.empty()
            reply = generate_reply(
                model, tokenizer,
                [{"role": "system", "content": SYSTEM_PROMPT}]
                + st.session_state.messages,
                max_new_tokens, temperature, top_p, repetition_penalty,
            )
            placeholder.markdown(reply)

        st.session_state.messages.append({"role": "assistant", "content": reply})


if __name__ == "__main__":
    main()