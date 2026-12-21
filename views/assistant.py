import os
import streamlit as st
from chatbot.chatbot import get_response
from utils.model_loader import CLASSES, FILES
from utils.visualization import gallery


def show():
    st.title("Project assistant")
    st.caption("Ask about the seven models, compare recorded scores, or run a local experiment. For synthetic images and model behavior only.")
    s = st.session_state
    if "conversation" not in s:
        s.conversation = []
    latest = s.batch[0] if "batch" in s else ("ACGAN", 2, 1, 42, s.device)
    with st.expander("Experiment defaults and online mode", expanded=not s.conversation):
        a, b, c = st.columns(3)
        model = a.selectbox("Default model", list(FILES), index=list(FILES).index(latest[0]), key="chat_model")
        label = b.selectbox("Default class", CLASSES, index=latest[1], key="chat_class")
        seed = c.number_input("Default seed", 0, 2147483647, latest[3], key="chat_seed")
        st.caption("Name a model or class in your message to override these defaults. XAI uses the latest batch unless you specify another model.")
        online = st.toggle("Use OpenAI for tool selection", disabled=not os.getenv("OPENAI_API_KEY"), key="chat_online")
        st.caption("Optional. Sends your question, six recent text messages and selection settings to OpenAI. Images and weights stay local. API charges may apply. Keep personal information out of chat." if os.getenv("OPENAI_API_KEY") else "Local mode works offline. To enable optional online routing, set OPENAI_API_KEY before launch.")
    if "batch" in s:
        st.caption(f"Latest batch · {latest[0]} · {CLASSES[latest[1]]} · {latest[2]} sample(s) · Seed {latest[3]}")
    example = None
    if not s.conversation:
        for col, title, prompt in zip(st.columns(3), ["Compare GANs", "Find lowest FID", "Explain CVAE"],
                                      ["Compare cGAN and ACGAN", "Which model has the lowest FID?", "Why are CVAE images blurry?"]):
            if col.button(title, width="stretch"):
                example = prompt
        st.markdown("Try **Generate 2 COVID images using the lowest FID** followed by **Run XAI on sample 2**. GAN interpolation creates a new sequence.")
    elif st.button("Clear chat"):
        s.conversation = []
        st.rerun()
    question = st.chat_input("Ask about a model or request an experiment", max_chars=1000)
    if question or example:
        message = question or example
        ctx = dict(session=s, structured=True, online=online, model=model, label=label, seed=seed)
        with st.spinner("Working on your request…"):
            reply = get_response(message, s.conversation, ctx)
        s.conversation.extend([dict(role="user", content=message), dict(role="assistant", **reply)])
        s.conversation = s.conversation[-30:]
        st.rerun()
    for i, item in enumerate(s.conversation):
        with st.chat_message(item["role"]):
            if item["role"] == "user":
                st.text(item["content"])
                continue
            st.markdown(item["content"])
            if "table" in item:
                st.dataframe(item["table"], hide_index=True, width="stretch")
            if "pictures" in item:
                gallery(item["pictures"], item["captions"], f"chat_{i}")
            steps = " → ".join(item.get("tools", []))
            st.caption(item.get("mode", "Local") + (" · " + steps if steps else ""))
