import streamlit as st
from chatbot import planner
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
    # Streamlit discards widget state when the user navigates to another page.
    if "chat_provider" not in s:
        s.chat_provider = s.get("assistant_provider", planner.DEFAULT_PROVIDER)
    provider = st.selectbox("Assistant mode", [*planner.DEFAULTS, "Offline"], key="chat_provider")
    s.assistant_provider = provider
    if provider == "Offline":
        st.caption("Local tool selection. No API key needed.")
    else:
        key_name = provider.upper() + "_API_KEY"
        if not planner.has_key(provider):
            st.warning(f"{key_name} is missing. Using Offline until you set the key and restart Streamlit.")
            provider = "Offline"
        else:
            st.caption(f"{planner.model_id(provider)} · {provider} may receive your question, up to six recent messages from this provider, settings, project descriptions and recorded scores. Images and weights stay local. API charges may apply. Keep personal data out of chat.")
    with st.expander("Experiment defaults", expanded=not s.conversation):
        a, b, c = st.columns(3)
        model = a.selectbox("Default model", list(FILES), index=list(FILES).index(latest[0]), key="chat_model")
        label = b.selectbox("Default class", CLASSES, index=latest[1], key="chat_class")
        seed = c.number_input("Default seed", 0, 2147483647, latest[3], key="chat_seed")
        st.caption("Name a model or class in your message to override these defaults. XAI uses the latest batch unless you specify another model.")
    if "batch" in s:
        st.caption(f"Latest batch · {latest[0]} · {CLASSES[latest[1]]} · {latest[2]} sample(s) · Seed {latest[3]}")
    example = None
    if not s.conversation:
        for col, title, prompt in zip(st.columns(3), ["Compare GANs", "Find lowest FID", "Explain CVAE"],
                                      ["Compare cGAN and ACGAN", "Which model has the lowest FID?", "Why are CVAE images blurry?"]):
            if col.button(title, width="stretch"):
                example = prompt
        st.markdown("Try **Generate 2 COVID images with CVAE** followed by **Run XAI on sample 2**.")
    elif st.button("Clear chat"):
        s.conversation = []
        st.rerun()
    question = st.chat_input("Ask about a model or request an experiment", max_chars=1000)
    if question or example:
        message = question or example
        ctx = dict(session=s, structured=True, provider=provider, model=model, label=label, seed=seed)
        with st.spinner("Working on your request…"):
            reply = get_response(message, s.conversation, ctx)
        shared_with = provider if reply.get("mode") == provider else None
        s.conversation.extend([dict(role="user", provider=shared_with, content=message),
                               dict(role="assistant", provider=shared_with, **reply)])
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
                gallery(item["pictures"], item["captions"], f"chat_{i}", columns=item.get("columns", 4))
            steps = " → ".join(item.get("tools", []))
            st.caption(item.get("mode", "Local") + (" · " + steps if steps else ""))
