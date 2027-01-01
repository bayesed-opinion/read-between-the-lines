"""The page, shared by both Streamlit apps. They differ only in how they get predictions."""

import streamlit as st
import streamlit.components.v1 as components

MODEL_NAMES = {"lr": "Logistic Regression", "lstm": "LSTM", "bert": "BERT"}


def white_background(html):
    """LIME draws black text, which is unreadable on the dark theme."""
    return f"""
    <div style="background-color: white; padding: 20px; border-radius: 10px; font-family: sans-serif;">
        <style> * {{ color: black !important; }} </style>
        {html}
    </div>
    """


def show_sidebar():
    with st.sidebar:
        st.header("Before you trust a result")
        st.warning("Results for texts under 50 words are less reliable.")
        st.info("The LSTM is often more than 95% confident, even when it is wrong.")
        st.error("The models were trained on one dataset. They may miss text from newer AI models.")


def show_model(name, result, text, explain):
    st.subheader(MODEL_NAMES[name])
    colour = "red" if result["label"] == "AI" else "green"
    st.markdown(f"### :{colour}[{result['label']}]")
    st.metric("Confidence", f"{result['confidence']:.2%}")
    st.progress(result["confidence"])
    if st.button("Explain", key=f"explain_{name}"):
        with st.spinner("Finding the words that mattered..."):
            st.session_state.explanations[name] = explain(text, name)
    if name in st.session_state.explanations:
        components.html(white_background(st.session_state.explanations[name]), height=450, scrolling=True)


def show_page(predict, explain, max_chars):
    st.session_state.setdefault("results", None)
    st.session_state.setdefault("explanations", {})
    st.session_state.setdefault("history", [])

    show_sidebar()
    st.title("Read Between the Lines")
    st.markdown("Three models guess whether a text was written by a person or by AI.")
    text = st.text_area("Paste your text here:", height=200, max_chars=max_chars, key="current_input")
    st.caption("Your text is not stored.")

    if st.button("Analyze Text", type="primary"):
        if text.strip():
            with st.spinner("Analysing..."):
                results = predict(text)
            st.session_state.results = results
            st.session_state.analyzed_text = text
            st.session_state.explanations = {}
            row = {}
            for name, result in results.items():
                row[f"{name.upper()} label"] = result["label"]
                row[f"{name.upper()} score"] = result["confidence"]
            st.session_state.history.insert(0, row)
        else:
            st.error("Please enter some text first.")

    if st.session_state.results:
        analysed = st.session_state.analyzed_text
        st.divider()
        for column, (name, result) in zip(st.columns(3), st.session_state.results.items(), strict=True):
            with column:
                show_model(name, result, analysed, explain)

    # Kept in session state only: visible to this visitor and gone when the tab closes.
    st.divider()
    with st.expander("Your results in this session"):
        if st.session_state.history:
            st.dataframe(st.session_state.history, hide_index=True)
        else:
            st.info("No texts analysed yet.")
