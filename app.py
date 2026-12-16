import copy

import streamlit as st

from model import load, predict_masks

st.set_page_config(page_title="Fill in the blank")
st.title("Fill in the blank")
st.write("A small BERT-style model written from scratch in NumPy and trained on WikiText-2.")


@st.cache_resource
def get_model():
    return load()


try:
    model, word2id, id2word = get_model()
except FileNotFoundError as e:
    st.error(f"Missing file: {e.filename}. Add it to the repository next to app.py.")
    st.stop()

sentence = st.text_input("Sentence (write [MASK] or ___ for the blank)",
                         "she put the book on the [MASK] .")
top_k = st.slider("Guesses per blank", 1, 10, 5)

if sentence.strip():
    # predict_masks stores state on the model, so copy it to keep users from colliding
    res = predict_masks(copy.deepcopy(model), sentence, word2id, id2word, top_k)
    for warning in res["warnings"]:
        st.warning(warning)
    if "error" in res:
        st.info(res["error"])
    else:
        st.subheader("Filled sentence")
        st.text(res["filled"])
        for n, mask in enumerate(res["masks"], 1):
            st.write(f"Blank {n}")
            for word, percent in mask["top"]:
                st.progress(min(percent / 100, 1.0), text=f"{word}: {percent:.1f}%")
        if res["unknown_words"]:
            st.caption("Words outside the 5,000-word vocabulary: " + ", ".join(res["unknown_words"]))
