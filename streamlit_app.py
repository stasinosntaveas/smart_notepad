import streamlit as st
from app.notepad import SmartNotepad

st.set_page_config(page_title="Smart Notepad RAG", layout="wide")

st.title("Smart Notepad (RAG System)")

@st.cache_resource
def load_model():
    return SmartNotepad()

npad = load_model()

tab1, tab2 = st.tabs(["Add Note", "Ask Questions"])

# Add notes
with tab1:
    st.subheader("Add a new note")
    text = st.text_area("Enter note text")

    if st.button("Save Note"):
        npad.add_note(text)
        st.success("Note added!")

# Aask
with tab2:
    st.subheader("Ask your notes")

    query = st.text_input("Ask something")

    if st.button("Search"):
        result = npad.ask(query)

        st.markdown("## Answer")
        st.write(result["answer"])

        st.markdown("## Sources")

        for i, c in enumerate(result["citations"]):
            st.markdown(f"**[{i+1}] Note {c['note_id']}**")
            st.write(c["text"])
            st.divider()

