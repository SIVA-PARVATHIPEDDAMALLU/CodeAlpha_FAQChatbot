import streamlit as st
import pandas as pd
import re
import time

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# --------------------------------------------------
# Page Configuration
# --------------------------------------------------

st.set_page_config(
    page_title="AI FAQ Chatbot",
    page_icon="🤖",
    layout="wide"
)

# --------------------------------------------------
# Load FAQ Dataset
# --------------------------------------------------

df = pd.read_csv("faq.csv")

# --------------------------------------------------
# Text Preprocessing
# --------------------------------------------------

def preprocess(text):

    text = text.lower()

    text = re.sub(r'[^a-zA-Z0-9 ]', '', text)

    stop_words = {
        "what", "is", "the", "a", "an",
        "where", "how", "can", "i",
        "do", "are", "of", "to", "for",
        "please", "tell", "me"
    }

    words = text.split()

    filtered_words = [
        word
        for word in words
        if word not in stop_words
    ]

    return " ".join(filtered_words)

# Process FAQ Questions
df["processed"] = df["question"].apply(preprocess)

# --------------------------------------------------
# TF-IDF Model
# --------------------------------------------------

vectorizer = TfidfVectorizer(
    stop_words="english",
    ngram_range=(1, 2)
)

faq_vectors = vectorizer.fit_transform(
    df["processed"]
)

# --------------------------------------------------
# Session State
# --------------------------------------------------

if "messages" not in st.session_state:
    st.session_state.messages = []

# --------------------------------------------------
# Title
# --------------------------------------------------

st.title("🤖 AI FAQ Chatbot")

st.markdown(
    "Ask any question related to the available FAQs."
)

# --------------------------------------------------
# Sidebar
# --------------------------------------------------

with st.sidebar:

    st.header("📊 Statistics")

    st.write(
        f"Total FAQs: {len(df)}"
    )

    st.write(
        f"Total Messages: {len(st.session_state.messages)}"
    )

    st.markdown("---")

    if st.button("🗑 Clear Chat"):
        st.session_state.messages = []
        st.rerun()

# --------------------------------------------------
# Display Chat History
# --------------------------------------------------

for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(
            message["content"]
        )

# --------------------------------------------------
# Chat Input
# --------------------------------------------------

user_input = st.chat_input(
    "Type your question..."
)

if user_input:

    # Display User Message
    st.session_state.messages.append(
        {
            "role": "user",
            "content": user_input
        }
    )

    with st.chat_message("user"):
        st.markdown(user_input)

    # Assistant Response
    with st.chat_message("assistant"):

        with st.spinner("Searching FAQs..."):

            time.sleep(1)

            processed_input = preprocess(
                user_input
            )

            user_vector = vectorizer.transform(
                [processed_input]
            )

            similarity_scores = cosine_similarity(
                user_vector,
                faq_vectors
            )

            best_score = similarity_scores.max()

            best_index = similarity_scores.argmax()

            # Increased threshold
            if best_score < 0.75:

                answer = """
❌ Sorry, I couldn't find a relevant FAQ.

Try asking about:

• Admission Process
• College Timings
• Library
• Fees Payment
• Courses
• Faculty Contact
• WiFi Access
• Placement Cell
• Hostel Application
"""

            else:

                answer = df.iloc[
                    best_index
                ]["answer"]

            st.markdown(answer)

            st.caption(
                f"Confidence Score: {best_score:.2%}"
            )

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": answer
        }
    )

# --------------------------------------------------
# Download Chat History
# --------------------------------------------------

st.markdown("---")

if st.session_state.messages:

    chat_history = ""

    for msg in st.session_state.messages:

        chat_history += (
            f"{msg['role'].upper()}: "
            f"{msg['content']}\n\n"
        )

    st.download_button(
        label="⬇ Download Chat History",
        data=chat_history,
        file_name="chat_history.txt",
        mime="text/plain"
    )