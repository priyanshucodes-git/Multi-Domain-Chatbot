import os

import streamlit as st
from dotenv import load_dotenv
from google import genai


# -------------------- Basic Settings --------------------
APP_NAME = "Multi-Domain Chatbot"
MODEL_NAME = "gemini-2.5-flash"

st.set_page_config(
    page_title=APP_NAME,
    page_icon="🤖",
    layout="wide",
)


# -------------------- API Setup --------------------
# load_dotenv() reads the .env file and makes GEMINI_API_KEY available in Python.
load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    st.error("GEMINI_API_KEY is missing. Please add it to your .env file.")
    st.stop()

client = genai.Client(api_key=api_key)


# -------------------- Session State --------------------
# Streamlit reruns this file after every click or message.
# session_state keeps data saved during those reruns.
if "messages" not in st.session_state:
    st.session_state.messages = []

if "saved_chats" not in st.session_state:
    st.session_state.saved_chats = []

if "active_chat_index" not in st.session_state:
    st.session_state.active_chat_index = None


# -------------------- Helper Functions --------------------
def get_chat_title(chat):
    """Create a short title from the first user question."""
    if len(chat) == 0:
        return "Untitled chat"
    return chat[0]["question"][:25]


def save_current_chat():
    """Save the current chat without creating duplicate saved chats."""
    if len(st.session_state.messages) == 0:
        return

    if st.session_state.active_chat_index is None:
        st.session_state.saved_chats.append(st.session_state.messages.copy())
        st.session_state.active_chat_index = len(st.session_state.saved_chats) - 1
    else:
        index = st.session_state.active_chat_index
        st.session_state.saved_chats[index] = st.session_state.messages.copy()


def start_new_chat():
    """Save the old chat, then clear the screen for a new chat."""
    save_current_chat()
    st.session_state.messages = []
    st.session_state.active_chat_index = None


def open_saved_chat(index):
    """Open a previous chat from the sidebar."""
    st.session_state.messages = st.session_state.saved_chats[index].copy()
    st.session_state.active_chat_index = index


def make_prompt(user_question):
    """Send recent chat history with the new question so Gemini has context."""
    history_text = ""

    for message in st.session_state.messages[-5:]:
        history_text += f"User: {message['question']}\n"
        history_text += f"Bot: {message['answer']}\n"

    return f"""
You are a helpful multi-domain chatbot.
Answer the user clearly and professionally.

Previous conversation:
{history_text if history_text else "No previous conversation."}

User's new question:
{user_question}
"""


def get_error_message(error):
    """Show simple error messages instead of long technical API errors."""
    error_text = str(error)

    if "429" in error_text or "RESOURCE_EXHAUSTED" in error_text:
        return "Gemini quota is finished for now. Please try again later."

    return "Something went wrong. Please try again."


# -------------------- Sidebar --------------------
with st.sidebar:
    st.title(APP_NAME)
    st.caption(f"Model: {MODEL_NAME}")

    st.button("New Chat", on_click=start_new_chat, use_container_width=True)

    st.divider()
    st.subheader("Saved Chats")

    if len(st.session_state.saved_chats) == 0:
        st.caption("No saved chats yet.")
    else:
        for i, chat in enumerate(st.session_state.saved_chats):
            title = get_chat_title(chat)
            if i == st.session_state.active_chat_index:
                title = title + " (Active)"

            st.button(
                title,
                key=f"saved_chat_{i}",
                on_click=open_saved_chat,
                args=(i,),
                use_container_width=True,
            )


# -------------------- Chat User Interface --------------------
st.caption(f"Powered by Gemini | {MODEL_NAME}")
st.title(APP_NAME)
st.write("Your AI assistant for coding, study, business, data, and general questions.")

# This container makes the chat look like a separate conversation area.
chat_area = st.container(height=520, border=False)

with chat_area:
    if len(st.session_state.messages) == 0:
        with st.chat_message("assistant"):
            st.write("Hello! What would you like help with today?")

    # Display the conversation stored in session_state.
    for message in st.session_state.messages:
        with st.chat_message("user"):
            st.write(message["question"])

        with st.chat_message("assistant"):
            st.write(message["answer"])


# st.chat_input creates a chat-style input box at the bottom of the page.
user_question = st.chat_input("Ask your question")

if user_question:
    with chat_area:
        with st.chat_message("user"):
            st.write(user_question)

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                try:
                    response = client.models.generate_content(
                        model=MODEL_NAME,
                        contents=make_prompt(user_question),
                    )

                    bot_answer = response.text or "I could not generate an answer."
                    st.write(bot_answer)

                    st.session_state.messages.append(
                        {
                            "question": user_question,
                            "answer": bot_answer,
                        }
                    )
                    save_current_chat()

                except Exception as e:
                    st.error(get_error_message(e))
