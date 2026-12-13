
import streamlit as st


def initialize_session():

    defaults = {
        "df": None,
        "dataset_name": None,
        "dataset_id": None,
        "messages": [],
        "chat_history": [],
        "agent_messages": [],
        "dashboard_cache": {},
        "upload_version": 0
    }

    for key, value in defaults.items():

        if key not in st.session_state:
            st.session_state[key] = value


def set_dataset(df, name, dataset_id):

    st.session_state.df = df
    st.session_state.dataset_name = name
    st.session_state.dataset_id = dataset_id

    # Reset previous analysis and conversation
    clear_conversation()
    st.session_state.dashboard_cache = {}

    for key in list(st.session_state):

        if key.startswith("dashboard_") and key != "dashboard_cache":
            del st.session_state[key]


def clear_dataset():

    set_dataset(None, None, None)

    # Reset the file uploader
    st.session_state.upload_version += 1


def clear_conversation():

    st.session_state.messages = []
    st.session_state.chat_history = []
    st.session_state.agent_messages = []


def has_dataset():

    return st.session_state.df is not None
