
import streamlit as st


def initialize_session():

    defaults = {
        "df": None,
        "dataset_name": None,
        "dataset_id": None,
        "messages": [],
        "upload_version": 0
    }

    for key, value in defaults.items():

        if key not in st.session_state:
            st.session_state[key] = value


def set_dataset(df, name, dataset_id):

    st.session_state.df = df
    st.session_state.dataset_name = name
    st.session_state.dataset_id = dataset_id

    # Reset previous analysis
    st.session_state.messages = []


def clear_dataset():

    st.session_state.df = None
    st.session_state.dataset_name = None
    st.session_state.dataset_id = None
    st.session_state.messages = []

    # Reset the file uploader
    st.session_state.upload_version += 1


def has_dataset():

    return st.session_state.df is not None
