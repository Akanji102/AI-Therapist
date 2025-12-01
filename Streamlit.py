import streamlit as st
import os
import sys
from pathlib import Path

# Add the current directory to path to import your modules
sys.path.append(str(Path(__file__).parent))

# Import your existing classes and functions
from RAG import (
    initialize_system,
    wellness_advanced,
    conversation_memory,
    VectorStore,
    EmbeddingManager,
    WellnessRetriever,
    setup_voice,
    speech_to_text,
    text_to_speech
)

# Page configuration
st.set_page_config(
    page_title="AI Therapist",
    page_icon="",
    layout="centered",
    initial_sidebar_state="collapsed"
)

# Custom CSS for black background with white text
st.markdown("""
<style>
    .main {
        background-color: black;
        color: white;
    }
    .stApp {
        background-color: black;
    }
    .main-header {
        font-size: 2.5rem;
        color: white;
        text-align: center;
        margin-bottom: 2rem;
    }
    h1, h2, h3, h4, h5, h6 {
        color: white !important;
    }
    .stMarkdown {
        color: white;
    }
    .stText {
        color: white;
    }
    .user-message {
        background-color: #2d3748;
        color: white;
        padding: 1rem;
        border-radius: 10px;
        margin: 0.5rem 0;
        border-left: 4px solid #1f77b4;
    }
    .assistant-message {
        background-color: #1a365d;
        color: white;
        padding: 1rem;
        border-radius: 10px;
        margin: 0.5rem 0;
        border-left: 4px solid #28a745;
    }
    .resource-info {
        background-color: #744210;
        color: white;
        padding: 0.5rem;
        border-radius: 5px;
        margin: 0.25rem 0;
        font-size: 0.8rem;
    }
    .stButton button {
        width: 100%;
        background-color: #1f77b4;
        color: white;
    }
    .stChatInput input {
        color: white;
        background-color: #2d3748;
    }
    .stExpander {
        color: white;
    }
    .voice-section {
        background-color: #1a202c;
        padding: 1rem;
        border-radius: 10px;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)


def initialize_session_state():
    """Initialize session state variables"""
    if 'initialized' not in st.session_state:
        st.session_state.initialized = False
    if 'messages' not in st.session_state:
        st.session_state.messages = []
    if 'wellness_retriever' not in st.session_state:
        st.session_state.wellness_retriever = None
    if 'llm' not in st.session_state:
        st.session_state.llm = None
    if 'processing' not in st.session_state:
        st.session_state.processing = False
    if 'recognizer' not in st.session_state:
        st.session_state.recognizer = None
    if 'tts_engine' not in st.session_state:
        st.session_state.tts_engine = None
    if 'voice_initialized' not in st.session_state:
        st.session_state.voice_initialized = False


def initialize_voice_system():
    """Initialize voice recognition system"""
    try:
        recognizer, tts_engine = setup_voice()
        if recognizer and tts_engine:
            st.session_state.recognizer = recognizer
            st.session_state.tts_engine = tts_engine
            st.session_state.voice_initialized = True
            return True
        else:
            st.warning("Voice features not available - microphone or TTS may not be working")
            return False
    except Exception as e:
        st.warning(f"Voice setup incomplete: {e}")
        return False


def initialize_wellness_system():
    """Initialize the wellness system"""
    try:
        with st.spinner("🔄 Initializing Wellness Companion..."):
            wellness_retriever, llm = initialize_system()
            st.session_state.wellness_retriever = wellness_retriever
            st.session_state.llm = llm
            st.session_state.initialized = True

            # Initialize voice system after main system is ready
            initialize_voice_system()

        return True
    except Exception as e:
        st.error(f"❌ Failed to initialize system: {e}")
        return False


def clear_conversation():
    """Clear the conversation history"""
    st.session_state.messages = []
    conversation_memory.clear_conversation()


def main():
    # Initialize session state
    initialize_session_state()

    # Header
    st.markdown('<div class="main-header">AI Therapist</div>', unsafe_allow_html=True)
    st.markdown("### Your supportive space for mental wellness")

    # Sidebar for information and controls
    with st.sidebar:
        st.header("About")
        st.info(
            "This wellness companion provides supportive responses based on "
            "mental health resources. It's designed to offer compassionate, "
            "practical support for school-related stress and other concerns."
        )

        st.header("Controls")
        if st.button("🔄 Clear Conversation", use_container_width=True):
            clear_conversation()
            st.rerun()

        # Voice Controls
        st.header("🎤 Voice Features")
        if st.session_state.voice_initialized:
            st.success("✅ Voice Ready")
            if st.button("🔊 Hear Last Response", use_container_width=True) and st.session_state.messages:
                latest_response = st.session_state.messages[-1]["content"]
                text_to_speech(latest_response, st.session_state.tts_engine)
        else:
            st.warning("🎤 Voice Not Available")

        # System status
        st.header("System Status")
        if st.session_state.initialized:
            st.success("✅ System Ready")
            if st.session_state.wellness_retriever:
                db_count = st.session_state.wellness_retriever.vector_store.get_document_count()
                st.write(f"📊 Resources: {db_count}")
        else:
            st.warning("⚠️ System Not Initialized")

    # Voice Input Section
    if st.session_state.initialized and st.session_state.voice_initialized:
        st.markdown("---")
        st.markdown('<div class="voice-section">', unsafe_allow_html=True)
        st.subheader("🎤 Speak Your Thoughts")

        col1, col2 = st.columns([3, 1])

        with col1:
            if st.button("🎤 Start Voice Input", use_container_width=True, type="secondary"):
                user_speech = speech_to_text(st.session_state.recognizer)
                if user_speech:
                    # Use the speech as input in the chat
                    st.session_state.messages.append({"role": "user", "content": user_speech})

                    # Process the voice input
                    with st.spinner("💭 Thinking..."):
                        try:
                            result = wellness_advanced(
                                query=user_speech,
                                retriever=st.session_state.wellness_retriever,
                                llm=st.session_state.llm
                            )

                            # Add assistant response to chat
                            st.session_state.messages.append({
                                "role": "assistant",
                                "content": result["answer"],
                                "resources": result["resources"]
                            })

                            # Rerun to update the display
                            st.rerun()

                        except Exception as e:
                            st.error(f"Sorry, I encountered an error: {e}")
                            st.session_state.messages.append({
                                "role": "assistant",
                                "content": "I apologize, but I'm having trouble processing your request right now. Please try again."
                            })
                            st.rerun()

        with col2:
            if st.session_state.messages:
                if st.button("🔊 Play Last", use_container_width=True):
                    latest_response = st.session_state.messages[-1]["content"]
                    text_to_speech(latest_response, st.session_state.tts_engine)

        st.markdown('</div>', unsafe_allow_html=True)

    # Main chat area
    if not st.session_state.initialized:
        st.warning("Please initialize the wellness system to start chatting.")
        if st.button("🚀 Initialize Wellness System", type="primary"):
            if initialize_wellness_system():
                st.rerun()
        return

    # Display chat messages
    for message in st.session_state.messages:
        if message["role"] == "user":
            with st.chat_message("user"):
                st.markdown(f'<div class="user-message">{message["content"]}</div>', unsafe_allow_html=True)
        else:
            with st.chat_message("assistant"):
                st.markdown(f'<div class="assistant-message">{message["content"]}</div>', unsafe_allow_html=True)

                # Show resources if available
                if message.get("resources"):
                    with st.expander(f"📚 Used {len(message['resources'])} wellness resources"):
                        for resource in message["resources"]:
                            st.markdown(
                                f'<div class="resource-info">'
                                f'📖 {resource["title"]} (confidence: {resource["score"]})'
                                f'</div>',
                                unsafe_allow_html=True
                            )

    # Chat input
    if prompt := st.chat_input("How are you feeling today?"):
        # Add user message to chat
        st.session_state.messages.append({"role": "user", "content": prompt})

        # Process the message
        with st.spinner("💭 Thinking..."):
            try:
                result = wellness_advanced(
                    query=prompt,
                    retriever=st.session_state.wellness_retriever,
                    llm=st.session_state.llm
                )

                # Add assistant response to chat
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": result["answer"],
                    "resources": result["resources"]
                })

                # Rerun to update the display
                st.rerun()

            except Exception as e:
                st.error(f"Sorry, I encountered an error: {e}")
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": "I apologize, but I'm having trouble processing your request right now. Please try again."
                })
                st.rerun()

    # Footer
    st.markdown("---")
    st.markdown(
        "<div style='text-align: center; color: white; font-size: 0.8rem;'>"
        "💡 Remember: This is a supportive tool, not a replacement for professional help. "
        "If you're in crisis, please contact a mental health professional."
        "</div>",
        unsafe_allow_html=True
    )


if __name__ == "__main__":
    main()