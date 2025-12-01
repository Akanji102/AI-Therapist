import os
import numpy as np
import chromadb
import uuid
from typing import List, Dict, Any
from pathlib import Path
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from langchain_groq import ChatGroq
from datetime import datetime
from sentence_transformers import SentenceTransformer
import streamlit as st
import speech_recognition as sr
import pyttsx3
from io import BytesIO
import base64


# ==================== VOICE INTEGRATION ====================

def setup_voice():
    """Initialize voice recognition and text-to-speech"""
    try:
        recognizer = sr.Recognizer()
        tts_engine = pyttsx3.init()
        return recognizer, tts_engine
    except Exception as e:
        print(f"Voice setup warning: {e}")
        return None, None


def speech_to_text(recognizer):
    """Convert speech to text"""
    try:
        with sr.Microphone() as source:
            st.info("🎤 Listening... Speak now!")
            recognizer.adjust_for_ambient_noise(source)
            audio = recognizer.listen(source, timeout=10)

        text = recognizer.recognize_google(audio)
        return text
    except sr.WaitTimeoutError:
        st.error("⏰ Listening timeout. Please try again.")
    except sr.UnknownValueError:
        st.error("❌ Could not understand audio. Please try again.")
    except Exception as e:
        st.error(f"🎤 Microphone error: {e}")
    return None


def text_to_speech(text, tts_engine):
    """Convert text to speech and create audio player"""
    try:
        # Save speech to bytes
        tts_engine.save_to_file(text, 'temp_audio.mp3')
        tts_engine.runAndWait()

        # Read the file and create audio player
        with open('temp_audio.mp3', 'rb') as f:
            audio_bytes = f.read()

        # Create audio player in Streamlit
        st.audio(audio_bytes, format='audio/mp3')

    except Exception as e:
        st.error(f"🔊 TTS Error: {e}")


# ==================== IMPROVED CONVERSATION MEMORY SYSTEM ====================

class ConversationMemory:
    def __init__(self, max_history=20):
        self.max_history = max_history
        self.conversations = {}
        # Single session for one user
        self.default_session_id = "single_user_session"

    def add_message(self, role, content, session_id=None):
        # Use default session ID for single user
        session_id = session_id or self.default_session_id

        if session_id not in self.conversations:
            self.conversations[session_id] = []

        self.conversations[session_id].append({
            'role': role,
            'content': content,
            'timestamp': datetime.now().isoformat()
        })

        if len(self.conversations[session_id]) > self.max_history:
            self.conversations[session_id] = self.conversations[session_id][-self.max_history:]

    def get_conversation_context(self, session_id=None, last_n=6):
        """Get recent conversation for context - ONLY real messages"""
        session_id = session_id or self.default_session_id

        if session_id not in self.conversations:
            return ""

        recent_messages = self.conversations[session_id][-last_n:]
        if not recent_messages:
            return ""

        context = "Previous conversation:\n"
        for msg in recent_messages:
            context += f"{msg['role'].title()}: {msg['content']}\n"
        return context

    def get_actual_conversation_count(self, session_id=None):
        """Get actual number of messages in conversation"""
        session_id = session_id or self.default_session_id
        if session_id not in self.conversations:
            return 0
        return len(self.conversations[session_id])

    def clear_conversation(self, session_id=None):
        session_id = session_id or self.default_session_id
        if session_id in self.conversations:
            self.conversations[session_id] = []


conversation_memory = ConversationMemory()


# ==================== EMBEDDING MANAGER ====================

class EmbeddingManager:
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        self.model_name = model_name
        self.model = None
        self._load_model()

    def _load_model(self):
        try:
            print(f"🔄 Loading embedding model...")
            self.model = SentenceTransformer(self.model_name)
            print(f"✅ Model loaded. Dimension: {self.model.get_sentence_embedding_dimension()}")
        except Exception as e:
            print(f"❌ Error: {e}")
            raise

    def generate_embeddings(self, texts: List[str]) -> np.ndarray:
        if not self.model:
            raise ValueError("Model not loaded")
        print(f"🧠 Generating embeddings for {len(texts)} texts...")
        embeddings = self.model.encode(texts, show_progress_bar=False)
        print(f"✅ Embeddings shape: {embeddings.shape}")
        return embeddings


# ==================== PERSISTENT VECTOR STORE ====================

class VectorStore:
    def __init__(self, collection_name: str = "wellness_resources", persist_directory: str = "database"):
        self.collection_name = collection_name
        self.persist_directory = persist_directory
        self.client = None
        self.collection = None
        self._initialize_store()

    def _initialize_store(self):
        """Initialize store WITHOUT any auto-loading"""
        try:
            os.makedirs(self.persist_directory, exist_ok=True)
            self.client = chromadb.PersistentClient(path=self.persist_directory)

            self.collection = self.client.get_or_create_collection(
                name=self.collection_name,
                metadata={"description": "Wellness resources embeddings"}
            )

            doc_count = self.collection.count()
            print(f"✅ Wellness database ready with {doc_count} resources")

        except Exception as e:
            print(f"❌ Error initializing database: {e}")
            raise

    def add_documents(self, documents: List[Any], embeddings: np.ndarray):
        """Manually add documents"""
        if len(documents) != len(embeddings):
            raise ValueError("Documents and embeddings count mismatch")

        print(f"📥 Adding {len(documents)} new wellness resources...")

        ids = []
        metadatas = []
        documents_text = []
        embeddings_list = []

        for i, (doc, embedding) in enumerate(zip(documents, embeddings)):
            doc_id = f"doc_{uuid.uuid4().hex[:8]}_{i}"
            ids.append(doc_id)

            metadata = dict(doc.metadata)
            metadata['doc_index'] = i
            metadata['content_length'] = len(doc.page_content)
            metadatas.append(metadata)

            documents_text.append(doc.page_content)
            embeddings_list.append(embedding.tolist())

        try:
            batch_size = 100
            for i in range(0, len(ids), batch_size):
                end_idx = min(i + batch_size, len(ids))
                self.collection.add(
                    ids=ids[i:end_idx],
                    embeddings=embeddings_list[i:end_idx],
                    metadatas=metadatas[i:end_idx],
                    documents=documents_text[i:end_idx]
                )

            print(f"✅ Added {len(documents)} resources. Total: {self.collection.count()}")

        except Exception as e:
            print(f"❌ Error adding documents: {e}")
            raise

    def is_empty(self):
        return self.collection.count() == 0

    def get_document_count(self):
        return self.collection.count()

# ==================== DOCUMENT LOADING SYSTEM ====================

def load_new_documents(database_path="./database"):
    """
    Manually load new PDF documents into the vector database
    This function processes all PDFs in the database folder and adds them to ChromaDB
    """
    print("🔄 Loading new documents into wellness database...")

    # Process all PDFs in the database directory
    documents = process_all_pdfs(database_path)
    if not documents:
        print("❌ No documents found to process")
        return 0

    # Split documents into chunks for better retrieval
    split_docs = split_documents(documents)

    # Generate embeddings for all document chunks
    embedding_manager = EmbeddingManager()
    texts = [doc.page_content for doc in split_docs]
    embeddings = embedding_manager.generate_embeddings(texts)

    # Create vector store and add documents
    vectorstore = VectorStore(persist_directory=database_path)
    vectorstore.add_documents(split_docs, embeddings)

    print(f"✅ Successfully loaded {len(split_docs)} new document chunks")
    return len(split_docs)


# ==================== WELLNESS RETRIEVER ====================

class WellnessRetriever:
    def __init__(self, vector_store: VectorStore, embedding_manager: EmbeddingManager):
        self.vector_store = vector_store
        self.embedding_manager = embedding_manager

    def retrieve(self, query: str, top_k: int = 17, score_threshold: float = 8) -> List[Dict[str, Any]]:
        print(f"🔍 Searching for: '{query}'")

        query_embedding = self.embedding_manager.generate_embeddings([query])[0]

        try:
            results = self.vector_store.collection.query(
                query_embeddings=[query_embedding.tolist()],
                n_results=top_k
            )

            retrieved_resources = []
            if results['documents'] and results['documents'][0]:
                for i, (doc_id, document, metadata, distance) in enumerate(zip(
                        results["ids"][0], results['documents'][0],
                        results['metadatas'][0], results['distances'][0]
                )):
                    similarity_score = 1 - distance
                    if similarity_score <= score_threshold:
                        retrieved_resources.append({
                            'id': doc_id,
                            'content': document,
                            'metadata': metadata,
                            'similarity_score': similarity_score,
                            'rank': i + 1
                        })

                print(f"✅ Found {len(retrieved_resources)} relevant resources")
            return retrieved_resources

        except Exception as e:
            print(f"❌ Retrieval error: {e}")
            return []


# ==================== DOCUMENT LOADING SYSTEM ====================

def load_new_documents(database_path="./database"):
    """
    Manually load new PDF documents into the vector database
    This function processes all PDFs in the database folder and adds them to ChromaDB
    """
    print("🔄 Loading new documents into wellness database...")

    # Initialize the embedding manager and vector store
    embedding_manager = EmbeddingManager()
    vectorstore = VectorStore(persist_directory=database_path)

    # Process all PDFs in the database directory
    documents = process_all_pdfs(database_path)
    if not documents:
        print("❌ No documents found to process")
        return 0

    # Split documents into chunks for better retrieval
    split_docs = split_documents(documents)

    # Generate embeddings for all document chunks
    texts = [doc.page_content for doc in split_docs]
    embeddings = embedding_manager.generate_embeddings(texts)

    # Add documents and embeddings to the vector store
    vectorstore.add_documents(split_docs, embeddings)

    print(f"✅ Successfully loaded {len(split_docs)} new document chunks")
    return len(split_docs)


# ==================== IMPROVED WELLNESS PIPELINE ====================

def wellness_advanced(query, retriever, llm, session_id=None, top_k=8):
    """Therapeutic response with concise, focused responses"""

    # Use default session for single user
    session_id = session_id or conversation_memory.default_session_id

    # Add user message to memory
    conversation_memory.add_message(role="student", content=query, session_id=session_id)

    # Get conversation context
    conversation_context = conversation_memory.get_conversation_context(session_id=session_id)
    actual_message_count = conversation_memory.get_actual_conversation_count(session_id=session_id)

    # Retrieve resources
    results = retriever.retrieve(query, top_k=top_k)

    # Build resource context
    resource_context = "\n\n".join(
        [doc['content'] for doc in results]) if results else "General mental health support principles."

    # IMPROVED CONCISE PROMPT
    prompt = f"""
    **USER'S EXACT WORDS:** "{query}"
    **CONVERSATION HISTORY:** {conversation_context}

    **You are an experienced therapist that is now working at Obafemi Awolowo University to help students balance school and their mental health,
    be friendly, your main goal is to recognize the issue, help them fix it and make them feel better. Make good use of the documents in the database
    -Be smart about your responses (don't say stuffs like 'checking the database') ensure that your outputs are very lengthy, rather, they 
     are intelligent, human-like, conversational and helpful. Make good use of the advices in the bible (sometimes without explicitly saying that it was 
     from the bible) -Give some sort of exercise first before moving on to the advice -Give a short and helpful response -decipher when the response should be long or short**
    **YOUR RESPONSE:**
    """

    response = llm.invoke(prompt)

    # Add AI response to memory
    conversation_memory.add_message(role="support", content=response.content, session_id=session_id)

    # Prepare output
    resources = []
    for doc in results:
        resources.append({
            'title': doc['metadata'].get('resource_title', 'Wellness Resource'),
            'score': round(doc['similarity_score'], 3)
        })

    return {
        'answer': response.content,
        'resources': resources,
        'confidence': max([doc['similarity_score'] for doc in results]) if results else 0.0,
        'session_id': session_id
    }


# ==================== DOCUMENT PROCESSING ====================

def clean_pdf_text(text):
    return text.replace('\xa0', ' ').strip()


def process_all_pdfs(database_path):
    pdf_dir = Path(database_path)
    pdf_files = list(pdf_dir.glob("**/*.pdf"))

    if not pdf_files:
        print("❌ No PDF files found")
        return []

    print(f"📚 Found {len(pdf_files)} PDF files")

    all_documents = []
    for pdf_file in pdf_files:
        print(f"📄 Processing: {pdf_file.name}")
        try:
            loader = PyPDFLoader(str(pdf_file))
            documents = loader.load()

            for doc in documents:
                doc.page_content = clean_pdf_text(doc.page_content)
                doc.metadata.update({
                    'source_file': pdf_file.name,
                    'file_type': 'pdf',
                    'resource_title': pdf_file.stem
                })

            all_documents.extend(documents)
            print(f"✅ Loaded {len(documents)} pages")

        except Exception as e:
            print(f"❌ Error: {e}")
            continue

    print(f"🎉 Total: {len(all_documents)} documents")
    return all_documents


def split_documents(documents, chunk_size=1500, chunk_overlap=300):
    if not documents:
        return []

    print("✂️ Splitting documents...")
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", " ", ""]
    )

    split_docs = text_splitter.split_documents(documents)
    print(f"✅ Split into {len(split_docs)} chunks")
    return split_docs


# ==================== INITIALIZATION ====================

def initialize_system():
    """Initialize system WITHOUT any document loading"""
    print("🚀 Initializing Wellness Companion...")
    print("=" * 50)

    os.environ['GROQ_API_KEY'] = 'YOUR_API_KEY_HERE'

    print("🔄 Initializing embedding manager...")
    embedding_manager = EmbeddingManager()

    print("🔄 Initializing vector store...")
    vectorstore = VectorStore(persist_directory="./database")

    print("🔄 Initializing wellness retriever...")
    wellness_retriever = WellnessRetriever(vectorstore, embedding_manager)

    print("🔄 Initializing LLM...")
    llm = ChatGroq(
        groq_api_key=os.environ['GROQ_API_KEY'],
        model_name="llama-3.1-8b-instant",
        temperature=0.7,
        max_tokens=512  # Reduced for more concise responses
    )

    print("✅ System ready!")
    print(f"📊 Database has {vectorstore.get_document_count()} resources")
    print("=" * 50)
    return wellness_retriever, llm


# ==================== TEST WITH IMPROVED RESPONSES ====================

if __name__ == "__main__":
    # Initialize system
    wellness_retriever, llm = initialize_system()

    print(f"🧠 Single user session: {conversation_memory.default_session_id}")

    # Test conversation with concise responses
    test_conversation = [
        "Why exactly am I here on this damn earth",
    ]

    for i, query in enumerate(test_conversation):
        print(f"\n" + "=" * 50)
        print(f"💬 Query {i + 1}: {query}")

        result = wellness_advanced(query, wellness_retriever, llm)

        print(f"💭 Support: {result['answer']}")
        if result['resources']:
            print(f"📊 Resources used: {len(result['resources'])}")