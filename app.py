import os
import streamlit as st
from dotenv import load_dotenv
import base64

from langchain.chains import create_history_aware_retriever, create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_chroma import Chroma
from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_core.chat_history import BaseChatMessageHistory
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_groq import ChatGroq
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.document_loaders import (PyPDFLoader, Docx2txtLoader, UnstructuredPowerPointLoader, UnstructuredCSVLoader, UnstructuredExcelLoader)
import pandas as pd
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

# 🎨 Enhanced UI Configuration
st.set_page_config(
    page_title="AskMyDoc - Digital Library",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded"
)

# 🎨 Library-themed CSS Styling (Permanent)
def apply_library_theme():
    st.markdown("""
        <style>
        /* Import Google Fonts */
        @import url('https://fonts.googleapis.com/css2?family=Crimson+Text:wght@400;600&family=Open+Sans:wght@300;400;600&display=swap');
        
        /* Hide Streamlit branding */
        #MainMenu {visibility: hidden;}
        footer {visibility: hidden;}
        header {visibility: hidden;}
        
        /* Main app styling - Permanent Library Theme */
        .stApp {
            background: linear-gradient(135deg, #2C1810 0%, #8B4513 50%, #D2691E 100%);
            background-attachment: fixed;
        }
        
        /* Glass morphism containers */
        .main-container {
            background: rgba(139, 69, 19, 0.1);
            backdrop-filter: blur(20px);
            border-radius: 20px;
            padding: 30px;
            margin: 20px 0;
            border: 1px solid rgba(210, 180, 140, 0.3);
            box-shadow: 0 8px 32px 0 rgba(139, 69, 19, 0.37);
        }
        
        /* Sidebar styling */
        .css-1d391kg {
            background: rgba(139, 69, 19, 0.2);
            backdrop-filter: blur(15px);
            border-right: 2px solid rgba(210, 180, 140, 0.3);
        }
        
        /* Custom header styling */
        .library-header {
            text-align: center;
            background: linear-gradient(135deg, rgba(139, 69, 19, 0.2), rgba(210, 180, 140, 0.2));
            backdrop-filter: blur(20px);
            border-radius: 25px;
            padding: 40px 20px;
            margin-bottom: 30px;
            border: 2px solid rgba(210, 180, 140, 0.3);
            box-shadow: 0 12px 40px rgba(139, 69, 19, 0.3);
        }
        
        .library-title {
            font-family: 'Crimson Text', serif;
            font-size: 4rem;
            font-weight: 600;
            color: #F5DEB3;
            text-shadow: 3px 3px 6px rgba(0,0,0,0.7);
            margin: 0;
            letter-spacing: 2px;
        }
        
        .library-subtitle {
            font-family: 'Open Sans', sans-serif;
            font-size: 1.3rem;
            color: #DDD;
            margin: 15px 0 0 0;
            font-weight: 300;
            letter-spacing: 1px;
        }
        
        /* Input styling */
        .stTextInput > div > div > input {
            background: rgba(245, 222, 179, 0.1);
            border: 2px solid rgba(210, 180, 140, 0.3);
            border-radius: 15px;
            color: #F5DEB3;
            font-size: 16px;
            padding: 12px;
            backdrop-filter: blur(10px);
        }
        
        .stTextInput > div > div > input:focus {
            border-color: #D2691E;
            box-shadow: 0 0 20px rgba(210, 105, 30, 0.5);
        }
        
        /* File uploader styling */
        .stFileUploader > div {
            background: rgba(245, 222, 179, 0.1);
            border: 2px dashed rgba(210, 180, 140, 0.5);
            border-radius: 20px;
            padding: 30px;
            text-align: center;
            backdrop-filter: blur(10px);
        }
        
        .stFileUploader label {
            color: #F5DEB3 !important;
            font-family: 'Open Sans', sans-serif;
            font-size: 16px;
        }
        
        /* Button styling */
        .stButton > button {
            background: linear-gradient(45deg, #8B4513, #D2691E);
            color: #F5DEB3;
            border: none;
            border-radius: 25px;
            padding: 12px 30px;
            font-size: 16px;
            font-weight: 600;
            font-family: 'Open Sans', sans-serif;
            cursor: pointer;
            transition: all 0.3s ease;
            box-shadow: 0 6px 20px rgba(139, 69, 19, 0.4);
            text-transform: uppercase;
            letter-spacing: 1px;
        }
        
        .stButton > button:hover {
            transform: translateY(-3px);
            box-shadow: 0 10px 30px rgba(210, 105, 30, 0.6);
            background: linear-gradient(45deg, #D2691E, #CD853F);
        }
        
        /* Success message styling */
        .stSuccess {
            background: rgba(34, 139, 34, 0.2);
            border: 1px solid rgba(144, 238, 144, 0.3);
            border-radius: 15px;
            backdrop-filter: blur(10px);
        }
        
        /* Warning message styling */
        .stWarning {
            background: rgba(255, 140, 0, 0.2);
            border: 1px solid rgba(255, 215, 0, 0.3);
            border-radius: 15px;
            backdrop-filter: blur(10px);
        }
        
        /* Error message styling */
        .stError {
            background: rgba(220, 20, 60, 0.2);
            border: 1px solid rgba(255, 182, 193, 0.3);
            border-radius: 15px;
            backdrop-filter: blur(10px);
        }
        
        /* Text styling */
        .stMarkdown p, .stMarkdown span {
            color: #F5DEB3;
            font-family: 'Open Sans', sans-serif;
        }
        
        .stMarkdown h1, .stMarkdown h2, .stMarkdown h3 {
            color: #F5DEB3;
            font-family: 'Crimson Text', serif;
            text-shadow: 2px 2px 4px rgba(0,0,0,0.5);
        }
        
        /* Selectbox styling */
        .stSelectbox > div > div {
            background: rgba(245, 222, 179, 0.1);
            border: 2px solid rgba(210, 180, 140, 0.3);
            border-radius: 15px;
            backdrop-filter: blur(10px);
        }
        
        /* Feature cards hover effect */
        .feature-card:hover {
            transform: translateY(-5px);
            box-shadow: 0 10px 30px rgba(210, 105, 30, 0.4);
        }
        
        /* Document cards */
        .doc-card {
            background: rgba(245, 222, 179, 0.1);
            backdrop-filter: blur(15px);
            border-radius: 15px;
            padding: 20px;
            margin: 10px 0;
            border: 1px solid rgba(210, 180, 140, 0.3);
            box-shadow: 0 6px 25px rgba(139, 69, 19, 0.2);
        }
        
        /* Chat response styling */
        .chat-response {
            background: linear-gradient(135deg, rgba(34, 139, 34, 0.2), rgba(144, 238, 144, 0.1));
            backdrop-filter: blur(15px);
            border-radius: 20px;
            padding: 25px;
            margin: 20px 0;
            border-left: 5px solid #90EE90;
            box-shadow: 0 8px 30px rgba(34, 139, 34, 0.3);
        }
        
        .chat-response p {
            font-family: 'Open Sans', sans-serif;
            font-size: 16px;
            line-height: 1.6;
            color: #F0F8FF;
            margin: 0;
        }
        </style>
    """, unsafe_allow_html=True)

# Apply the library theme
apply_library_theme()

# 🎨 Enhanced Sidebar with Features
with st.sidebar:
    st.markdown("""
        <div style="background: rgba(139, 69, 19, 0.3); backdrop-filter: blur(15px); 
                    border-radius: 20px; padding: 25px; margin: 20px 0; 
                    border: 1px solid rgba(210, 180, 140, 0.4);">
            <h2 style="color: #F5DEB3; margin: 0 0 20px 0; text-align: center; 
                       font-family: 'Crimson Text', serif; font-size: 1.8rem;">
                ✨ Features
            </h2>
        </div>
    """, unsafe_allow_html=True)
    
    # Feature cards
    features = [
        {
            "icon": "📄",
            "title": "Multi-Format Support",
            "description": "PDF, Word, Excel, PowerPoint & CSV files"
        },
        {
            "icon": "🧠",
            "title": "AI-Powered Analysis",
            "description": "Advanced language understanding with context awareness"
        },
        {
            "icon": "💬",
            "title": "Conversation Memory",
            "description": "Maintains context across multiple questions"
        },
        {
            "icon": "🔍",
            "title": "Smart Retrieval",
            "description": "Finds relevant information quickly from your documents"
        },
        {
            "icon": "🔐",
            "title": "Secure & Private",
            "description": "Your documents are processed securely"
        }
    ]
    
    for feature in features:
        st.markdown(f"""
            <div style="background: rgba(245, 222, 179, 0.1); backdrop-filter: blur(10px); 
                        border-radius: 15px; padding: 20px; margin: 15px 0; 
                        border: 1px solid rgba(210, 180, 140, 0.2);
                        transition: transform 0.3s ease;">
                <div style="display: flex; align-items: center; margin-bottom: 10px;">
                    <span style="font-size: 2rem; margin-right: 15px;">{feature["icon"]}</span>
                    <h4 style="color: #D2691E; margin: 0; font-family: 'Crimson Text', serif;">
                        {feature["title"]}
                    </h4>
                </div>
                <p style="color: rgba(245, 222, 179, 0.9); margin: 0; font-size: 14px; 
                          line-height: 1.4; font-family: 'Open Sans', sans-serif;">
                    {feature["description"]}
                </p>
            </div>
        """, unsafe_allow_html=True)
    
    # Usage instructions
    st.markdown("""
        <div style="background: linear-gradient(135deg, rgba(34, 139, 34, 0.2), rgba(144, 238, 144, 0.1)); 
                    backdrop-filter: blur(15px); border-radius: 20px; padding: 25px; margin: 30px 0; 
                    border: 1px solid rgba(144, 238, 144, 0.3);">
            <h3 style="color: #90EE90; margin: 0 0 15px 0; text-align: center;
                       font-family: 'Crimson Text', serif;">
                🚀 How to Use
            </h3>
            <ol style="color: rgba(245, 222, 179, 0.9); margin: 0; padding-left: 20px;
                       font-family: 'Open Sans', sans-serif; font-size: 14px; line-height: 1.6;">
                <li style="margin-bottom: 8px;">Enter your Groq API key</li>
                <li style="margin-bottom: 8px;">Upload your documents</li>
                <li style="margin-bottom: 8px;">Ask questions about your content</li>
                <li style="margin-bottom: 0;">Get intelligent responses!</li>
            </ol>
        </div>
    """, unsafe_allow_html=True)

# 🎨 Custom Header with Library Theme
st.markdown("""
    <div class="library-header">
        <h1 class="library-title">
            📚 AskMyDoc 📚
        </h1>
        <p class="library-subtitle">
            Your Personal Digital Library Assistant
        </p>
        <p style="color: rgba(245, 222, 179, 0.8); font-size: 1rem; margin-top: 10px;">
            Upload your documents and explore knowledge like never before
        </p>
    </div>
""", unsafe_allow_html=True)

# ✅ Load environment variables
load_dotenv()
hf_token = os.getenv("HF_TOKEN")          # HuggingFace token
groq_api_key = os.getenv("GROQ_API_KEY")  # Groq API Key

# ✅ Initialize embeddings (HuggingFaceEmbeddings automatically uses HF_TOKEN)
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

# 🎨 Enhanced Input Section
col1, col2 = st.columns([2, 1])

with col1:
    st.markdown('<div class="main-container">', unsafe_allow_html=True)
    st.markdown("### 🔐 API Configuration")
    api_key = st.text_input(
        "Enter your Groq API Key:", 
        type="password",
        placeholder="Enter your secure API key here...",
        help="Your API key is required to access the language model"
    )
    st.markdown('</div>', unsafe_allow_html=True)

with col2:
    st.markdown('<div class="main-container">', unsafe_allow_html=True)
    st.markdown("### 🆔 Session Settings")
    session_id = st.text_input(
        "Session ID", 
        value="default_session",
        help="Unique identifier for your conversation"
    )
    st.markdown('</div>', unsafe_allow_html=True)

if api_key:
    llm = ChatGroq(model="llama-3.1-8b-instant", groq_api_key=groq_api_key)

    if "store" not in st.session_state:
        st.session_state.store = {}

    # 🎨 Enhanced File Upload Section
    st.markdown('<div class="main-container">', unsafe_allow_html=True)
    st.markdown("### 📁 Document Upload")
    st.markdown("*Supported formats: PDF, Word, PowerPoint, Excel, and CSV files*")
    
    upload_files = st.file_uploader(
        "📚 Choose your documents to explore", 
        type=["pdf", "docx", "pptx", "xlsx", "csv"], 
        accept_multiple_files=True,
        help="Drag and drop your files here or click to browse"
    )
    st.markdown('</div>', unsafe_allow_html=True)

    if upload_files:
        # 🎨 Display uploaded files with enhanced styling
        st.markdown('<div class="main-container">', unsafe_allow_html=True)
        st.markdown("### 📋 Uploaded Documents")
        
        for i, file in enumerate(upload_files, 1):
            file_size = len(file.getvalue()) / 1024  # Size in KB
            st.markdown(f"""
                <div class="doc-card">
                    <h4 style="margin: 0; color: #D2691E;">📄 {file.name}</h4>
                    <p style="margin: 5px 0 0 0; color: rgba(245, 222, 179, 0.8);">
                        Size: {file_size:.1f} KB | Type: {file.name.split('.')[-1].upper()}
                    </p>
                </div>
            """, unsafe_allow_html=True)
        
        st.markdown('</div>', unsafe_allow_html=True)

        documents = []
        for uploaded_file in upload_files:
            ext = uploaded_file.name.split(".")[-1].lower()
            temp_pdf = f"./temp.{ext}"
            with open(temp_pdf, "wb") as file:   
                file.write(uploaded_file.getvalue())

            if ext == "pdf":
                loader = PyPDFLoader(temp_pdf)
            elif ext == "docx":
                loader = Docx2txtLoader(temp_pdf)
            elif ext == "pptx":
                loader = UnstructuredPowerPointLoader(temp_pdf)
            elif ext == "xlsx":
                # Alternative Excel handling using pandas
                try:
                    df = pd.read_excel(temp_pdf)
                    content = df.to_string()
                    docs = [Document(page_content=content, metadata={"source": uploaded_file.name})]
                    documents.extend(docs)
                    continue
                except Exception as e:
                    st.error(f"Error reading Excel file: {e}")
                    continue
            elif ext == "csv":
                loader = UnstructuredCSVLoader(temp_pdf)
            else:
                st.warning(f"Unsupported file type: {ext}")
                continue

            docs = loader.load()
            documents.extend(docs)

        # Split documents
        textsplitter = RecursiveCharacterTextSplitter(
            chunk_size=5000,
            chunk_overlap=500
        )
        splits = textsplitter.split_documents(documents)

        # Create vectorstore
        vectorstore = Chroma.from_documents(documents=splits, embedding=embeddings)
        retriever = vectorstore.as_retriever()

        # Contextualization prompt
        contextualize_q_system_prompt = (
            "Given a chat history and the user's latest question, "
            "which may reference previous messages, "
            "reformulate the question into a standalone version "
            "that can be understood without any prior context. "
            "Do not answer the question—only rewrite it if necessary; "
            "if the question is already clear on its own, return it unchanged."
        )

        contextualize_q_prompt = ChatPromptTemplate.from_messages(
            [
                ("system", contextualize_q_system_prompt),
                MessagesPlaceholder("chat_history"),
                ("human", "{input}")
            ]
        )

        history_aware_retriever = create_history_aware_retriever(
            llm, retriever, contextualize_q_prompt
        )

        # Answer question prompt
        system_prompt = (
            "You are an assistant for question-answering tasks. "
            "Use the following pieces of retrieved context to answer "
            "the question. If you don't know the answer, say that you "
            "don't know. Use three sentences maximum and keep the "
            "answer concise."
            "\n\n"
            "{context}"
        )

        qa_prompt = ChatPromptTemplate.from_messages(
            [
                ("system", system_prompt),
                MessagesPlaceholder("chat_history"),
                ("human", "{input}")
            ]
        )

        # Build RAG chain
        question_answer_chain = create_stuff_documents_chain(llm, qa_prompt)
        rag_chain = create_retrieval_chain(history_aware_retriever, question_answer_chain)

        # Session management
        def get_session_history(session_id: str) -> BaseChatMessageHistory:
            if session_id not in st.session_state.store:
                st.session_state.store[session_id] = ChatMessageHistory()
            return st.session_state.store[session_id]

        conversational_rag_chain = RunnableWithMessageHistory(
            rag_chain,
            get_session_history,
            input_messages_key="input",
            history_messages_key="chat_history",
            output_messages_key="answer"
        )

        # 🎨 Enhanced User Interaction Section
        st.markdown('<div class="main-container">', unsafe_allow_html=True)
        st.markdown("### 💬 Ask Your Question")
        user_input = st.text_input(
            "🤔 What would you like to know?",
            placeholder="Type your question about the uploaded documents...",
            help="Ask anything about your uploaded documents"
        )
        st.markdown('</div>', unsafe_allow_html=True)

        if user_input:
            with st.spinner("🔍 Searching through your documents..."):
                session_history = get_session_history(session_id)
                response = conversational_rag_chain.invoke(
                    {"input": user_input},
                    config={"configurable": {"session_id": session_id}}
                )

            # 🎨 Enhanced Response Display
            st.markdown(f"""
                <div class="chat-response">
                    <h4 style="color: #90EE90; margin: 0 0 15px 0; font-family: 'Crimson Text', serif;">
                        🤖 Assistant Response:
                    </h4>
                    <p>{response["answer"]}</p>
                </div>
            """, unsafe_allow_html=True)

else:
    # 🎨 Enhanced Warning for Missing API Key
    st.markdown("""
        <div style="background: rgba(255, 140, 0, 0.2); backdrop-filter: blur(15px); 
                    border-radius: 20px; padding: 30px; margin: 30px 0; 
                    border: 2px solid rgba(255, 215, 0, 0.3); text-align: center;">
            <h3 style="color: #FFD700; margin: 0 0 15px 0; font-family: 'Crimson Text', serif;">
                🔑 API Key Required
            </h3>
            <p style="color: #FFF8DC; font-family: 'Open Sans', sans-serif; font-size: 16px; margin: 0;">
                Please enter your Groq API key above to start exploring your documents
            </p>
        </div>
    """, unsafe_allow_html=True)

# 🎨 Enhanced Footer
st.markdown("<br><br>", unsafe_allow_html=True)
st.markdown("""
    <div style="text-align: center; padding: 30px; background: rgba(139, 69, 19, 0.3); 
                backdrop-filter: blur(20px); border-radius: 25px; 
                border: 1px solid rgba(210, 180, 140, 0.4);
                box-shadow: 0 8px 32px rgba(139, 69, 19, 0.3);">
        <div style="margin-bottom: 15px;">
            <span style="font-size: 2rem;">📚</span>
            <span style="font-size: 1.5rem; margin: 0 10px;">✨</span>
            <span style="font-size: 2rem;">🤖</span>
        </div>
        <p style="color: #F5DEB3; margin: 0; font-family: 'Crimson Text', serif; 
                  font-size: 18px; font-weight: 600;">
            AskMyDoc - Your Intelligent Document Companion
        </p>
        <p style="color: rgba(245, 222, 179, 0.7); margin: 10px 0 0 0; 
                  font-family: 'Open Sans', sans-serif; font-size: 14px;">
            Powered by LangChain, Groq & Streamlit | Built for Knowledge Seekers
        </p>
    </div>
""", unsafe_allow_html=True)