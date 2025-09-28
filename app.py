import os
import streamlit as st
from dotenv import load_dotenv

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

# ✅ Load environment variables
load_dotenv()
hf_token = os.getenv("HF_TOKEN")          # HuggingFace token
groq_api_key = os.getenv("GROQ_API_KEY")  # Groq API Key

# ✅ Initialize embeddings (HuggingFaceEmbeddings automatically uses HF_TOKEN)
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

# ✅ Streamlit UI
st.title("AskMyDoc")
st.write("Upload your document and shoot your questions")

api_key = st.text_input("Enter your Groq API Key:", type="password")

if api_key:
    llm = ChatGroq(model="llama-3.1-8b-instant", groq_api_key=groq_api_key)

    session_id = st.text_input("Session ID", value="default_session")

    if "store" not in st.session_state:
        st.session_state.store = {}

    upload_files = st.file_uploader(
        "Upload your documents", 
        type=["pdf", "docx", "pptx", "xlsx", "csv"], 
        accept_multiple_files=True,
        help="Supported formats: PDF, Word, PowerPoint, Excel, and CSV files"
    )

    if upload_files:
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

        # User interaction
        user_input = st.text_input("Your Question")
        if user_input:
            session_history = get_session_history(session_id)
            response = conversational_rag_chain.invoke(
                {"input": user_input},
                config={"configurable": {"session_id": session_id}}
            )

            st.success("Assistant: " + response["answer"])
            # st.write("Chat History:", session_history.messages)

else:
    st.warning("Please enter the API key")