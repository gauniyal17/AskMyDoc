# ASKTHEDOC – AI-Powered Document Query & Dataset Analysis System

An end-to-end **Generative AI application** that enables users to query documents and datasets using **natural language**. The system leverages **Retrieval Augmented Generation (RAG)** with **LangChain** and **LLaMA-3 (Groq)** to deliver fast, accurate, and context-aware responses from unstructured and structured data.

🌐 **Live Demo:** askmydoc-jpcrlcvnf2eap3uf4vfpal.streamlit.app

---

## 🚀 Features

* Natural language querying of documents and datasets
* RAG-based architecture for accurate, context-aware answers
* High-performance vector embeddings for fast information retrieval
* RESTful API for real-time document analysis
* Supports multiple document formats and dataset types
* Production-ready deployment on Streamlit Cloud

---

## 🛠️ Tech Stack

* **Programming Language:** Python
* **Backend:** FastAPI
* **GenAI Framework:** LangChain
* **LLM:** LLaMA-3 (via Groq)
* **Vector Database:** FAISS / Chroma (configurable)
* **Frontend:** Streamlit
* **Architecture:** Retrieval Augmented Generation (RAG)

---

## 🧠 System Architecture

1. **Document Ingestion** – Upload documents or datasets (PDF, TXT, CSV, etc.)
2. **Embedding Generation** – Convert content into vector embeddings
3. **Vector Storage & Retrieval** – Efficient similarity search over large corpora
4. **Query Processing** – User query enhanced with retrieved context
5. **LLM Response Generation** – LLaMA-3 generates accurate, grounded answers

---

## ⚡ Performance Highlights

* Achieved **~80% faster search** compared to manual document scanning
* Optimized query pipeline for low-latency responses
* Handles large text corpora and structured datasets efficiently

---

## 📦 Installation & Setup

```bash
# Clone the repository
git clone https://github.com/your-username/askthedoc.git
cd askthedoc

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\\Scripts\\activate

# Install dependencies
pip install -r requirements.txt
```

---

## ▶️ Running the Application

### Start Backend (FastAPI)

```bash
uvicorn app.main:app --reload
```

### Start Frontend (Streamlit)

```bash
streamlit run app.py
```

---

## 🔌 API Overview

* **POST /upload** – Upload documents or datasets
* **POST /query** – Ask questions in natural language
* **GET /health** – Health check endpoint

The API includes robust error handling, input validation, and query optimization for real-time usage.

---

## 🌍 Deployment

* Deployed on **Streamlit Cloud**
* Scalable data processing pipeline
* Production-ready with modular architecture

---

## 📌 Use Cases

* Business intelligence & analytics
* Document search and knowledge retrieval
* Dataset exploration using natural language
* Internal tools for analysts and non-technical users

---

## 🔮 Future Enhancements

* User authentication & access control
* Support for additional vector databases
* Chat history & conversation memory
* Advanced analytics dashboards

---

## 👤 Author

**Rahul**
Data Analyst | Aspiring Data Scientist | GenAI Enthusiast

---

⭐ If you find this project useful, consider giving it a star!
