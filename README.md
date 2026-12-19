# Enterprise-Grade Agentic RAG Application

**An end-to-end Agentic Retrieval-Augmented Generation system built with LangGraph, FastAPI, Qdrant, Google Gemini, Groq, and RAGAS.**


---

## Overview

Enterprise-Grade Agentic RAG is a context-aware question-answering application designed to retrieve, rank, and generate answers from a domain-specific technical knowledge base.

The application uses a graph-based agentic workflow to process user queries, identify intent, retrieve relevant information from a vector database, and generate context-grounded responses.

It also integrates input validation, security guardrails, LLM fallback configurations, observability, and a dedicated evaluation dashboard.

The goal is to demonstrate practical engineering concepts involved in building reliable and evaluation-driven Generative AI applications.

## Application Screenshot

### Main RAG Interface
![RAG Application](docs/images/rag-interface.png)

## Key Features

- **Agentic RAG Architecture:** LangGraph-based workflow for query planning, retrieval, and response generation.
- **Semantic Search:** Google Gemini embeddings integrated with Qdrant Cloud.
- **Document Reranking:** FlashRank to improve the relevance of retrieved contexts.
- **LLM Gateway:** Configurable primary and fallback models using Groq.
- **Security Guardrails:** Deterministic input validation and security checks.
- **FastAPI Backend:** Structured API endpoints for query processing.
- **Streamlit Interface:** Interactive application for asking technical questions.
- **RAGAS Evaluation:** Six evaluation metrics to assess retrieval and generation quality.
- **Observability:** Logfire instrumentation for monitoring application execution 
- **Dependency Management:** Reproducible Python environment using uv.

## System Architecture

```text
                 USER QUERY
                      |
                      v
              FastAPI / Streamlit
                      |
                      v
              Input Validation
                      |
                      v
               LangGraph Agent
                      |
                      v
               Intent / Planner
                      |
              +-------+-------+
              |               |
              v               v
        Deterministic      Retriever
          Handling             |
                              v
                      Gemini Embeddings
                              |
                              v
                         Qdrant Cloud
                              |
                              v
                         FlashRank
                          Reranking
                              |
                              v
                       Relevant Context
                              |
                              v
                       LLM Responder
                              |
                              v
                     Structured Response
```

## Technology Stack

| Category | Technology |
|---|---|
| Programming Language | Python |
| Agent Framework | LangGraph |
| Backend | FastAPI |
| Frontend | Streamlit |
| Vector Database | Qdrant Cloud |
| Embedding Model | Google Gemini |
| LLM Inference | Groq |
| Reranking | FlashRank |
| Evaluation Framework | RAGAS |
| Observability | Logfire | LangSmith
| Package Management | uv |

### 2. Agent Workflow Architecture

The application uses LangGraph to orchestrate query processing,
retrieval, and response generation.

![Agent Workflow](docs/images/agent-workflow.png)

## RAG Evaluation Results

The project includes a dedicated RAGAS evaluation pipeline and Streamlit dashboard.

The recorded evaluation run contains 15 test samples and six evaluation metrics.

| Evaluation Metric | Score |
|---|---:|
| Faithfulness | 0.911 |
| Answer Relevancy | 0.909 |
| Context Precision | 0.841 |
| Context Recall | 0.967 |
| Answer Correctness | 0.656 |
| Tool Correctness | 1.000 |

**Evaluation Configuration**

- Evaluation judge: `openai/gpt-oss-120b` through Groq.
- Maximum contexts per sample: 5.
- Context truncation: 2,000 characters per chunk.
- Answer truncation: 2,000 characters.
- Tool Correctness: Custom Jaccard-style comparison.

These scores represent one recorded evaluation run and are not guarantees of performance on unseen data.

**Detailed Evaluation Report:** [View RAGAS Evaluation PDF](evals/results/RAGAS_Evaluation_Report.pdf)

### RAGAS Evaluation Dashboard
![RAGAS Dashboard](docs/images/ragas-dashboard.png)

## Project Structure

```text
Enterprise-Grade-RAG-Applications/
│
├── app/
│   ├── agents/
│   │   ├── nodes/
│   │   │   ├── planner.py
│   │   │   ├── retriever.py
│   │   │   └── responder.py
│   │   ├── graph.py
│   │   └── state.py
│   │
│   ├── gateway/
│   ├── guardrails/
│   ├── ingestion/
│   │   ├── chunking/
│   │   └── loaders/
│   ├── services/
│   │   └── retrieval/
│   ├── config.py
│   └── main.py
│
├── evals/
│   ├── results/
│   ├── app.py
│   ├── metrics.py
│   ├── pipeline.py
│   ├── guardrails_eval.py
│   ├── golden_dataset.json
│   └── intent_dataset.json
│
├── ui/
│   └── app.py
│
├── src/
├── .env.example
├── .gitignore
├── pyproject.toml
├── requirements.txt
├── uv.lock
└── README.md
```

## Installation and Setup

### Prerequisites

- Python version specified in `.python-version`.
- uv package manager.
- Qdrant Cloud account.
- Google Gemini API key.
- Groq API key.
- Logfire token.

### 1. Clone the Repository

```bash
git clone https://github.com/akankshagupta8899-cpu/Enterprise-Grade-RAG-Applications.git

cd Enterprise-Grade-RAG-Applications
```

### 2. Install Dependencies

```bash
uv sync
```

### 3. Configure Environment Variables

Create your local `.env` file:

```powershell
Copy-Item .env.example .env
```

Configure the required credentials:

| Variable | Purpose |
|---|---|
| `GEMINI_API_KEY` | Gemini embeddings |
| `QDRANT_CLUSTER_ENDPOINT` | Qdrant Cloud endpoint |
| `QDRANT_API_KEY` | Qdrant authentication |
| `GROQ_API_KEY` | Primary LLM |
| `GROQ_FALLBACK_API_KEY` | Fallback LLM |
| `JUDGE_GROQ` | RAGAS evaluation judge |
| `LOGFIRE_TOKEN` | Application observability |

Additional model and observability settings are documented in `.env.example`.

Never commit real credentials or API keys.

### 4. Start the FastAPI Backend

```bash
uv run uvicorn app.main:app --reload
```

API documentation:

`http://127.0.0.1:8000/docs`

### 5. Start the Streamlit Application

Open another terminal:

```bash
uv run streamlit run ui/app.py
```

### 6. Launch the RAGAS Evaluation Dashboard

```bash
uv run streamlit run evals/app.py
```

## API Documentation

### Query Endpoint

**POST `/query`**

Accepts a user question and an optional conversation thread ID.

Example request:

```json
{
  "q": "How do you start Redis for a Kubernetes work queue?",
  "thread_id": "default_user"
}
```

The API returns:

- Question
- Generated answer
- Detected intent
- Workflow plan
- Execution status
- Retrieved sources

### Health / Root Endpoint

**GET `/`**

Returns an API status message.

### Graph Visualization

**GET `/graph`**

Returns a PNG visualization of the LangGraph workflow.

## ☁️ AWS EC2 Deployment

The Enterprise-Grade RAG Application was deployed on **AWS EC2 (Ubuntu 24.04)** in the Mumbai (`ap-south-1`) region.

### Deployment Architecture

- **Frontend:** Streamlit — Port `8501`
- **Backend:** FastAPI — Port `8000` (localhost only)
- **Evaluation Dashboard:** RAGAS / Streamlit — Port `8502` (private, manually started)
- **Process Management:** Linux `systemd` services
- **Vector Database:** Qdrant Cloud
- **LLM & Embeddings:** Groq and Google Gemini

### Application Services

The backend and main Streamlit UI are configured as systemd services:

- `rag-backend.service` — FastAPI backend
- `rag-ui.service` — Streamlit frontend

Both services are enabled to start automatically when the EC2 instance boots.

### Running the Deployment

1. Start the EC2 instance from AWS Console.
2. Wait until instance status checks pass.
3. Backend and frontend services start automatically.
4. Temporarily allow inbound TCP port `8501` from an authorized source for the demo.
5. Access the application at `http://<EC2-PUBLIC-IP>:8501`.
6. Remove the temporary inbound rule after the demo.
7. Stop the EC2 instance when it is no longer needed.

### Security Considerations

- SSH access (port `22`) is restricted to the authorized client IP.
- FastAPI backend (port `8000`) is not directly exposed publicly.
- RAGAS dashboard (port `8502`) is not publicly exposed.
- Streamlit demo access on port `8501` is temporary and should be restricted to trusted users.

**Note:** The EC2 public IPv4 address may change after stopping and restarting the instance. Attached EBS storage may continue to incur charges while the instance is stopped.

## Security and Data Handling

- Credentials are managed through environment variables.
- `.env` and local datasets are excluded from Git tracking.
- Input validation and deterministic guardrails protect the query workflow.
- The original knowledge-base documents are not included in this repository.
- Users must configure their own knowledge base and service credentials.

## Current Scope and Limitations

This application is designed around a domain-specific technical knowledge base.

To reproduce the complete workflow, configure a compatible Qdrant collection, provide source documents, and set up the required external API credentials.

Evaluation results depend on the knowledge base, test samples, model configuration, and evaluation settings.

---

## Author

**Akanksha Gupta**

- GitHub: [akankshagupta8899-cpu](https://github.com/akankshagupta8899-cpu)
- LinkedIn: [Akanksha Gupta](https://linkedin.com/in/akanksha-gupta-954615355/)
