## 📁 Project Structure

```text
Enterprise-Grade-RAG-Applications/
│
├── app/
│   ├── agents/             # Agentic RAG workflow
│   ├── gateway/            # LLM gateway
│   ├── guardrails/         # Input validation and security
│   ├── ingestion/          # Document ingestion
│   ├── services/           # Application services
│   ├── config.py           # Environment configuration
│   └── main.py             # FastAPI application entry point
│
├── DATA/                   # Original knowledge-base documents
├── processed_data/         # Processed documents and metadata
│
├── evals/
│   ├── results/            # Evaluation reports and results
│   ├── app.py               # RAGAS evaluation dashboard
│   ├── pipeline.py          # Evaluation pipeline
│   ├── metrics.py           # Evaluation metrics
│   └── guardrails_eval.py   # Guardrails evaluation
│
├── src/
│   └── enterprise_grade_rag_applications/
│
├── ui/
│   ├── app.py               # Streamlit interface
│   └── st_cloud_ui.py
│
├── .streamlit/              # Streamlit configuration
├── .env.example             # Environment variable template
├── .gitignore
├── .python-version
├── pyproject.toml
├── requirements.txt
├── uv.lock
└── README.md
```

## ▶️ Running the Application

### 1. Start the FastAPI Backend

```bash
uv run uvicorn app.main:app --reload
```

API documentation: `http://127.0.0.1:8000/docs`

### 2. Start the Streamlit Frontend

Open a separate terminal:

```bash
uv run streamlit run ui/app.py
```

### 3. Run the RAGAS Evaluation Dashboard

```bash
uv run streamlit run evals/app.py
```