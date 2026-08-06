# Multi-Agent Multi-Format Document Query System

This system accepts and processes combination of PDF, PPT/PPTX, CSV, LAS, Excel, DOCX, HTML, and XML files, allowing users to query them with natural-language questions through a LangGraph workflow.

## Owner Boundary: Intern 2
As Intern 2, this project codebase establishes the foundational contracts and ingestion services for document-based inputs (PDF, PPT/PPTX, and DOCX).

---

## Getting Started

### 1. Requirements
- Python 3.11
- LibreOffice (for legacy `.ppt` to `.pptx` conversion)

### 2. Installation
Install the project dependencies in a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 3. Environment Variables
Copy `.env.example` to `.env` and adjust the variables as needed:

```bash
cp .env.example .env
```

### 4. Running the Tests
To verify the document parsers and services, run the pytest suite:

```bash
pytest tests/test_backend_documents.py
```

## Architecture Decisions & Limitations
- **Architecture**: A bounded service layer architecture using LangGraph with 5 specialized AI agents and one deterministic validation gate.
- **Model Serving**: Uses Ollama for laptop demonstrations; production should scale to vLLM.
- **Data Stores**: PostgreSQL with pgvector is used for metadata, ownership, semantic chunk embeddings, and citations.
- **Determinism**: Calculations and validation are handled deterministically; arbitrary LLM code generation (SQL/Python) is prohibited.

## Test Section & QA Matrix
- **Testing Approach**: Tests combine unit, integration, and End-to-End checks via pytest.
- **QA Strategy**: The system relies heavily on deterministic boundaries (e.g., citation validation, prompt-injection gates) tested against specifically crafted data fixtures under `tests/fixtures/`. See `docs/test_report.md` for exact execution records.

## vLLM Production Note
For production workloads supporting concurrent user sessions, local Ollama serving must be replaced with vLLM (or equivalent high-throughput serving infrastructure). This requires updating the model endpoint variables in `.env`.

## Live Demo Recovery Script
If the system becomes unresponsive or errors during the live demonstration, use the following quick-recovery script:
```bash
# 1. Stop and recreate the containers (clears bad state, keeps volume data)
docker-compose down
docker-compose up -d

# 2. Reset the active Streamlit session (clears user context issues)
# Refresh your browser window running Streamlit (http://localhost:8501)
```
