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
