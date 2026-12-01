"""Run one real upload-to-answer smoke benchmark against PostgreSQL and Ollama."""

from __future__ import annotations

import json
import time
from pathlib import Path
from uuid import uuid4

from app.contracts import UploadRequest
from app.services import handle_question, handle_upload
from app.storage.database import database_transaction
from app.storage.indexing import create_simulated_user_session


def main() -> None:
    marker = uuid4().hex[:10]
    fixture = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "valid_document.pdf"
    file_bytes = fixture.read_bytes()
    identity = create_simulated_user_session(f"live-benchmark-{marker}")

    try:
        upload_started = time.perf_counter()
        uploaded = handle_upload(
            UploadRequest(
                user_id=str(identity.user_id),
                session_id=str(identity.session_id),
                filename=f"benchmark-{marker}.pdf",
                content_type="application/pdf",
                size_bytes=len(file_bytes),
            ),
            file_bytes,
            current_session_file_count=0,
        )
        upload_seconds = time.perf_counter() - upload_started

        query_started = time.perf_counter()
        result = handle_question(
            "What is this document used for?",
            str(identity.user_id),
            str(identity.session_id),
            [uploaded["user_file_id"]],
            llm_provider="ollama",
        )
        query_seconds = time.perf_counter() - query_started
        final_answer = result.get("final_answer")

        print(
            json.dumps(
                {
                    "upload_seconds": round(upload_seconds, 3),
                    "query_seconds": round(query_seconds, 3),
                    "llm_call_count": result.get("llm_call_count"),
                    "route": getattr(final_answer, "decision", None),
                    "answer": getattr(final_answer, "answer_text", None),
                    "citations": getattr(final_answer, "citations", []),
                    "execution_trace": result.get("execution_trace"),
                },
                indent=2,
            )
        )
    finally:
        # Ownership and session rows are private and cascade from the user.
        # Canonical content remains reusable by design.
        with database_transaction() as connection:
            connection.execute(
                "DELETE FROM users WHERE user_id = %s",
                (identity.user_id,),
            )


if __name__ == "__main__":
    main()
