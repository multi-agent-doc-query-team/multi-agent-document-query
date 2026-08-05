"""
app/validation/audit.py
Intern 8 — Audit-event capture (§2.9 task 6 & §4)

Every call to validate_draft_answer() automatically records an audit event.
In Docker, mount the evidence/ directory as a named volume so logs survive
container restarts (see docker-compose.yml volume: audit_evidence).
"""

import os
import json
import datetime
from typing import List

from app.contracts import ValidationResult


class AuditLogger:
    """
    Writes one JSON-Lines record per validation event to an audit log file.

    Docker note: set the LOG_DIR environment variable (or mount the default
    'evidence/' path) to a named Docker volume so records persist across
    container restarts.
    """

    def __init__(self, log_dir: str | None = None):
        # Allow the Docker compose file to override via environment variable
        self.log_dir = log_dir or os.environ.get("AUDIT_LOG_DIR", "evidence")
        os.makedirs(self.log_dir, exist_ok=True)
        self.log_file = os.path.join(self.log_dir, "validation_audit.jsonl")

    def log_validation_event(
        self,
        session_id: str,
        user_id: str,
        result: ValidationResult,
        draft_content_preview: str = "",
    ) -> dict:
        """Records a validation outcome to the JSONL audit log."""
        event = {
            # Use timezone-aware UTC (datetime.utcnow() is deprecated in 3.12+)
            "timestamp": datetime.datetime.now(datetime.UTC).isoformat(),
            "session_id": session_id,
            "user_id": user_id,
            "validation_passed": result.passed,
            "failure_reasons": result.failure_reasons,
            "draft_content_preview": draft_content_preview[:200],
        }
        with open(self.log_file, "a", encoding="utf-8") as f:
            f.write(json.dumps(event) + "\n")
        return event


# Global instance — the graph layer calls this directly.
audit_logger = AuditLogger()
