import os
import json
import datetime
from typing import Dict, Any

class AuditLogger:
    """
    B05: Audit-event capture for release evidence.
    Logs every validation decision (PASS/REJECT/REVISE) and its failure reasons.
    """
    def __init__(self, log_dir: str = "evidence"):
        self.log_dir = log_dir
        if not os.path.exists(self.log_dir):
            os.makedirs(self.log_dir)
            
        self.log_file = os.path.join(self.log_dir, "validation_audit.jsonl")

    def log_validation_event(self, session_id: str, user_id: str, passed: bool, reasons: list, draft_content: str):
        """Records a validation event to the audit log."""
        event = {
            "timestamp": datetime.datetime.utcnow().isoformat(),
            "session_id": session_id,
            "user_id": user_id,
            "validation_passed": passed,
            "failure_reasons": reasons,
            "draft_content_preview": draft_content[:200]  # Just a preview to save space
        }
        
        with open(self.log_file, "a", encoding="utf-8") as f:
            f.write(json.dumps(event) + "\n")
            
        return event

# Global instance for the application to use
audit_logger = AuditLogger()
