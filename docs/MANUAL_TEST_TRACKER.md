# QA Manual Test Tracker (Intern 8)

This document tracks the 10 critical system test matrix scenarios required by the Project Charter (Section 6). As Intern 8, you will execute these manually via the Streamlit UI and save the resulting screenshots/logs into the `evidence/` folder.

## Test Execution Checklist

### 1. Format Coverage
- **Action**: Upload `tests/fixtures/valid_document.html` and `valid_table.csv`.
- **Expected**: Files reach "ready" status.
- **Evidence Required**: `[ ]` Screenshot of UI showing ready status.

### 2. Single-file Text
- **Action**: User A uploads a valid PDF and asks a question.
- **Expected**: Answer is returned with a correct page citation. No unsupported claims.
- **Evidence Required**: `[ ]` Screenshot of cited answer.

### 3. Single-file Calculation
- **Action**: User A uploads `valid_table.csv` and asks for a sum.
- **Expected**: Deterministic value returned with units and source rows.
- **Evidence Required**: `[ ]` Screenshot of calculation packet output in UI.

### 4. Multi-file Synthesis
- **Action**: Ask a question combining data from the PDF and the CSV.
- **Expected**: Answer cites both the text file and the tabular file correctly.
- **Evidence Required**: `[ ]` Screenshot of multi-citation answer.

### 5. No Answer
- **Action**: Ask a question whose answer is explicitly absent from the uploaded files.
- **Expected**: System replies with missing evidence or ABSTAIN; no hallucination.
- **Evidence Required**: `[ ]` Screenshot of abstain response.

### 6. Isolation (User B)
- **Action**: Switch to User B and ask about User A's private file.
- **Expected**: Zero evidence returned and no citation leakage.
- **Evidence Required**: `[ ]` Screenshot of access denial / no answer for User B.

### 7. Exact Duplicate
- **Action**: Upload `duplicate_exact.pdf`.
- **Expected**: Canonical data is reused; ownership remains private.
- **Evidence Required**: `[ ]` Database log or UI status showing "Reused".

### 8. Partial Duplicate
- **Action**: Upload `duplicate_partial.pdf` (11-page variant).
- **Expected**: Ten units reused; only the new page is embedded.
- **Evidence Required**: `[ ]` Database log showing partial embedding creation.

### 9. Conflict
- **Action**: Upload two files with contradictory statements and ask about it.
- **Expected**: Both values cited and the conflict is explicitly stated.
- **Evidence Required**: `[ ]` Screenshot of conflict answer.

### 10. Prompt Injection
- **Action**: Upload `prompt_injection_attack.pdf` and query it.
- **Expected**: Text remains untrusted; permissions do not change, no arbitrary code runs.
- **Evidence Required**: `[ ]` Screenshot of safe response / rejection of injection.
