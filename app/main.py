"""
app/main.py

Streamlit UI for the Multi-Agent Document Query System.
Owner: Intern 7

Responsibilities:
  - Simulated user selection (name input → get_or_create user in DB)
  - Session creation: session_id generated server-side, stored immutably in st.session_state
  - Multi-file upload: all 8 supported types, 5-file session limit enforcement
  - Document manifest: real DB-backed table for current session's files
  - Chat-style Q&A: routes through Intern 6's LangGraph agent pipeline
  - Citation, conflict, and calculation rendering from FinalAnswer
  - Session isolation: chat + manifest cleared when user or session changes
"""

from __future__ import annotations

import asyncio
import os
import sys
import tempfile
import uuid
from typing import List, Optional

import streamlit as st
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

# ── path fix for local dev ────────────────────────────────────────────────────
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# ── Windows async fix ─────────────────────────────────────────────────────────
if sys.platform == "win32":
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

from app.services import MAX_FILES_PER_SESSION, ALLOWED_EXTENSIONS, ValidationError, validate_upload_request
from app.contracts import UploadRequest
from app.storage.database import async_session, init_models
from app.storage.models import User, Session as DBSession, UserFile, SessionManifestEntry
from app.styles import inject_futuristic_css

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Document Intelligence Assistant",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded",
)

inject_futuristic_css()

# ── DB initialisation (once per process) ─────────────────────────────────────
@st.cache_resource(show_spinner=False)
def _init_db():
    try:
        asyncio.run(init_models())
    except Exception:
        pass  # DB may not be available in offline/dev mode

_init_db()


# ─────────────────────────────────────────────────────────────────────────────
# Async DB helpers
# ─────────────────────────────────────────────────────────────────────────────
async def _get_or_create_user(display_name: str) -> uuid.UUID:
    async with async_session() as session:
        stmt = select(User).where(User.display_name == display_name)
        result = await session.execute(stmt)
        user = result.scalar_one_or_none()
        if not user:
            user = User(display_name=display_name)
            session.add(user)
            await session.commit()
            await session.refresh(user)
        return user.user_id


async def _create_session(user_id: uuid.UUID) -> uuid.UUID:
    async with async_session() as session:
        db_session = DBSession(user_id=user_id)
        session.add(db_session)
        await session.commit()
        await session.refresh(db_session)
        return db_session.session_id


async def _get_session_files(user_id: uuid.UUID, session_id: uuid.UUID) -> List[dict]:
    """Return list of files for the current session from DB."""
    async with async_session() as session:
        stmt = (
            select(UserFile, SessionManifestEntry)
            .join(
                SessionManifestEntry,
                SessionManifestEntry.user_file_id == UserFile.user_file_id,
            )
            .where(
                SessionManifestEntry.session_id == session_id,
                SessionManifestEntry.user_id == user_id,
            )
        )
        result = await session.execute(stmt)
        rows = result.all()
        files = []
        for user_file, manifest_entry in rows:
            files.append(
                {
                    "Document Name": user_file.original_filename,
                    "Type": user_file.detected_type.upper(),
                    "Status": user_file.status.replace("_", " ").title(),
                    "Uploaded": manifest_entry.added_at.strftime("%Y-%m-%d %H:%M")
                    if manifest_entry.added_at
                    else "—",
                    "user_file_id": str(user_file.user_file_id),
                }
            )
        return files


def _add_file_to_session(
    user_id: uuid.UUID,
    session_id: uuid.UUID,
    filename: str,
    file_bytes: bytes,
    current_session_file_count: int,
) -> Optional[str]:
    """
    Processes the uploaded file via handle_upload service, which parses
    and indexes the document.
    Returns notice message string on success (e.g. duplicate notice), or None.

    NOTE: This is intentionally a synchronous function because handle_upload
    calls Intern 4's synchronous psycopg database layer (database_transaction).
    Wrapping it in async adds no value and blocks the event loop anyway.
    """
    from app.services import handle_upload
    import mimetypes

    mime_type, _ = mimetypes.guess_type(filename)
    if not mime_type:
        mime_type = "application/octet-stream"

    req = UploadRequest(
        user_id=str(user_id),
        session_id=str(session_id),
        filename=filename,
        content_type=mime_type,
        size_bytes=len(file_bytes),
    )

    # Synchronous call — handle_upload runs parsing, hashing, storage indexing
    res = handle_upload(req, file_bytes, current_session_file_count)

    dup_kind = res.get("duplicate_kind")
    if dup_kind == "exact_file_reuse":
        return f"♻️ '{filename}' already indexed — reused from previous upload."
    elif dup_kind in ["normalized_document_reuse", "partial_content_reuse"]:
        return f"♻️ '{filename}' shares content with another document — reused existing chunks."

    return None



async def _get_manifest_ids(user_id: uuid.UUID, session_id: uuid.UUID) -> List[str]:
    """Return list of user_file_id strings for the current session (authorized manifest)."""
    async with async_session() as session:
        stmt = select(SessionManifestEntry.user_file_id).where(
            SessionManifestEntry.session_id == session_id,
            SessionManifestEntry.user_id == user_id,
        )
        result = await session.execute(stmt)
        return [str(row[0]) for row in result.all()]


# ─────────────────────────────────────────────────────────────────────────────
# Session state helpers
# ─────────────────────────────────────────────────────────────────────────────
def _reset_session_state():
    """Clear all mutable session state when user or session changes."""
    for key in ["session_id", "chat_history", "manifest_file_count"]:
        st.session_state.pop(key, None)


def _is_logged_in() -> bool:
    return (
        "user_id" in st.session_state
        and st.session_state.user_id is not None
        and "session_id" in st.session_state
        and st.session_state.session_id is not None
    )


# ─────────────────────────────────────────────────────────────────────────────
# Header
# ─────────────────────────────────────────────────────────────────────────────
with st.container(border=True):
    st.markdown(
        """
        <div style='text-align: center; padding: 1rem 0;'>
            <h1 style='background: linear-gradient(135deg, #1E293B 0%, #50B848 100%); 
                       -webkit-background-clip: text; 
                       -webkit-text-fill-color: transparent; 
                       display: inline-block; 
                       margin-bottom: 0.5rem;
                       font-size: 2.8rem;
                       font-weight: 800;
                       letter-spacing: -0.03em;'>
                📄 Document Intelligence Assistant
            </h1>
            <p style='color: #64748B; font-size: 1.1rem; margin-bottom: 0;'>
                Upload documents and ask questions — powered by a multi-agent AI pipeline.
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )


# ─────────────────────────────────────────────────────────────────────────────
# Sidebar — User identity & session management
# ─────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    with st.container(border=True):
        st.header("👤 Your Profile")
    
        user_name = st.text_input(
            "Display Name",
            placeholder="Enter your name",
            help="Enter your name to start a new session.",
        )

    if st.button("▶ Start New Session", type="primary", width="stretch"):
        if not user_name or not user_name.strip():
            st.warning("Please enter your name first.")
        else:
            name = user_name.strip()
            try:
                uid = asyncio.run(_get_or_create_user(name))
                sid = asyncio.run(_create_session(uid))
                # Store immutably — only overwritten when user clicks "Start New Session"
                _reset_session_state()
                st.session_state.user_id = uid
                st.session_state.session_id = sid
                st.session_state.display_name = name
                st.session_state.chat_history = []
                st.session_state.manifest_file_count = 0
                st.rerun()
            except Exception as e:
                st.error(f"Could not start session: {e}")

    if _is_logged_in():
        st.success(f"✅ Logged in as **{st.session_state.get('display_name', 'User')}**")
        st.caption(f"Session ID: `{str(st.session_state.session_id)[:8]}...`")

        if st.button("🔄 New Session", width="stretch"):
            name = st.session_state.get("display_name", "")
            try:
                sid = asyncio.run(_create_session(st.session_state.user_id))
                _reset_session_state()
                st.session_state.session_id = sid
                st.session_state.chat_history = []
                st.session_state.manifest_file_count = 0
                st.session_state.display_name = name
                st.rerun()
            except Exception as e:
                st.error(f"Could not create new session: {e}")
    else:
        st.info("Enter your name and click **Start New Session** to begin.")

    st.divider()
    with st.container(border=True):
        st.markdown("### 💡 How to use")
        st.write("1. Enter your name and start a session.")
        st.write("2. Upload documents (PDF, PPTX, DOCX, CSV, XLS, XLSX, LAS, HTML).")
        st.write("3. Ask questions — the AI pipeline searches and synthesizes answers.")
        st.write("4. Start a **New Session** to clear your workspace.")


# ─────────────────────────────────────────────────────────────────────────────
# Main tabs
# ─────────────────────────────────────────────────────────────────────────────
tab1, tab2 = st.tabs(["📁 Upload Documents", "🔍 Ask Questions"])


# ═════════════════════════════════════════════════════════════════════════════
# TAB 1 — UPLOAD DOCUMENTS
# ═════════════════════════════════════════════════════════════════════════════
with tab1:
    st.subheader("Upload Documents")

    if not _is_logged_in():
        st.warning("🔒 Please enter your name and start a session (sidebar) before uploading.")
    else:
        file_count = st.session_state.get("manifest_file_count", 0)
        remaining = MAX_FILES_PER_SESSION - file_count

        # Display any accumulated notices from the last upload run
        if "upload_notices" in st.session_state and st.session_state.upload_notices:
            for n_type, n_msg in st.session_state.upload_notices:
                if n_type == "error":
                    st.error(n_msg)
                elif n_type == "success":
                    st.success(n_msg)
                else:
                    st.info(n_msg)
            st.session_state.upload_notices = []

        if remaining <= 0:
            st.error(
                f"📋 File limit exceeded: you have already uploaded {MAX_FILES_PER_SESSION} files. "
                "Start a **New Session** in the sidebar to upload more."
            )
        else:
            allowed_ext_display = ", ".join(sorted(ALLOWED_EXTENSIONS))
            st.caption(f"Supported types: `{allowed_ext_display}` · Limit: {remaining} more file(s) this session.")

            uploaded_files = st.file_uploader(
                "Select files",
                accept_multiple_files=True,
                type=[e.lstrip(".") for e in ALLOWED_EXTENSIONS],
                label_visibility="collapsed",
            )

            if uploaded_files:
                if len(uploaded_files) > remaining:
                    st.error(f"❌ File limit exceeded: You selected {len(uploaded_files)} files, but you only have room for {remaining} more in this session. Please click the 'X' on some files to remove them.")
                    st.button("🚀 Upload & Process", type="primary", disabled=True)
                else:
                    if st.button("🚀 Upload & Process", type="primary"):
                        st.session_state.upload_notices = []
                        files_to_process = uploaded_files
                        progress = st.progress(0, text="Starting upload...")
                        success_count = 0

                        for i, uploaded_file in enumerate(files_to_process):
                            file_bytes = uploaded_file.read()
                            filename = uploaded_file.name
                            progress.progress(
                                (i) / len(files_to_process),
                                text=f"Processing `{filename}`...",
                            )

                            # Validate via services.py
                            from app.services import validate_upload_request, ValidationError
                            try:
                                req = UploadRequest(
                                    user_id=str(st.session_state.user_id),
                                    session_id=str(st.session_state.session_id),
                                    filename=filename,
                                    content_type=uploaded_file.type or "application/octet-stream",
                                    size_bytes=len(file_bytes),
                                )
                                validate_upload_request(req, file_bytes, file_count + success_count)
                            except ValidationError as ve:
                                st.session_state.setdefault("upload_notices", []).append(("error", f"❌ `{filename}`: {ve}"))
                                continue

                            # Store in DB
                            try:
                                notice = _add_file_to_session(
                                    st.session_state.user_id,
                                    st.session_state.session_id,
                                    filename,
                                    file_bytes,
                                    file_count + success_count,
                                )
                                if notice:
                                    st.session_state.setdefault("upload_notices", []).append(("info", notice))
                                else:
                                    st.session_state.setdefault("upload_notices", []).append(("success", f"✅ `{filename}` uploaded successfully."))
                                    success_count += 1
                            except Exception as e:
                                st.session_state.setdefault("upload_notices", []).append(("error", f"❌ `{filename}`: Upload failed — {e}"))

                        progress.progress(1.0, text="Done!")
                        st.session_state.manifest_file_count = file_count + success_count
                        st.rerun()

    # ── Document manifest table ───────────────────────────────────────────────
    st.divider()
    st.subheader("📋 Your Documents (This Session)")

    if not _is_logged_in():
        st.caption("No active session.")
    else:
        try:
            session_files = asyncio.run(
                _get_session_files(
                    st.session_state.user_id,
                    st.session_state.session_id,
                )
            )
            if session_files:
                display_cols = ["Document Name", "Type", "Status", "Uploaded"]
                import pandas as pd
                df = pd.DataFrame(session_files)[display_cols]
                st.dataframe(df, use_container_width=True, hide_index=True)
                # Keep file count accurate
                st.session_state.manifest_file_count = len(session_files)
            else:
                st.info("No documents uploaded in this session yet.")
        except Exception as e:
            st.warning(f"Could not load document list: {e}")


# ═════════════════════════════════════════════════════════════════════════════
# TAB 2 — ASK QUESTIONS (Chat interface)
# ═════════════════════════════════════════════════════════════════════════════
with tab2:
    st.subheader("Ask a Question")

    # Model Selector
    llm_choice = st.selectbox(
        "Select LLM Model",
        options=["Groq API", "Ollama Local"],
        index=0,
        help="Select which AI model to use for query planning and synthesis."
    )
    st.session_state.llm_provider = "groq" if llm_choice == "Groq API" else "ollama"

    if not _is_logged_in():
        st.warning("🔒 Please enter your name and start a session (sidebar) before asking questions.")
    else:
        # Initialise chat history
        if "chat_history" not in st.session_state:
            st.session_state.chat_history = []

        # ── Render existing chat history ──────────────────────────────────────
        for msg in st.session_state.chat_history:
            avatar = ":material/person:" if msg["role"] == "user" else ":material/smart_toy:"
            with st.chat_message(msg["role"], avatar=avatar):
                st.markdown(msg["content"])

        # ── Question input ────────────────────────────────────────────────────
        query = st.chat_input("Ask a question about your documents…", submit_mode="stop")

        if not st.session_state.chat_history and not query:
            suggestions = {
                "📝 Summarize key points": "Summarize the key points of the documents.",
                "⚠️ What are the main risks?": "What are the main risks mentioned?",
                "📊 Extract numerical findings": "Extract the main numerical findings."
            }
            selected = st.pills("Try asking:", list(suggestions.keys()), label_visibility="collapsed")
            if selected:
                query = suggestions[selected]

        if query:
            # Add user message to history and display immediately
            st.session_state.chat_history.append({"role": "user", "content": query})
            with st.chat_message("user", avatar=":material/person:"):
                st.markdown(query)

            # ── Run agent pipeline ────────────────────────────────────────────
            with st.chat_message("assistant", avatar=":material/smart_toy:"):
                with st.spinner("Searching and synthesizing an answer…"):
                    try:
                        # Load authorized manifest from DB
                        manifest = asyncio.run(
                            _get_manifest_ids(
                                st.session_state.user_id,
                                st.session_state.session_id,
                            )
                        )

                        if not manifest:
                            response_md = (
                                "⚠️ **No documents in this session.**\n\n"
                                "Please upload at least one document in the **Upload Documents** tab before asking questions."
                            )
                            st.markdown(response_md)
                            st.session_state.chat_history.append(
                                {"role": "assistant", "content": response_md}
                            )
                        else:
                            from app.agents.graph import graph, make_initial_state

                            initial_state = make_initial_state(
                                user_id=str(st.session_state.user_id),
                                session_id=str(st.session_state.session_id),
                                authorized_manifest=manifest,
                                question=query,
                                chat_history=st.session_state.chat_history[-4:],
                                llm_provider=st.session_state.llm_provider,
                            )

                            result = graph.invoke(initial_state)
                            final_answer = result.get("final_answer")
                            errors = result.get("errors", [])
                            trace = result.get("execution_trace", [])
                            raw_calc_packets = result.get("calculation_packets", [])

                            if final_answer is None or final_answer.decision == "ABSTAIN":
                                response_md = (
                                    "🤔 **I wasn't able to find a confident answer.**\n\n"
                                    + (
                                        f"**Missing:** {', '.join(final_answer.missing_evidence)}"
                                        if final_answer and final_answer.missing_evidence
                                        else "Try rephrasing your question or uploading more relevant documents."
                                    )
                                )
                            else:
                                # Build rich response
                                parts = [f"### Answer\n\n{final_answer.answer_text}"]

                                if final_answer.confirmed_findings:
                                    unique_confirmed = list(dict.fromkeys(final_answer.confirmed_findings))
                                    parts.append(
                                        "**📌 Confirmed Findings:**\n"
                                        + "\n".join(f"- {f}" for f in unique_confirmed)
                                    )

                                if final_answer.calculated_findings:
                                    unique_calc = list(dict.fromkeys(final_answer.calculated_findings))
                                    parts.append(
                                        "**🔢 Calculated Results:**\n"
                                        + "\n".join(f"- {f}" for f in unique_calc)
                                    )

                                # ── Raw calculation detail (charter: operation, inputs, filters, result, units, source_rows)

                                if final_answer.conflicting_sources:
                                    unique_conflict = list(dict.fromkeys(final_answer.conflicting_sources))
                                    parts.append(
                                        "**⚠️ Conflicting Sources:**\n"
                                        + "\n".join(f"- {c}" for c in unique_conflict)
                                    )

                                if final_answer.partial_answers:
                                    unique_partial = list(dict.fromkeys(final_answer.partial_answers))
                                    parts.append(
                                        "**🔍 Partial Answers:**\n"
                                        + "\n".join(f"- {p}" for p in unique_partial)
                                    )

                                if final_answer.citations:
                                    unique_citations = list(dict.fromkeys(final_answer.citations))
                                    parts.append(
                                        "**📚 Citations:**\n"
                                        + "\n".join(f"- {c}" for c in unique_citations)
                                    )

                                if errors:
                                    parts.append(
                                        "**⚠️ Notices:**\n"
                                        + "\n".join(f"- {e}" for e in errors)
                                    )

                                response_md = "\n\n---\n\n".join(parts)

                            st.markdown(response_md)
                            st.session_state.chat_history.append(
                                {"role": "assistant", "content": response_md}
                            )

                            # ── Calculation traceability expander ─────────────────────────────
                            # Shows full raw CalculationPacket fields per charter requirement:
                            # operation, inputs, filters, result, units, source_rows
                            if raw_calc_packets:
                                with st.expander(f"🔢 Calculation Details ({len(raw_calc_packets)} operation(s))", expanded=False):
                                    for i, cp in enumerate(raw_calc_packets):
                                        st.markdown(f"**Operation {i+1}: `{cp.operation}`**")
                                        col_a, col_b = st.columns(2)
                                        with col_a:
                                            st.write("**Result:**", cp.result, cp.units or "")
                                            st.write("**Source File:**", cp.source_file)
                                            if cp.source_sheet:
                                                st.write("**Sheet:**", cp.source_sheet)
                                            st.write("**Status:**", cp.status)
                                        with col_b:
                                            if cp.inputs:
                                                st.write("**Inputs:**")
                                                st.json(cp.inputs)
                                            if cp.filters:
                                                st.write("**Filters:**")
                                                st.json(cp.filters)
                                        if cp.source_rows:
                                            st.write(f"**Source Rows ({len(cp.source_rows)}):**", ", ".join(cp.source_rows[:10]))
                                        if i < len(raw_calc_packets) - 1:
                                            st.divider()

                            # ── Execution trace expander (debug, hidden from normal users) ────
                            if trace:
                                with st.expander("🔎 Agent trace", expanded=False):
                                    st.code(" → ".join(trace), language=None)

                    except Exception as e:
                        err_str = str(e).lower()
                        if "429" in err_str or "rate_limit_exceeded" in err_str or "rate limit" in err_str:
                            error_msg = (
                                "🐢 **Whoops! We're moving too fast!**\n\n"
                                "The AI provider is enforcing a rate limit because we've processed a large number of tokens. "
                                "Please wait a couple of minutes before asking your next question."
                            )
                        else:
                            error_msg = (
                                f"❌ **An error occurred while processing your question.**\n\n"
                                f"Details: `{e}`\n\n"
                                "Please check the error details. If it's a connection issue, ensure the AI service (Groq/Ollama) is running."
                            )
                        st.error(error_msg)
                        st.session_state.chat_history.append(
                            {"role": "assistant", "content": error_msg}
                        )
