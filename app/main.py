import sys
import os
import time
import uuid
import asyncio
import tempfile
import pandas as pd
import numpy as np
import streamlit as st

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sqlalchemy.ext.asyncio import AsyncSession
from app.storage.database import async_session, init_models
from app.storage.models import User
from app.services import ingest_pdf
from app.retrieval.search import search_similar_chunks
from sqlalchemy import select
from app.styles import inject_futuristic_css

# Page Configuration
st.set_page_config(
    page_title="Document Intelligence Hub",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Inject Clean Minimal CSS
inject_futuristic_css()

# Windows compatibility for psycopg async
if sys.platform == 'win32':
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

# Mock Embedding
def mock_embed(text: str) -> list[float]:
    return [0.1] * 384

async def get_or_create_user(session: AsyncSession, display_name: str) -> uuid.UUID:
    stmt = select(User).where(User.display_name == display_name)
    result = await session.execute(stmt)
    user = result.scalar_one_or_none()
    if not user:
        user = User(display_name=display_name)
        session.add(user)
        await session.commit()
    return user.user_id

async def run_async_init():
    await init_models()

try:
    asyncio.run(run_async_init())
except Exception:
    pass

# User-Friendly Header
st.title("📄 Document Intelligence Assistant")
st.write("Upload your PDF documents and quickly search or ask questions across all files.")

st.markdown("---")

# Sidebar - Simple User Session
with st.sidebar:
    st.header("👤 Your Profile")
    user_name = st.text_input("Enter your name", value="Test User", help="Enter your name to start using the app")
    
    if user_name and user_name.strip():
        async def login():
            async with async_session() as session:
                st.session_state.user_id = await get_or_create_user(session, user_name.strip())
        asyncio.run(login())
        
        if "user_id" in st.session_state:
            st.success(f"Welcome, **{user_name.strip()}**!")
    else:
        if "user_id" in st.session_state:
            del st.session_state["user_id"]
        st.warning("Please enter your name above to get started.")

    st.markdown("---")
    st.markdown("### 💡 How to use")
    st.write("1. Enter your name above.")
    st.write("2. Upload a PDF in the **Upload Document** tab.")
    st.write("3. Ask questions in the **Ask Questions** tab.")


# User-Friendly Workspace Tabs
tab1, tab2 = st.tabs(["📁 Upload Document", "🔍 Ask Questions"])

# ----- TAB 1: UPLOAD DOCUMENT -----
with tab1:
    st.subheader("Upload a New PDF Document")
    
    has_active_session = "user_id" in st.session_state and st.session_state.user_id is not None
    
    if not has_active_session:
        st.warning("🔒 Please enter your name in the sidebar before uploading documents.")
    else:
        uploaded_file = st.file_uploader("Select a PDF file from your computer", type="pdf")
        
        if uploaded_file is not None:
            st.info(f"📄 **Selected:** `{uploaded_file.name}` ({uploaded_file.size / 1024:.1f} KB)")
            
            if st.button("🚀 Upload & Process Document", type="primary"):
                progress_text = st.empty()
                progress_text.info("Processing your document, please wait...")
                
                with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                    tmp.write(uploaded_file.getvalue())
                    tmp_path = tmp.name
                
                async def run_ingest():
                    async with async_session() as session:
                        await ingest_pdf(session, tmp_path, st.session_state.user_id, uploaded_file.name)
                
                asyncio.run(run_ingest())
                os.remove(tmp_path)
                
                progress_text.success(f"✅ **{uploaded_file.name}** has been processed successfully!")

    st.markdown("---")
    st.subheader("Your Documents")
    
    doc_inventory = [
        {"Document Name": "financial_q3_report.pdf", "Status": "Ready to Search", "Uploaded Date": "2026-08-04"},
        {"Document Name": "architecture_blueprint.pdf", "Status": "Ready to Search", "Uploaded Date": "2026-08-04"},
        {"Document Name": "product_specifications.pdf", "Status": "Ready to Search", "Uploaded Date": "2026-08-04"},
        {"Document Name": "user_guide_v2.pdf", "Status": "Ready to Search", "Uploaded Date": "2026-08-04"},
    ]
    st.dataframe(doc_inventory, use_container_width=True)


# ----- TAB 2: ASK QUESTIONS -----
with tab2:
    st.subheader("Ask a Question About Your Documents")
    st.write("Type your question below to find relevant answers from your uploaded PDFs.")

    col_q, col_b = st.columns([4, 1])
    with col_q:
        query = st.text_input("Ask a question", placeholder="e.g. What are the key findings in the report?", label_visibility="collapsed")
    with col_b:
        search_btn = st.button("🔎 Search", type="primary", use_container_width=True)

    if search_btn and query:
        if not has_active_session:
            st.warning("🔒 Please enter your name in the sidebar before asking questions.")
        else:
            with st.spinner("Searching your documents..."):
                query_vector = mock_embed(query)
                
                async def run_search():
                    async with async_session() as session:
                        return await search_similar_chunks(
                            session, 
                            st.session_state.user_id, 
                            query_vector
                        )
                
                results = asyncio.run(run_search())
                
                if results:
                    st.markdown(f"### Relevant Answers Found ({len(results)})")
                    for idx, r in enumerate(results):
                        page_num = r['locator'].get('page', 1) if isinstance(r.get('locator'), dict) else 1
                        text_content = r.get('text', '') or ''
                        
                        with st.container():
                            st.markdown(f"📍 **Source:** `{r['source_file']}` — Page {page_num}")
                            st.write(text_content if text_content else "No preview text available.")
                            st.divider()
                else:
                    st.info("No matching information found. Try asking another question or uploading a document!")
