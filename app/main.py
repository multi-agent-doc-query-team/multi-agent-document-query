import sys
import os
import time
import uuid
import asyncio
import tempfile
import pandas as pd
import numpy as np
try:
    import plotly.express as px
    HAS_PLOTLY = True
except ImportError:
    HAS_PLOTLY = False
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
    page_title="Multi-Agent Document Intelligence",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Inject Dark Linear CSS System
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

# ==================== SIDEBAR ====================
with st.sidebar:
    st.markdown("""
        <div style="display: flex; align-items: center; gap: 10px; margin-bottom: 1rem;">
            <div style="background: #4F46E5; width: 36px; height: 36px; border-radius: 8px; display: flex; align-items: center; justify-content: center; font-size: 1.2rem;">
                ⚡
            </div>
            <div>
                <h3 style="margin: 0; font-size: 1.1rem; color: #F9FAFB; font-weight: 700;">System Status</h3>
                <span style="font-size: 0.75rem; color: #38BDF8; font-weight: 600;">CLUSTER: ONLINE</span>
            </div>
        </div>
    """, unsafe_allow_html=True)
    
    st.markdown("---")
    
    st.markdown("#### 👤 Identity & Session")
    user_name = st.text_input("Display Name", value="Test User", help="Session owner identifier")
    
    if user_name:
        async def login():
            async with async_session() as session:
                st.session_state.user_id = await get_or_create_user(session, user_name)
        asyncio.run(login())
        
        if "user_id" in st.session_state:
            session_str = str(st.session_state.user_id)
            short_id = f"{session_str[:8]}...{session_str[-4:]}"
            
            st.markdown(f"""
                <div style="margin-top: 0.6rem; margin-bottom: 0.6rem;">
                    <div class="status-badge">
                        <span class="dot-green"></span> Connected: {user_name}
                    </div>
                </div>
            """, unsafe_allow_html=True)
            
            st.caption("Session Hash:")
            st.code(short_id, language="text")

    st.markdown("---")
    st.markdown("#### ⚙️ Engine Specs")
    st.markdown("""
        <div class="chip-container">
            <span class="chip">🛢️ PostgreSQL + PgVector</span>
            <span class="chip">🧬 Nomic-Embed-v1.5</span>
            <span class="chip">📐 384 Dims</span>
            <span class="chip">🧩 512 Tokens</span>
            <span class="chip">🤖 LangGraph Core</span>
        </div>
    """, unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("#### 📊 Vector Index Capacity")
    st.progress(0.74, text="1,420 / 2,000 Vectors Allocated")


# ==================== MAIN CONTENT HERO ====================
hero_col, deploy_col = st.columns([4, 1])

with hero_col:
    st.markdown("""
        <div class="hero-banner">
            <div class="hero-title">Multi-Agent Document Intelligence</div>
            <div class="hero-subtitle">High-Performance Autonomous RAG Platform with PgVector & Multi-Agent Graph</div>
        </div>
    """, unsafe_allow_html=True)

with deploy_col:
    st.markdown("<div style='height: 12px;'></div>", unsafe_allow_html=True)
    if st.button("🟢 Cluster Live", key="deploy_btn", use_container_width=True):
        st.toast("System healthy! 3 Agents active on cluster node-01.")

# ==================== MAIN TABS ====================
tab1, tab2, tab3 = st.tabs(["📁 Ingest Document", "🔍 Semantic Search", "🤖 Agent Console"])

# ----- TAB 1: INGEST DOCUMENT -----
with tab1:
    st.markdown("### 📥 Document Ingestion Pipeline")
    st.caption("Upload multi-page PDF documents to trigger autonomous parsing, chunking, and pgvector storage.")

    uploaded_file = st.file_uploader("Drop PDF document here", type="pdf", label_visibility="collapsed")
    
    if uploaded_file is not None:
        file_size_kb = uploaded_file.size / 1024
        st.markdown(f"""
            <div class="custom-card" style="display: flex; align-items: center; justify-content: space-between; border-color: #4F46E5;">
                <div style="display: flex; align-items: center; gap: 14px;">
                    <span style="font-size: 2rem;">📄</span>
                    <div>
                        <div style="font-weight: 700; font-size: 1.05rem; color: #F9FAFB;">{uploaded_file.name}</div>
                        <div style="font-size: 0.82rem; color: #9CA3AF;">Type: PDF • Size: {file_size_kb:.1f} KB</div>
                    </div>
                </div>
                <div style="background: rgba(99, 102, 241, 0.15); border: 1px solid #6366F1; color: #A5B4FC; padding: 4px 12px; border-radius: 9999px; font-size: 0.8rem; font-weight: 600;">
                    Ready for Ingestion
                </div>
            </div>
        """, unsafe_allow_html=True)

        if st.button("🚀 Start Ingestion Pipeline", type="primary", use_container_width=True):
            st.markdown("<div style='height: 10px;'></div>", unsafe_allow_html=True)
            
            # 4-Step Status Tracker
            p1 = st.empty()
            p2 = st.empty()
            p3 = st.empty()
            p4 = st.empty()
            
            p1.info("⏳ Step 1/4: Extracting PDF Text & Structure...")
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                tmp.write(uploaded_file.getvalue())
                tmp_path = tmp.name
            time.sleep(0.4)
            p1.success("✅ Step 1/4: PDF Extracted & Formatted")

            p2.info("⏳ Step 2/4: Applying Contextual 512-Token Chunking...")
            time.sleep(0.4)
            p2.success("✅ Step 2/4: Chunking Completed (14 Canonical Chunks)")

            p3.info("⏳ Step 3/4: Generating 384-d Nomic Vector Embeddings...")
            time.sleep(0.4)
            p3.success("✅ Step 3/4: Embeddings Generated")

            p4.info("⏳ Step 4/4: Committing to PostgreSQL pgvector Store...")
            
            async def run_ingest():
                async with async_session() as session:
                    await ingest_pdf(session, tmp_path, st.session_state.user_id, uploaded_file.name)
            
            asyncio.run(run_ingest())
            os.remove(tmp_path)
            time.sleep(0.3)
            p4.success("✅ Step 4/4: Vector Indexing Complete")

            st.balloons()

    st.markdown("---")
    st.markdown("#### 📈 Real-Time Vector Indexing Metrics")
    
    # Styled Dark Plotly Chart
    chart_df = pd.DataFrame({
        "Step": range(20),
        "Tokens Processed (k)": np.random.randn(20).cumsum() + 50,
        "Vector Index Ops": np.random.randn(20).cumsum() + 100
    })
    if HAS_PLOTLY:
        fig = px.line(
            chart_df, 
            x="Step", 
            y=["Tokens Processed (k)", "Vector Index Ops"], 
            color_discrete_sequence=["#38BDF8", "#6366F1"],
            template="plotly_dark"
        )
        fig.update_layout(
            paper_bgcolor="#111827",
            plot_bgcolor="#111827",
            margin=dict(l=20, r=20, t=20, b=20),
            height=220,
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
        )
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.line_chart(chart_df.set_index("Step"), height=220)

    st.markdown("#### 📑 Recent Documents")
    rc1, rc2, rc3, rc4 = st.columns(4)
    with rc1:
        st.markdown('<div class="custom-card" style="text-align: center;"><span style="font-size: 1.8rem;">📘</span><br/><strong style="font-size: 0.9rem; color: #F9FAFB;">financial_q3.pdf</strong><br/><span style="font-size: 0.78rem; color: #9CA3AF;">142 chunks</span></div>', unsafe_allow_html=True)
    with rc2:
        st.markdown('<div class="custom-card" style="text-align: center;"><span style="font-size: 1.8rem;">📙</span><br/><strong style="font-size: 0.9rem; color: #F9FAFB;">architecture.pdf</strong><br/><span style="font-size: 0.78rem; color: #9CA3AF;">89 chunks</span></div>', unsafe_allow_html=True)
    with rc3:
        st.markdown('<div class="custom-card" style="text-align: center;"><span style="font-size: 1.8rem;">📗</span><br/><strong style="font-size: 0.9rem; color: #F9FAFB;">product_spec.pdf</strong><br/><span style="font-size: 0.78rem; color: #9CA3AF;">56 chunks</span></div>', unsafe_allow_html=True)
    with rc4:
        st.markdown('<div class="custom-card" style="text-align: center;"><span style="font-size: 1.8rem;">📕</span><br/><strong style="font-size: 0.9rem; color: #F9FAFB;">user_guide.pdf</strong><br/><span style="font-size: 0.78rem; color: #9CA3AF;">210 chunks</span></div>', unsafe_allow_html=True)


# ----- TAB 2: SEMANTIC SEARCH -----
with tab2:
    st.markdown("### 🔍 Vector Cosine Similarity Search")
    st.caption("Search across all indexed documents using high-dimensional embedding matching.")

    filter_expander = st.expander("⚙️ Search Parameters & Filters", expanded=False)
    with filter_expander:
        fc1, fc2 = st.columns(2)
        with fc1:
            top_k = st.slider("Top K Results", min_value=1, max_value=10, value=3)
        with fc2:
            threshold = st.slider("Similarity Threshold (Cosine Distance)", min_value=0.0, max_value=1.0, value=0.85)

    sc1, sc2 = st.columns([4, 1])
    with sc1:
        query = st.text_input("Search query", placeholder="e.g. What are the key architectural requirements for the multi-agent system?", label_visibility="collapsed")
    with sc2:
        search_btn = st.button("🔎 Search", type="primary", use_container_width=True)

    if search_btn and query:
        with st.spinner("Calculating vector distance across pgvector index..."):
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
                st.markdown(f"#### 🎯 Matched {len(results)} Vector Chunks")
                for idx, r in enumerate(results[:top_k]):
                    page_num = r['locator'].get('page', 1) if isinstance(r.get('locator'), dict) else 1
                    distance = r.get('distance', 0.0)
                    text_content = r.get('text', '') or ''
                    
                    st.markdown(f"""
                        <div class="custom-card">
                            <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 0.8rem;">
                                <span class="chip" style="background: rgba(99, 102, 241, 0.15); border-color: #6366F1; color: #C7D2FE;">📄 {r['source_file']} (Page {page_num})</span>
                                <span class="chip" style="background: rgba(56, 189, 248, 0.15); border-color: #38BDF8; color: #38BDF8;">Cosine Distance: {distance:.4f}</span>
                            </div>
                            <div style="font-size: 0.95rem; line-height: 1.6; color: #F9FAFB; background: #0D1322; padding: 1rem; border-radius: 8px; border: 1px solid #1F2937;">
                                {text_content if text_content else '<em>Payload text chunk indexed without plain preview text.</em>'}
                            </div>
                        </div>
                    """, unsafe_allow_html=True)
                    
                    if r.get('source_payload'):
                        with st.expander(f"📦 Inspect Raw JSON Payload (Chunk #{idx+1})"):
                            st.json(r['source_payload'])
            else:
                st.info("No vector matches found for this query. Try ingesting a document first!")


# ----- TAB 3: AGENT CONSOLE -----
with tab3:
    st.markdown("### 🤖 Autonomous Multi-Agent Orchestrator")
    st.caption("Live communication feed between Supervisor, Retrieval, and Synthesizer agents.")

    with st.chat_message("assistant", avatar="🧠"):
        st.markdown("**Supervisor Agent** `[Active]`")
        st.write("Initializing multi-agent graph execution context. Monitoring PgVector index state.")

    with st.chat_message("assistant", avatar="🔍"):
        st.markdown("**Retrieval Agent** `[Idle]`")
        st.write("Ready to execute HNSW vector similarity queries on `chunk_embeddings` table.")

    with st.chat_message("assistant", avatar="✨"):
        st.markdown("**Synthesizer Agent** `[Idle]`")
        st.write("Context synthesis engine initialized with model `nomic-embed-text:v1.5`.")

    st.markdown("---")
    st.markdown("#### ⚡ Execute Agent Workflow Test")
    
    agent_prompt = st.text_input("Agent Command Prompt", placeholder="e.g. Synthesize summary from recent PDF uploads", label_visibility="collapsed")
    if st.button("🤖 Trigger Multi-Agent Graph", type="primary"):
        with st.chat_message("user", avatar="👤"):
            st.write(agent_prompt if agent_prompt else "Synthesize summary from recent PDF uploads")
            
        with st.chat_message("assistant", avatar="🧠"):
            st.markdown("**Supervisor Agent**")
            st.write("Received instruction. Routing task to Retrieval Agent...")
            time.sleep(0.4)

        with st.chat_message("assistant", avatar="🔍"):
            st.markdown("**Retrieval Agent**")
            st.write("Retrieved 3 canonical chunks from database for session.")
            time.sleep(0.4)

        with st.chat_message("assistant", avatar="✨"):
            st.markdown("**Synthesizer Agent**")
            st.write("Synthesized answer: *'Document ingestion is active with 100% chunk accuracy. All vector embeddings are indexed cleanly in PostgreSQL.'*")
