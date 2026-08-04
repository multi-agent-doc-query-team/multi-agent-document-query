import streamlit as st

def inject_futuristic_css():
    st.markdown("""
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500&display=swap');

        /* Color Palette & Tokens (Linear / Vercel Dark Style) */
        :root {
            --bg-main: #090D16;
            --bg-sidebar: #0D1322;
            --bg-card: #111827;
            --bg-card-hover: #1F2937;
            --border-subtle: #1F2937;
            --border-accent: #374151;
            --accent-indigo: #6366F1;
            --accent-cyan: #38BDF8;
            --accent-emerald: #10B981;
            --text-primary: #F9FAFB;
            --text-secondary: #9CA3AF;
            --text-muted: #6B7280;
        }

        /* Base Typography & Background */
        html, body, [class*="css"] {
            font-family: 'Plus Jakarta Sans', sans-serif !important;
            color: var(--text-primary);
        }

        .stApp {
            background-color: var(--bg-main) !important;
        }

        header[data-testid="stHeader"] {
            background: transparent !important;
        }

        .main .block-container {
            padding-top: 1.5rem !important;
            padding-bottom: 3rem !important;
            max-width: 1200px !important;
        }

        /* Sidebar Styling */
        section[data-testid="stSidebar"] {
            background-color: var(--bg-sidebar) !important;
            border-right: 1px solid var(--border-subtle) !important;
        }

        section[data-testid="stSidebar"] h1, 
        section[data-testid="stSidebar"] h2, 
        section[data-testid="stSidebar"] h3, 
        section[data-testid="stSidebar"] h4,
        section[data-testid="stSidebar"] label {
            color: var(--text-primary) !important;
            font-weight: 600 !important;
        }

        section[data-testid="stSidebar"] .stMarkdown p {
            color: var(--text-secondary) !important;
        }

        /* Hero Header Banner */
        .hero-banner {
            background: linear-gradient(135deg, #1E1B4B 0%, #312E81 50%, #4338CA 100%);
            border: 1px solid #4338CA;
            border-radius: 16px;
            padding: 2rem 2.2rem;
            margin-bottom: 2rem;
            box-shadow: 0 10px 30px -10px rgba(99, 102, 241, 0.3);
        }

        .hero-title {
            font-size: 2.1rem;
            font-weight: 800;
            color: #FFFFFF;
            letter-spacing: -0.02em;
            margin: 0;
        }

        .hero-subtitle {
            font-size: 1rem;
            color: #C7D2FE;
            margin-top: 0.4rem;
        }

        /* Custom Cards */
        .custom-card {
            background: var(--bg-card);
            border: 1px solid var(--border-subtle);
            border-radius: 12px;
            padding: 1.25rem 1.5rem;
            margin-bottom: 1rem;
            transition: all 0.2s ease-in-out;
        }

        .custom-card:hover {
            border-color: var(--border-accent);
            box-shadow: 0 4px 20px rgba(0, 0, 0, 0.4);
        }

        /* Restyle Streamlit Inputs & Text Labels */
        label, .stMarkdown, p, span {
            color: var(--text-primary) !important;
        }

        .stCaption, small {
            color: var(--text-secondary) !important;
        }

        .stTextInput input {
            background-color: #111827 !important;
            border: 1px solid var(--border-accent) !important;
            color: var(--text-primary) !important;
            border-radius: 8px !important;
            padding: 0.55rem 0.85rem !important;
        }

        .stTextInput input:focus {
            border-color: var(--accent-indigo) !important;
            box-shadow: 0 0 0 2px rgba(99, 102, 241, 0.25) !important;
        }

        /* Restyle Code Blocks & Monospace */
        .stCode, code, [data-testid="stCodeBlock"] {
            background-color: #1F2937 !important;
            color: var(--accent-cyan) !important;
            border: 1px solid var(--border-accent) !important;
            border-radius: 8px !important;
            font-family: 'JetBrains Mono', monospace !important;
        }

        /* Status Badges */
        .status-badge {
            display: inline-flex;
            align-items: center;
            gap: 6px;
            background: rgba(16, 185, 129, 0.12);
            border: 1px solid rgba(16, 185, 129, 0.3);
            color: #34D399;
            padding: 0.35rem 0.8rem;
            border-radius: 9999px;
            font-size: 0.82rem;
            font-weight: 600;
        }

        .dot-green {
            width: 8px;
            height: 8px;
            background-color: #10B981;
            border-radius: 50%;
            display: inline-block;
            box-shadow: 0 0 8px #10B981;
        }

        /* Spec Chips */
        .chip-container {
            display: flex;
            flex-wrap: wrap;
            gap: 6px;
            margin-top: 6px;
        }

        .chip {
            background: #1F2937;
            border: 1px solid #374151;
            color: #E5E7EB !important;
            padding: 4px 10px;
            border-radius: 6px;
            font-size: 0.78rem;
            font-weight: 500;
        }

        /* Tabs Restyling */
        .stTabs [data-baseweb="tab-list"] {
            gap: 1rem;
            border-bottom: 1px solid var(--border-subtle);
            padding-bottom: 0.25rem;
        }

        .stTabs [data-baseweb="tab"] {
            font-family: 'Plus Jakarta Sans', sans-serif !important;
            font-weight: 600 !important;
            font-size: 0.95rem !important;
            color: var(--text-secondary) !important;
            background: transparent !important;
            border: none !important;
            padding: 0.5rem 1rem !important;
            border-radius: 6px !important;
        }

        .stTabs [data-baseweb="tab"]:hover {
            color: var(--text-primary) !important;
            background: #111827 !important;
        }

        .stTabs [aria-selected="true"] {
            color: #FFFFFF !important;
            background: #1F2937 !important;
            border-bottom: 2px solid var(--accent-indigo) !important;
        }

        /* File Uploader Restyling */
        div[data-testid="stFileUploader"] {
            background: var(--bg-card) !important;
            border: 1px dashed var(--border-accent) !important;
            border-radius: 12px !important;
            padding: 1.25rem !important;
        }

        div[data-testid="stFileUploader"]:hover {
            border-color: var(--accent-indigo) !important;
        }

        /* Buttons Restyling */
        .stButton > button {
            background: var(--accent-indigo) !important;
            color: #FFFFFF !important;
            border: 1px solid #4F46E5 !important;
            border-radius: 8px !important;
            font-weight: 600 !important;
            font-size: 0.9rem !important;
            padding: 0.5rem 1.25rem !important;
            transition: all 0.2s ease !important;
            box-shadow: 0 2px 8px rgba(99, 102, 241, 0.3) !important;
        }

        .stButton > button:hover {
            background: #4F46E5 !important;
            border-color: #6366F1 !important;
            box-shadow: 0 4px 14px rgba(99, 102, 241, 0.5) !important;
            transform: translateY(-1px);
        }

        /* Success / Info Alerts Restyling */
        .stAlert {
            background-color: #111827 !important;
            border: 1px solid var(--border-subtle) !important;
            color: var(--text-primary) !important;
            border-radius: 10px !important;
        }

        /* Chart container dark mode fix */
        [data-testid="stVegaLiteChart"], [data-testid="stLineChart"] {
            background-color: var(--bg-card) !important;
            border: 1px solid var(--border-subtle) !important;
            border-radius: 12px !important;
            padding: 1rem !important;
        }
    </style>
    """, unsafe_allow_html=True)
