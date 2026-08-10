import streamlit as st

def inject_futuristic_css():
    """
    Injects custom CSS to create a beautiful, modern, clean UI matching the 
    ShellSquare aesthetic. It uses the green primary color, white elevated cards, 
    soft drop shadows, and subtle micro-animations.
    """
    st.markdown("""
        <style>
            @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

            /* Global Font and Base Styles */
            html, body, [class*="css"] {
                font-family: 'Inter', sans-serif !important;
            }
            
            /* Sidebar Styling */
            [data-testid="stSidebar"] {
                background: linear-gradient(180deg, #FFFFFF 0%, #E8F5E9 100%) !important;
                border-right: 1px solid rgba(80, 184, 72, 0.2);
                box-shadow: 4px 0 15px rgba(0, 0, 0, 0.03);
            }
            [data-testid="stSidebarUserContent"] {
                background-color: transparent !important;
            }
            
            /* Main Content Background */
            [data-testid="stAppViewContainer"] {
                background: linear-gradient(135deg, #E8F5E9 0%, #F4FCF7 50%, #D1E7DD 100%) !important;
            }
            [data-testid="stMain"] {
                background-color: transparent !important;
            }
            
            /* Make header transparent so gradient shows through */
            [data-testid="stHeader"] {
                background-color: transparent !important;
            }
            
            /* Native Streamlit Bordered Cards */
            [data-testid="stBorderedContainer"] {
                background: rgba(255, 255, 255, 0.6) !important;
                backdrop-filter: blur(20px) !important;
                border: 1px solid rgba(80, 184, 72, 0.3) !important;
                box-shadow: 0 10px 40px rgba(80, 184, 72, 0.1) !important;
                border-radius: 16px !important;
                transition: all 0.3s ease;
                overflow: hidden;
            }
            [data-testid="stBorderedContainer"]:hover {
                box-shadow: 0 12px 45px rgba(80, 184, 72, 0.2) !important;
                transform: translateY(-3px);
                border-color: rgba(80, 184, 72, 0.6) !important;
            }

            /* Buttons - ShellSquare Green */
            .stButton > button {
                background: linear-gradient(135deg, #50B848 0%, #449E3D 100%);
                color: #ffffff;
                border: none;
                border-radius: 8px;
                padding: 0.5rem 1rem;
                font-weight: 600;
                transition: all 0.3s ease;
                box-shadow: 0 4px 6px rgba(80, 184, 72, 0.2);
            }
            .stButton > button:hover {
                transform: translateY(-2px);
                box-shadow: 0 6px 12px rgba(80, 184, 72, 0.3);
                color: #ffffff;
                border-color: transparent;
            }
            .stButton > button:active {
                transform: translateY(0);
                box-shadow: 0 2px 4px rgba(80, 184, 72, 0.2);
            }

            /* Chat Input Container */
            [data-testid="stChatInput"] {
                border-radius: 12px;
                border: 1px solid #E2E8F0 !important;
                box-shadow: 0 4px 15px rgba(0, 0, 0, 0.05);
                transition: all 0.3s ease;
            }
            [data-testid="stChatInput"]:focus-within {
                border-color: #50B848 !important;
                box-shadow: 0 4px 15px rgba(80, 184, 72, 0.15);
            }

            /* Chat Messages Styling */
            [data-testid="stChatMessage"] {
                padding: 1.2rem;
                border-radius: 12px;
                margin-bottom: 1rem;
                background: #FFFFFF;
                border: 1px solid #F1F5F9;
                box-shadow: 0 2px 10px rgba(0, 0, 0, 0.02);
            }
            
            /* User Chat Message */
            [data-testid="stChatMessage"][data-baseweb="card"]:nth-child(even) {
                background: #F8FAFC;
                border-left: 4px solid #50B848;
            }

            /* Cards and Expanders */
            [data-testid="stExpander"] {
                background: #FFFFFF;
                border-radius: 10px;
                border: 1px solid #E2E8F0;
                box-shadow: 0 2px 8px rgba(0, 0, 0, 0.02);
                transition: all 0.2s ease;
            }
            [data-testid="stExpander"]:hover {
                box-shadow: 0 4px 12px rgba(0, 0, 0, 0.05);
            }

            /* Headers and Text */
            h1 {
                background: linear-gradient(135deg, #1E293B 0%, #50B848 100%);
                -webkit-background-clip: text;
                -webkit-text-fill-color: transparent;
                font-weight: 800;
                letter-spacing: -0.03em;
            }
            h2, h3 {
                color: #1E293B;
                font-weight: 700;
                letter-spacing: -0.02em;
            }
            
            /* File Uploader styling */
            [data-testid="stFileUploadDropzone"] {
                border-radius: 12px;
                border: 2px dashed #CBD5E1;
                background-color: #F8FAFC;
                transition: all 0.3s ease;
            }
            [data-testid="stFileUploadDropzone"]:hover {
                border-color: #50B848;
                background-color: #F0FDF4;
            }

        </style>
    """, unsafe_allow_html=True)
