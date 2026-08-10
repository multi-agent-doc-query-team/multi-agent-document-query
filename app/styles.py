import streamlit as st

def inject_futuristic_css():
    """
    Native Streamlit theme configuration handles Green & White styling 
    via .streamlit/config.toml to guarantee 0 layout or font collisions.
    """
    st.markdown(
        """
        <style>
        /* Import premium modern font */
        @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;800&display=swap');

        /* Override main block padding to let banner stretch */
        .block-container {
            padding-top: 1rem !important;
            padding-bottom: 2rem !important;
            max-width: 1200px !important;
        }

        /* Hero Banner Styling */
        .hero-container {
            background: linear-gradient(135deg, #10B981 0%, #059669 50%, #0f172a 100%);
            border-radius: 20px;
            padding: 3rem 2rem;
            text-align: center;
            color: white;
            box-shadow: 0 10px 30px rgba(16, 185, 129, 0.2);
            margin-bottom: 2rem;
            position: relative;
            overflow: hidden;
            font-family: 'Outfit', sans-serif;
        }
        
        .hero-container::before {
            content: '';
            position: absolute;
            top: -50%; left: -50%;
            width: 200%; height: 200%;
            background: radial-gradient(circle, rgba(255,255,255,0.1) 0%, rgba(255,255,255,0) 60%);
            animation: pulse 10s infinite linear;
        }

        @keyframes pulse {
            0% { transform: scale(1); opacity: 0.5; }
            50% { transform: scale(1.1); opacity: 0.8; }
            100% { transform: scale(1); opacity: 0.5; }
        }

        .hero-title {
            font-size: 3rem;
            font-weight: 800;
            margin-bottom: 1rem;
            letter-spacing: -0.02em;
            text-shadow: 0 2px 10px rgba(0,0,0,0.2);
            position: relative;
            z-index: 1;
        }

        .hero-subtitle {
            font-size: 1.2rem;
            font-weight: 300;
            opacity: 0.9;
            margin-bottom: 2rem;
            position: relative;
            z-index: 1;
        }

        /* Glassmorphism feature cards */
        .features-grid {
            display: flex;
            justify-content: center;
            gap: 1.5rem;
            position: relative;
            z-index: 1;
            flex-wrap: wrap;
        }

        .feature-card {
            background: rgba(255, 255, 255, 0.1);
            backdrop-filter: blur(10px);
            -webkit-backdrop-filter: blur(10px);
            border: 1px solid rgba(255, 255, 255, 0.2);
            border-radius: 12px;
            padding: 1rem 1.5rem;
            display: flex;
            align-items: center;
            gap: 0.75rem;
            transition: all 0.3s ease;
        }

        .feature-card:hover {
            transform: translateY(-5px);
            background: rgba(255, 255, 255, 0.15);
            box-shadow: 0 5px 15px rgba(0,0,0,0.1);
        }

        .feature-icon {
            font-size: 1.5rem;
        }
        
        .feature-text {
            font-size: 1rem;
            font-weight: 600;
        }
        
        /* Subtle tweak for uploader box */
        [data-testid="stFileUploadDropzone"] {
            border: 2px dashed #10B981 !important;
            background-color: rgba(16, 185, 129, 0.02);
            transition: all 0.3s ease;
        }
        [data-testid="stFileUploadDropzone"]:hover {
            background-color: rgba(16, 185, 129, 0.05);
        }
        </style>
        """,
        unsafe_allow_html=True
    )
