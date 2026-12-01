import os
import sys
import psycopg
import urllib.request
from dotenv import load_dotenv

def check_postgres():
    """Check if PostgreSQL is running and accessible with the credentials."""
    print("Checking PostgreSQL database connection...")
    try:
        conn = psycopg.connect(
            dbname=os.getenv("POSTGRES_DB", "document_query"),
            user=os.getenv("POSTGRES_USER", "app_user"),
            password=os.getenv("POSTGRES_PASSWORD", "app_password"),
            host=os.getenv("POSTGRES_HOST", "localhost"),
            port=os.getenv("POSTGRES_PORT", "5499"),
            connect_timeout=3
        )
        conn.close()
        print("[OK] PostgreSQL connection successful.")
        return True
    except Exception as e:
        print(f"[FAIL] PostgreSQL connection failed: {e}")
        return False

def check_ollama():
    """Check if the Ollama service is reachable on the laptop."""
    base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    print(f"Checking Ollama service at {base_url}...")
    try:
        # Simple HTTP GET request to check if service is up
        req = urllib.request.Request(base_url)
        with urllib.request.urlopen(req, timeout=3) as response:
            if response.status == 200:
                print("[OK] Ollama service is reachable.")
                return True
    except Exception as e:
        print(f"[FAIL] Ollama service check failed: {e}")
        return False

def main():
    print("========================================")
    print("Intern 8: Docker Stack & Setup Validator")
    print("========================================")
    
    # Load .env file
    if os.path.exists(".env"):
        load_dotenv()
        print("Loaded .env file.")
    else:
        print("⚠️ No .env file found. Using defaults.")
        
    db_ok = check_postgres()
    ollama_ok = check_ollama()
    
    if db_ok and ollama_ok:
        print("\n[READY] Setup check passed. The laptop stack is ready for the demo.")
        sys.exit(0)
    else:
        print("\n[NOT READY] Setup check failed. Ensure Docker Compose and Ollama are running.")
        sys.exit(1)

if __name__ == "__main__":
    main()
