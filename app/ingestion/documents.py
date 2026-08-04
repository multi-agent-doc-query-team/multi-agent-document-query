import fitz  # PyMuPDF
import hashlib
import os
from typing import List, Dict, Any

def hash_file(file_path: str) -> str:
    """Calculate SHA-256 hash of a file."""
    sha256 = hashlib.sha256()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(4096), b""):
            sha256.update(chunk)
    return sha256.hexdigest()

def hash_content(content: str) -> str:
    """Calculate SHA-256 hash of a string."""
    return hashlib.sha256(content.encode('utf-8')).hexdigest()

def parse_pdf(file_path: str) -> Dict[str, Any]:
    """
    Parse a PDF file into a structured representation suitable for our schema.
    Returns a dictionary containing the file hash, metadata, and extracted source units (pages).
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"File not found: {file_path}")

    file_hash = hash_file(file_path)
    file_size = os.path.getsize(file_path)
    
    doc = fitz.open(file_path)
    
    source_units = []
    
    for page_num in range(len(doc)):
        page = doc.load_page(page_num)
        text = page.get_text()
        
        # In a more advanced implementation, we could also use pdfplumber here
        # for complex tables as a fallback.
        
        unit_payload = {
            "text": text,
            "page_number": page_num + 1
        }
        
        # Using a deterministic hash for the unit based on file and page to ensure uniqueness
        unit_hash_input = f"{file_hash}_page_{page_num+1}_{text}"
        unit_hash = hash_content(unit_hash_input)
        
        source_units.append({
            "ordinal": page_num,
            "unit_hash": unit_hash,
            "unit_kind": "pdf_page",
            "locator": {"page": page_num + 1},
            "normalized_payload": unit_payload,
            "display_label": f"Page {page_num + 1}"
        })
        
    return {
        "raw_file_hash": file_hash,
        "size_bytes": file_size,
        "media_type": "application/pdf",
        "source_units": source_units
    }
