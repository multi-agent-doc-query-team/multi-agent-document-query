import fitz  # PyMuPDF
import hashlib
import uuid
from typing import List, Dict, Any
from docx.table import Table

from app.contracts import ParsedDocument, SourceUnit

class PDFParser:
    """
    Parser for PDF files using PyMuPDF.
    Extracts text, preserves page order, and creates normalized SourceUnits.
    """
    
    def __init__(self):
        self.parser_version = "pymupdf-1.0"
        
    def _generate_deterministic_id(self, prefix: str, content: str) -> str:
        """Generates a stable ID based on content hash."""
        content_hash = hashlib.sha256(content.encode('utf-8')).hexdigest()
        return f"{prefix}_{content_hash[:16]}"
        
    def parse(self, file_bytes: bytes, filename: str) -> ParsedDocument:
        """
        Parses a PDF from raw bytes.
        """
        source_units: List[SourceUnit] = []
        warnings: List[str] = []
        full_text_blocks: List[str] = []
        table_metadata: Dict[str, Any] = {}
        
        try:
            # Open the PDF from memory
            doc = fitz.open(stream=file_bytes, filetype="pdf")
            
            for page_num in range(len(doc)):
                page = doc[page_num]
                
                # 1. Extract raw text
                page_text = page.get_text("text").strip()
                
                if not page_text:
                    warnings.append(f"Page {page_num + 1} appears to be empty or contains only images.")
                    page_text = "[EMPTY OR IMAGE-ONLY PAGE]"
                    
                # 2. Extract tables (basic extraction using PyMuPDF)
                tables_info = []
                try:
                    tabs = page.find_tables()
                    for idx, tab in enumerate(tabs):
                        df = tab.to_pandas()
                        if not df.empty:
                            csv_repr = df.to_csv(index=False)
                            tables_info.append(f"--- Table {idx+1} ---\n{csv_repr}")
                            
                            # Add to global table metadata
                            table_id = f"table_p{page_num+1}_{idx}"
                            table_metadata[table_id] = {
                                "page": page_num + 1,
                                "rows": len(df),
                                "columns": len(df.columns)
                            }
                except Exception as e:
                    warnings.append(f"Table extraction failed on page {page_num + 1}: {str(e)}")
                    
                # Combine text and table info for the page
                combined_content = page_text
                if tables_info:
                    combined_content += "\n\n" + "\n\n".join(tables_info)
                    
                full_text_blocks.append(combined_content)
                
                # 3. Create the normalized SourceUnit
                citation = f"Page {page_num + 1}"
                unit_id = self._generate_deterministic_id(
                    "unit_pdf",
                    f"page:{page_num + 1}\n{combined_content}",
                )
                
                unit = SourceUnit(
                    unit_id=unit_id,
                    unit_type="page",
                    content=combined_content,
                    metadata={"page_number": page_num + 1},
                    citation_locator=citation
                )
                source_units.append(unit)
                
            doc.close()
            
        except Exception as e:
            raise Exception(f"PyMuPDF failed to parse {filename}: {str(e)}") from e
            
        complete_content = "\n\n".join(full_text_blocks)
        doc_id = self._generate_deterministic_id("doc_pdf", complete_content)
        
        return ParsedDocument(
            document_id=doc_id,
            detected_type="application/pdf",
            parser_version=self.parser_version,
            complete_normalized_content=complete_content,
            source_units=source_units,
            table_metadata=table_metadata,
            warnings=warnings
        )



import io
from pptx import Presentation

class PPTXParser:
    """
    Parser for PPTX files using python-pptx.
    Extracts text from shapes (including tables), notes, and preserves slide order.
    """
    def __init__(self):
        self.parser_version = "python-pptx-1.0"
        
    def _generate_deterministic_id(self, prefix: str, content: str) -> str:
        content_hash = hashlib.sha256(content.encode('utf-8')).hexdigest()
        return f"{prefix}_{content_hash[:16]}"
        
    def parse(self, file_bytes: bytes, filename: str) -> ParsedDocument:
        if filename.lower().endswith('.ppt'):
            import os
            import subprocess
            import tempfile
            from app.config import settings
            
            temp_dir = settings.TEMP_DIR
            os.makedirs(temp_dir, exist_ok=True)
            
            temp_in_path = None
            temp_out_path = None
            try:
                with tempfile.NamedTemporaryFile(suffix=".ppt", dir=temp_dir, delete=False) as temp_in:
                    temp_in.write(file_bytes)
                    temp_in_path = temp_in.name
                
                # Run soffice conversion
                cmd = ["soffice", "--headless", "--convert-to", "pptx", temp_in_path, "--outdir", str(temp_dir)]
                subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
                
                # Output path generated by soffice
                temp_out_path = os.path.splitext(temp_in_path)[0] + ".pptx"
                
                with open(temp_out_path, "rb") as f:
                    file_bytes = f.read()
            except Exception as e:
                raise Exception(f"Failed to convert legacy .ppt to .pptx: {str(e)}") from e
            finally:
                if temp_in_path and os.path.exists(temp_in_path):
                    try:
                        os.remove(temp_in_path)
                    except Exception:
                        pass
                if temp_out_path and os.path.exists(temp_out_path):
                    try:
                        os.remove(temp_out_path)
                    except Exception:
                        pass
            
        source_units: List[SourceUnit] = []
        warnings: List[str] = []
        full_text_blocks: List[str] = []
        table_metadata: Dict[str, Any] = {}
        
        try:
            prs = Presentation(io.BytesIO(file_bytes))
            
            for slide_num, slide in enumerate(prs.slides):
                slide_content_parts = []
                
                # Extract text and tables from shapes
                for shape_idx, shape in enumerate(slide.shapes):
                    if hasattr(shape, "text") and shape.text:
                        slide_content_parts.append(shape.text.strip())
                    elif shape.has_table:
                        table_data = []
                        for row in shape.table.rows:
                            row_data = [cell.text_frame.text.replace("\n", " ").strip() for cell in row.cells]
                            table_data.append(",".join(row_data))
                        
                        csv_repr = "\n".join(table_data)
                        slide_content_parts.append(f"--- Table {shape_idx+1} ---\n{csv_repr}")
                        
                        table_id = f"table_s{slide_num+1}_{shape_idx}"
                        table_metadata[table_id] = {
                            "slide": slide_num + 1,
                            "rows": len(shape.table.rows),
                            "columns": len(shape.table.columns) if shape.table.columns else 0
                        }
                
                # Extract notes if available
                if slide.has_notes_slide and slide.notes_slide.notes_text_frame:
                    notes = slide.notes_slide.notes_text_frame.text.strip()
                    if notes:
                        slide_content_parts.append(f"--- Notes ---\n{notes}")
                
                combined_content = "\n\n".join([p for p in slide_content_parts if p])
                
                if not combined_content:
                    warnings.append(f"Slide {slide_num + 1} appears to be empty or contains only unsupported images.")
                    combined_content = "[EMPTY OR IMAGE-ONLY SLIDE]"
                    
                full_text_blocks.append(combined_content)
                
                # Create the normalized SourceUnit
                citation = f"Slide {slide_num + 1}"
                unit_id = self._generate_deterministic_id(
                    "unit_pptx",
                    f"slide:{slide_num + 1}\n{combined_content}",
                )
                
                unit = SourceUnit(
                    unit_id=unit_id,
                    unit_type="slide",
                    content=combined_content,
                    metadata={"slide_number": slide_num + 1},
                    citation_locator=citation
                )
                source_units.append(unit)
                
        except Exception as e:
            raise Exception(f"python-pptx failed to parse {filename}: {str(e)}") from e
            
        complete_content = "\n\n".join(full_text_blocks)
        doc_id = self._generate_deterministic_id("doc_pptx", complete_content)
        
        return ParsedDocument(
            document_id=doc_id,
            detected_type="application/vnd.openxmlformats-officedocument.presentationml.presentation",
            parser_version=self.parser_version,
            complete_normalized_content=complete_content,
            source_units=source_units,
            table_metadata=table_metadata,
            warnings=warnings
        )


from docx import Document
try:
    from docx.text.paragraph import Paragraph
except ImportError:
    Paragraph = None

class DOCXParser:
    """
    Parser for DOCX files using python-docx.
    Extracts paragraphs and tables in order, creating normalized SourceUnits split by headings.
    """
    def __init__(self):
        self.parser_version = "python-docx-2.0"
        
    def _generate_deterministic_id(self, prefix: str, content: str) -> str:
        content_hash = hashlib.sha256(content.encode('utf-8')).hexdigest()
        return f"{prefix}_{content_hash[:16]}"
        
    def parse(self, file_bytes: bytes, filename: str) -> ParsedDocument:
        source_units: List[SourceUnit] = []
        warnings: List[str] = []
        full_text_blocks: List[str] = []
        table_metadata: Dict[str, Any] = {}
        
        try:
            from docx.oxml.text.paragraph import CT_P
            from docx.oxml.table import CT_Tbl

            def iter_block_items(parent):
                parent_elm = parent.element.body
                for child in parent_elm.iterchildren():
                    if isinstance(child, CT_P):
                        yield Paragraph(child, parent)
                    elif isinstance(child, CT_Tbl):
                        yield Table(child, parent)

            doc = Document(io.BytesIO(file_bytes))
            
            current_section_title = "Document Start"
            current_section_content = []
            table_idx = 0
            
            def finalize_section():
                nonlocal current_section_content
                content_str = "\n".join([str(c) for c in current_section_content]).strip()
                if content_str:
                    unit_id = self._generate_deterministic_id("unit_docx_sec", f"{current_section_title}_{content_str}")
                    citation = f"Section - {current_section_title}"
                    unit = SourceUnit(
                        unit_id=unit_id,
                        unit_type="section",
                        content=content_str,
                        metadata={"heading": current_section_title},
                        citation_locator=citation
                    )
                    source_units.append(unit)
                    full_text_blocks.append(content_str)
                current_section_content = []

            for item in iter_block_items(doc):
                is_table = isinstance(item, Table) if isinstance(Table, type) else (item is Table.return_value)
                if not is_table:
                    style_name = item.style.name if item.style else ""
                    if style_name.startswith('Heading'):
                        # Finalize previous section
                        finalize_section()
                        current_section_title = item.text.strip() or "Untitled Heading"
                        current_section_content.append(current_section_title)
                    else:
                        para_txt = item.text
                        text = para_txt.strip() if isinstance(para_txt, str) else (para_txt.strip() if hasattr(para_txt, "strip") and isinstance(para_txt.strip(), str) else str(para_txt))
                        if text:
                            current_section_content.append(text)
                else:
                    # Finalize current paragraphs as a section before the table
                    finalize_section()
                    
                    # Extract table content
                    table_data = []
                    for row in item.rows:
                        row_data = [cell.text.replace("\n", " ").strip() for cell in row.cells]
                        table_data.append(",".join(row_data))
                    
                    csv_repr = "\n".join(table_data)
                    table_content = f"--- Table {table_idx+1} in Section - {current_section_title} ---\n{csv_repr}"
                    
                    # Create SourceUnit for Table
                    table_unit_id = self._generate_deterministic_id("unit_docx_tab", table_content)
                    table_citation = f"Table {table_idx+1} in Section - {current_section_title}"
                    
                    num_cols = len(item.rows[0].cells) if item.rows else 0
                    columns_def = [{"name": f"col_{c+1}", "data_type": "string"} for c in range(num_cols)]
                    rows_data = []
                    for row in item.rows:
                        row_cells = [cell.text.replace("\n", " ").strip() for cell in row.cells]
                        if len(row_cells) < num_cols:
                            row_cells.extend([""] * (num_cols - len(row_cells)))
                        elif len(row_cells) > num_cols:
                            row_cells = row_cells[:num_cols]
                        rows_data.append(row_cells)
                    
                    payload = {
                        "sheet_name": f"Table {table_idx+1}",
                        "columns": columns_def,
                        "rows": rows_data,
                        "formula_cells": [],
                        "formula_policy": {}
                    }
                    
                    unit = SourceUnit(
                        unit_id=table_unit_id,
                        unit_type="row_group",
                        content=table_content,
                        metadata={
                            "section": current_section_title,
                            "table_index": table_idx + 1,
                            "table_payload": payload
                        },
                        citation_locator=table_citation
                    )
                    source_units.append(unit)
                    full_text_blocks.append(table_content)
                    
                    # Save table metadata
                    table_id = f"table_d_{table_idx}"
                    table_metadata[table_id] = {
                        "section": current_section_title,
                        "rows": len(item.rows),
                        "columns": len(item.columns) if item.columns else 0
                    }
                    table_idx += 1
            
            # Finalize any remaining content
            finalize_section()
            
        except Exception as e:
            raise Exception(f"python-docx failed to parse {filename}: {str(e)}") from e
            
        complete_content = "\n\n".join(full_text_blocks)
        doc_id = self._generate_deterministic_id("doc_docx", complete_content)
        
        return ParsedDocument(
            document_id=doc_id,
            detected_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            parser_version=self.parser_version,
            complete_normalized_content=complete_content,
            source_units=source_units,
            table_metadata=table_metadata,
            warnings=warnings
        )


