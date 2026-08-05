import os

# Create tests/fixtures directory if it doesn't exist
os.makedirs('tests/fixtures', exist_ok=True)

# 1. Create dummy Excel file
try:
    import openpyxl
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Sheet1"
    ws.append(["Year", "Revenue", "Expenses"])
    ws.append([2021, 50000, 30000])
    ws.append([2022, 54000, 31000])
    ws.append([2023, 60000, 32000])
    wb.save('tests/fixtures/valid_spreadsheet.xlsx')
    print("Created valid_spreadsheet.xlsx")
except Exception as e:
    print(f"Failed to create Excel file: {e}")

# 2. Create dummy DOCX file
try:
    from docx import Document
    doc = Document()
    doc.add_heading('Sample Document', 0)
    doc.add_paragraph('This is a valid dummy DOCX file used for testing.')
    doc.save('tests/fixtures/valid_document.docx')
    print("Created valid_document.docx")
except Exception as e:
    print(f"Failed to create DOCX file: {e}")

# 3. Create dummy PPTX file
try:
    from pptx import Presentation
    prs = Presentation()
    slide_layout = prs.slide_layouts[0]
    slide = prs.slides.add_slide(slide_layout)
    title = slide.shapes.title
    subtitle = slide.placeholders[1]
    title.text = "Sample Presentation"
    subtitle.text = "This is a valid dummy PPTX file used for testing."
    prs.save('tests/fixtures/valid_presentation.pptx')
    print("Created valid_presentation.pptx")
except Exception as e:
    print(f"Failed to create PPTX file: {e}")

# 4. Create dummy PDF file
try:
    import fitz  # PyMuPDF
    doc = fitz.open()
    page = doc.new_page()
    p = fitz.Point(50, 72)
    page.insert_text(p, "This is a valid dummy PDF file used for testing.", fontsize=12)
    doc.save('tests/fixtures/valid_document.pdf')
    print("Created valid_document.pdf")
except Exception as e:
    print(f"Failed to create PDF file: {e}")
