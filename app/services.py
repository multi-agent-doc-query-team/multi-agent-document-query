import uuid
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select
from app.storage.models import RawFileObject, CanonicalDocument, SourceUnit, DocumentUnit, UserFile
from app.ingestion.documents import parse_pdf
import os
import shutil

async def ingest_pdf(session: AsyncSession, file_path: str, user_id: uuid.UUID, original_filename: str):
    """
    Ingest a PDF file into the database using the new schema.
    """
    # 1. Parse PDF to extract text and structure
    parsed_data = parse_pdf(file_path)
    file_hash = parsed_data["raw_file_hash"]
    
    # Check if raw_file_object exists
    stmt = select(RawFileObject).where(RawFileObject.raw_file_hash == file_hash)
    result = await session.execute(stmt)
    raw_file_obj = result.scalar_one_or_none()
    
    canonical_doc = None
    
    if not raw_file_obj:
        # Move file to permanent storage (mocked here, we just keep the path as object_key)
        # In a real scenario, this would go to S3 or a local hash-addressed storage
        storage_dir = "data/storage"
        os.makedirs(storage_dir, exist_ok=True)
        object_key = f"{storage_dir}/{file_hash}.pdf"
        shutil.copy2(file_path, object_key)
        
        # 2. Create CanonicalDocument
        canonical_doc = CanonicalDocument(
            normalized_document_hash=file_hash, # Using file hash for simplicity
            processing_profile_id="default_pdf_v1",
            document_type="pdf",
        )
        session.add(canonical_doc)
        await session.flush() # To get the canonical_document_id
        
        # 3. Create RawFileObject
        raw_file_obj = RawFileObject(
            raw_file_hash=file_hash,
            size_bytes=parsed_data["size_bytes"],
            object_key=object_key,
            media_type="application/pdf",
            processing_profile_id="default_pdf_v1",
            canonical_document_id=canonical_doc.canonical_document_id
        )
        session.add(raw_file_obj)
        
        # 4. Create SourceUnits and DocumentUnits
        for unit_data in parsed_data["source_units"]:
            # Check if source unit already exists (e.g. from a different document with identical page)
            stmt = select(SourceUnit).where(
                SourceUnit.unit_hash == unit_data["unit_hash"],
                SourceUnit.normalization_profile_id == "default_pdf_v1"
            )
            unit_result = await session.execute(stmt)
            source_unit = unit_result.scalar_one_or_none()
            
            if not source_unit:
                source_unit = SourceUnit(
                    unit_hash=unit_data["unit_hash"],
                    normalization_profile_id="default_pdf_v1",
                    unit_kind=unit_data["unit_kind"],
                    normalized_payload=unit_data["normalized_payload"]
                )
                session.add(source_unit)
                await session.flush()
                
            document_unit = DocumentUnit(
                canonical_document_id=canonical_doc.canonical_document_id,
                source_unit_id=source_unit.source_unit_id,
                ordinal=unit_data["ordinal"],
                locator=unit_data["locator"],
                display_label=unit_data["display_label"]
            )
            session.add(document_unit)
    else:
        # File already exists, fetch canonical doc
        stmt = select(CanonicalDocument).where(CanonicalDocument.canonical_document_id == raw_file_obj.canonical_document_id)
        result = await session.execute(stmt)
        canonical_doc = result.scalar_one()

    # 5. Create UserFile ownership link
    user_file = UserFile(
        user_id=user_id,
        canonical_document_id=canonical_doc.canonical_document_id,
        raw_file_hash=file_hash,
        original_filename=original_filename,
        detected_type="pdf",
        status="ready" # Skipping chunking/embedding states for simplicity in this MVP
    )
    session.add(user_file)
    
    await session.commit()
    
    return user_file
