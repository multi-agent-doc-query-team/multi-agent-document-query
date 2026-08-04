import uuid
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, and_
from app.storage.models import ChunkEmbedding, CanonicalChunk, UnitChunk, SourceUnit, DocumentUnit, UserFile
from pgvector.sqlalchemy import Vector

async def search_similar_chunks(
    session: AsyncSession, 
    user_id: uuid.UUID,
    query_embedding: list[float], 
    limit: int = 5
):
    """
    Search for similar chunks in the database using pgvector,
    ensuring that the user has access to the underlying documents.
    """
    # In a fully fleshed out version, we'd join via session_manifest_entries
    # For this implementation, we join via user_files to ensure ownership.
    
    # 1. Base query for embeddings
    # Using L2 distance or cosine similarity depending on the operator
    # The Vector column type handles the conversion of the list.
    
    stmt = (
        select(
            CanonicalChunk,
            ChunkEmbedding.embedding.cosine_distance(query_embedding).label("distance"),
            SourceUnit.normalized_payload,
            DocumentUnit.locator,
            UserFile.original_filename
        )
        .join(ChunkEmbedding.canonical_chunk)
        .join(UnitChunk, CanonicalChunk.canonical_chunk_id == UnitChunk.canonical_chunk_id)
        .join(SourceUnit, UnitChunk.source_unit_id == SourceUnit.source_unit_id)
        .join(DocumentUnit, SourceUnit.source_unit_id == DocumentUnit.source_unit_id)
        .join(UserFile, DocumentUnit.canonical_document_id == UserFile.canonical_document_id)
        .where(
            and_(
                UserFile.user_id == user_id,
                ChunkEmbedding.status == 'ready'
            )
        )
        .order_by(ChunkEmbedding.embedding.cosine_distance(query_embedding))
        .limit(limit)
    )
    
    result = await session.execute(stmt)
    
    hits = []
    for chunk, distance, payload, locator, filename in result.all():
        hits.append({
            "chunk_id": str(chunk.canonical_chunk_id),
            "text": chunk.normalized_text,
            "table": chunk.table_payload,
            "distance": float(distance),
            "source_file": filename,
            "locator": locator,
            "source_payload": payload
        })
        
    return hits
