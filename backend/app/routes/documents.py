from fastapi import APIRouter, UploadFile, File, Form, HTTPException
from app.models import DocumentInfo, CollectionInfo, DeleteRequest
from app.services.document_processor import extract_text, chunk_text, ALL_EXTENSIONS
from app.services.vector_store import (
    add_chunks,
    delete_by_filename,
    list_documents,
    get_collection_count,
    list_collections,
    get_sample_text,
)
from app.logger import get_logger, log_event

logger = get_logger("routes.documents")

router = APIRouter(prefix="/documents", tags=["documents"])


@router.post("/upload", response_model=DocumentInfo)
async def upload_document(
    file: UploadFile = File(...),
    collection_name: str = Form(default="default"),
):
    filename = file.filename or "unknown"
    ext = "." + filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    if ext not in ALL_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{ext}'. Allowed: {sorted(ALL_EXTENSIONS)}",
        )

    contents = await file.read()
    if len(contents) > 50 * 1024 * 1024:
        raise HTTPException(status_code=400, detail="File too large (max 50 MB)")

    try:
        text = extract_text(contents, filename)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    if not text.strip():
        raise HTTPException(status_code=400, detail="No extractable text found in document")

    chunks, metadatas, ids = chunk_text(text, filename)

    # Detect whether OCR was actually used (all-image PDFs produce metadata with no
    # embedded text, so their chunks are shorter on average)
    strategy_used = metadatas[0].get("strategy", "unknown") if metadatas else "unknown"
    add_chunks(collection_name, chunks, metadatas, ids)

    log_event(logger, "document_uploaded",
              filename=filename,
              collection=collection_name,
              chunks=len(chunks),
              strategy=strategy_used)

    return DocumentInfo(
        id=ids[0],
        filename=filename,
        chunk_count=len(chunks),
        collection_name=collection_name,
        chunking_strategy=strategy_used,
    )


@router.post("/suggest-questions")
async def suggest_questions(body: dict):
    filename = body.get("filename")
    collection_name = body.get("collection_name", "default")
    if not filename:
        raise HTTPException(status_code=400, detail="filename is required")

    from app.services.llm import suggest_questions as _suggest
    sample = get_sample_text(collection_name, filename)
    if not sample:
        return {"questions": []}

    questions = _suggest(sample)
    return {"questions": questions}


@router.get("/collections", response_model=list[CollectionInfo])
async def get_collections():
    names = list_collections()
    result = []
    for name in names:
        docs = list_documents(name)
        result.append(CollectionInfo(name=name, document_count=get_collection_count(name), documents=docs))
    return result


@router.get("/{collection_name}", response_model=CollectionInfo)
async def get_collection(collection_name: str):
    docs = list_documents(collection_name)
    count = get_collection_count(collection_name)
    return CollectionInfo(name=collection_name, document_count=count, documents=docs)


@router.delete("/")
async def delete_document(body: DeleteRequest):
    if body.filename:
        delete_by_filename(body.collection_name, body.filename)
        return {"message": f"Deleted '{body.filename}' from '{body.collection_name}'"}
    raise HTTPException(status_code=400, detail="Provide a filename to delete")
