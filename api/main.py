import logging
from contextlib import asynccontextmanager
from typing import List, Optional

from fastapi import FastAPI, HTTPException, UploadFile, File, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from agents.orchestrator import FinancialOrchestrator
from rag.ingestion import ingest_documents

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

orchestrator: Optional[FinancialOrchestrator] = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global orchestrator
    logger.info("Initializing FinancialOrchestrator...")
    orchestrator = FinancialOrchestrator()
    logger.info("System ready.")
    yield
    logger.info("Shutting down.")


app = FastAPI(
    title="FinRAG — Financial Intelligence API",
    description="Agentic RAG system powered by Fine-tuned LLaMA 3 for financial document analysis.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class QueryRequest(BaseModel):
    query: str
    top_k: Optional[int] = 5


class QueryResponse(BaseModel):
    answer: str
    sources: List[dict]
    sub_queries: List[str]


class HealthResponse(BaseModel):
    status: str
    version: str


@app.get("/health", response_model=HealthResponse)
def health_check():
    return {"status": "ok", "version": "1.0.0"}


@app.post("/query", response_model=QueryResponse)
def query(request: QueryRequest):
    if not orchestrator:
        raise HTTPException(status_code=503, detail="System not initialized.")
    if not request.query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty.")
    try:
        result = orchestrator.run(request.query)
        return QueryResponse(**result)
    except Exception as e:
        logger.error(f"Query failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/ingest")
async def ingest(
    background_tasks: BackgroundTasks,
    files: List[UploadFile] = File(...),
):
    import os, uuid, shutil

    tmp_dir = f"/tmp/finrag_upload_{uuid.uuid4().hex}"
    os.makedirs(tmp_dir, exist_ok=True)

    for upload in files:
        dest = os.path.join(tmp_dir, upload.filename)
        with open(dest, "wb") as f:
            shutil.copyfileobj(upload.file, f)

    background_tasks.add_task(ingest_documents, tmp_dir)
    return {"message": f"{len(files)} file(s) queued for ingestion.", "tmp_dir": tmp_dir}


@app.get("/stats")
def get_stats():
    if not orchestrator:
        raise HTTPException(status_code=503, detail="System not initialized.")
    stats = orchestrator.retriever.retriever.get_collection_stats()
    return stats
