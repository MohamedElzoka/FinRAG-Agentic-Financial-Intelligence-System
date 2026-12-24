import os
import uuid
import yaml
import logging
from pathlib import Path
from typing import List, Dict, Any

import fitz
import docx
import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer
from langchain_text_splitters import RecursiveCharacterTextSplitter
from tqdm import tqdm

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)


def load_config(config_path: str = "configs/rag_config.yaml") -> Dict:
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def extract_text_from_pdf(file_path: str) -> str:
    doc = fitz.open(file_path)
    return "\n".join(page.get_text() for page in doc)


def extract_text_from_docx(file_path: str) -> str:
    doc = docx.Document(file_path)
    return "\n".join(para.text for para in doc.paragraphs if para.text.strip())


def extract_text_from_txt(file_path: str) -> str:
    with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
        return f.read()


def load_document(file_path: str) -> str:
    ext = Path(file_path).suffix.lower()
    extractors = {
        ".pdf": extract_text_from_pdf,
        ".docx": extract_text_from_docx,
        ".txt": extract_text_from_txt,
    }
    if ext not in extractors:
        raise ValueError(f"Unsupported file format: {ext}")
    return extractors[ext](file_path)


def chunk_documents(text: str, config: Dict) -> List[str]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config["chunking"]["chunk_size"],
        chunk_overlap=config["chunking"]["chunk_overlap"],
        separators=config["chunking"]["separators"],
    )
    return splitter.split_text(text)


def build_metadata(file_path: str, chunk_index: int, total_chunks: int) -> Dict[str, Any]:
    path = Path(file_path)
    return {
        "source": path.name,
        "file_path": str(file_path),
        "chunk_index": chunk_index,
        "total_chunks": total_chunks,
        "file_type": path.suffix.lower().lstrip("."),
    }


def ingest_documents(docs_dir: str, config_path: str = "configs/rag_config.yaml") -> None:
    config = load_config(config_path)

    logger.info("Loading embedding model...")
    device = os.getenv("EMBEDDING_DEVICE", config["embeddings"].get("device", "cpu"))
    embedder = SentenceTransformer(
        config["embeddings"]["model_name"],
        device=device,
    )

    logger.info("Connecting to ChromaDB...")
    client = chromadb.PersistentClient(
        path=config["chroma"]["persist_directory"],
        settings=Settings(anonymized_telemetry=False),
    )
    collection = client.get_or_create_collection(
        name=config["chroma"]["collection_name"],
        metadata={"hnsw:space": "cosine"},
    )

    supported = set(config["ingestion"]["supported_formats"])
    files = [
        f for f in Path(docs_dir).rglob("*")
        if f.suffix.lower().lstrip(".") in supported
    ]

    if not files:
        logger.warning(f"No supported documents found in {docs_dir}")
        return

    logger.info(f"Found {len(files)} documents to ingest.")

    for file_path in tqdm(files, desc="Ingesting documents"):
        try:
            text = load_document(str(file_path))
            chunks = chunk_documents(text, config)

            if not chunks:
                logger.warning(f"No chunks extracted from {file_path.name}")
                continue

            embeddings = embedder.encode(
                chunks,
                batch_size=config["embeddings"]["batch_size"],
                show_progress_bar=False,
            ).tolist()

            ids = [str(uuid.uuid4()) for _ in chunks]
            metadatas = [
                build_metadata(str(file_path), i, len(chunks))
                for i in range(len(chunks))
            ]

            collection.add(
                ids=ids,
                documents=chunks,
                embeddings=embeddings,
                metadatas=metadatas,
            )
            logger.info(f"Ingested {len(chunks)} chunks from {file_path.name}")

        except Exception as e:
            logger.error(f"Failed to ingest {file_path.name}: {e}")

    logger.info(f"Ingestion complete. Total documents in collection: {collection.count()}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Ingest financial documents into ChromaDB")
    parser.add_argument("--docs_dir", type=str, required=True, help="Directory containing financial documents")
    parser.add_argument("--config", type=str, default="configs/rag_config.yaml")
    args = parser.parse_args()

    ingest_documents(args.docs_dir, args.config)
