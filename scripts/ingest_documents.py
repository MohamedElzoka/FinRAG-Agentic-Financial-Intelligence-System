import argparse
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rag.ingestion import ingest_documents

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ingest financial documents into ChromaDB")
    parser.add_argument("--docs_dir", type=str, required=True, help="Directory with financial documents")
    parser.add_argument("--config", type=str, default="configs/rag_config.yaml")
    args = parser.parse_args()

    ingest_documents(args.docs_dir, args.config)
