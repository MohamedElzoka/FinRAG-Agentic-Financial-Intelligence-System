# FinRAG — Agentic Financial Intelligence System

An end-to-end Agentic RAG system powered by a Fine-tuned LLaMA 3 model, designed to analyze financial documents, answer complex business queries, and generate actionable insights through a multi-agent orchestration pipeline.

## Problem Statement

Finance professionals and analysts spend hours manually reading earnings reports, SEC filings, financial statements, and market research documents to extract insights. FinRAG automates this by combining:

- **Fine-tuned LLaMA 3** trained on financial domain data for accurate financial reasoning
- **Agentic RAG** with specialized agents that plan, retrieve, reason, and synthesize answers
- **ChromaDB** for semantic document retrieval over large financial corpora

## Architecture

```
User Query
    |
    v
[Orchestrator Agent]
    |
    |---> [Query Planning Agent]     -- decomposes complex queries
    |---> [Retrieval Agent]          -- semantic search over ChromaDB
    |---> [Financial Reasoning Agent] -- fine-tuned LLaMA 3 inference
    |---> [Validation Agent]         -- fact-checks against source docs
    |---> [Response Synthesis Agent] -- final structured answer
    |
    v
Structured Financial Response + Source Citations
```

## Tech Stack

| Layer | Technology |
|-------|-----------|
| LLM | LLaMA 3 8B (fine-tuned with QLoRA) |
| Orchestration | LangGraph |
| RAG Framework | LangChain |
| Vector Store | ChromaDB |
| Embeddings | sentence-transformers/all-MiniLM-L6-v2 |
| Fine-tuning | Hugging Face PEFT + TRL (QLoRA) |
| API | FastAPI |
| Frontend | Streamlit |
| Data Processing | pandas, PyMuPDF, python-docx |

## Project Structure

```
finrag/
├── data/
│   ├── raw/                    # Raw financial documents (PDFs, 10-K, earnings)
│   ├── processed/              # Chunked and cleaned text
│   └── finetune/               # Fine-tuning dataset (instruction format)
├── models/
│   ├── base/                   # Base LLaMA 3 weights
│   └── finetuned/              # QLoRA adapter weights
├── agents/
│   ├── orchestrator.py         # LangGraph orchestrator
│   ├── planner.py              # Query decomposition agent
│   ├── retriever.py            # RAG retrieval agent
│   ├── reasoner.py             # Financial reasoning agent
│   ├── validator.py            # Fact validation agent
│   └── synthesizer.py         # Response synthesis agent
├── rag/
│   ├── ingestion.py            # Document ingestion pipeline
│   ├── chunker.py              # Semantic chunking
│   ├── embedder.py             # Embedding generation
│   └── retriever.py            # ChromaDB retrieval
├── api/
│   └── main.py                 # FastAPI endpoints
├── frontend/
│   └── app.py                  # Streamlit UI
├── scripts/
│   ├── ingest_documents.py     # Ingest financial docs into ChromaDB
│   └── evaluate.py             # RAG + model evaluation
├── configs/
│   ├── rag_config.yaml         # RAG pipeline configuration
│   └── finetune_config.yaml    # Fine-tuning hyperparameters
├── notebooks/
│   └── finetune_llama3.ipynb   # Fine-tuning walkthrough
├── requirements.txt
└── README.md
```

## Setup

```bash
git clone https://github.com/MohamedElzoka/finrag.git
cd finrag
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### Environment Variables

Create a `.env` file:

```env
HUGGINGFACE_TOKEN=your_hf_token
CHROMA_PERSIST_DIR=./chroma_db
MODEL_PATH=./models/finetuned
BASE_MODEL=meta-llama/Meta-Llama-3-8B-Instruct
```

### Ingest Documents

```bash
python scripts/ingest_documents.py --docs_dir ./data/raw
```

### Run the API

```bash
uvicorn api.main:app --reload --port 8000
```

### Run the UI

```bash
streamlit run frontend/app.py
```

## Fine-tuning

See `notebooks/finetune_llama3.ipynb` for the complete fine-tuning pipeline using QLoRA on financial instruction data.

## Evaluation

```bash
python scripts/evaluate.py --mode full
```

Evaluates retrieval (Recall@K, MRR) and generation (ROUGE, BERTScore, faithfulness).

## License

MIT
