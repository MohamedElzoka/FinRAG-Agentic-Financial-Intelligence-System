# FinRAG — Agentic Financial Intelligence System

An end-to-end Agentic RAG system powered by a Fine-tuned LLaMA 3 model, designed to analyze financial documents, answer complex business queries, and generate actionable insights through a multi-agent orchestration pipeline.

## Problem Statement

Finance professionals and analysts spend hours manually reading earnings reports, SEC filings, financial statements, and market research documents to extract insights. FinRAG automates this by combining:

* Fine-tuned LLaMA 3 trained on financial domain data for accurate financial reasoning
* Agentic RAG with specialized agents that plan, retrieve, reason, and synthesize answers
* ChromaDB for semantic document retrieval over large financial corpora

## Architecture

```text
User Query
    |
    v
[Orchestrator Agent]
    |
    |---> [Query Planning Agent]      -- decomposes complex queries
    |---> [Retrieval Agent]           -- semantic search over ChromaDB
    |---> [Financial Reasoning Agent] -- fine-tuned LLaMA 3 inference
    |---> [Validation Agent]          -- fact-checks against source docs
    |---> [Response Synthesis Agent]  -- final structured answer
    |
    v
Structured Financial Response + Source Citations
```

## Tech Stack

| Layer           | Technology                             |
| --------------- | -------------------------------------- |
| LLM             | LLaMA 3 8B (fine-tuned with QLoRA)     |
| Orchestration   | LangGraph                              |
| RAG Framework   | LangChain                              |
| Vector Store    | ChromaDB                               |
| Embeddings      | sentence-transformers/all-MiniLM-L6-v2 |
| Fine-tuning     | Hugging Face PEFT + TRL (QLoRA)        |
| API             | FastAPI                                |
| Frontend        | Streamlit                              |
| Data Processing | pandas, PyMuPDF, python-docx           |

## Project Structure

```text
finrag/
├── data/
│   ├── raw/
│   ├── processed/
│   └── finetune/
├── models/
│   ├── base/
│   └── finetuned/
├── agents/
│   ├── orchestrator.py
│   ├── planner.py
│   ├── retriever.py
│   ├── reasoner.py
│   ├── validator.py
│   └── synthesizer.py
├── rag/
│   ├── ingestion.py
│   ├── chunker.py
│   ├── embedder.py
│   └── retriever.py
├── api/
│   └── main.py
├── frontend/
│   └── app.py
├── scripts/
│   ├── ingest_documents.py
│   └── evaluate.py
├── configs/
│   ├── rag_config.yaml
│   └── finetune_config.yaml
├── notebooks/
│   └── finetune_llama3.ipynb
├── requirements.txt
└── README.md
```

## Setup

```bash
git clone https://github.com/MohamedElzoka/FinRAG-Agentic-Financial-Intelligence-System.git
cd FinRAG-Agentic-Financial-Intelligence-System

python -m venv venv

venv\Scripts\activate

pip install -r requirements.txt
```

## Environment Variables

Create a `.env` file:

```env
HUGGINGFACE_TOKEN=your_hf_token
CHROMA_PERSIST_DIR=./chroma_db
MODEL_PATH=./models/finetuned
BASE_MODEL=meta-llama/Meta-Llama-3-8B-Instruct
```

## Ingest Documents

```bash
python scripts/ingest_documents.py --docs_dir ./data/raw
```

## Run the API

```bash
uvicorn api.main:app --reload --port 8000
```

## Run the UI

```bash
streamlit run frontend/app.py
```

## Fine-Tuning

The project supports financial-domain fine-tuning using QLoRA, PEFT, and TRL on top of LLaMA 3 models.

Training assets are located inside:

```text
notebooks/finetune_llama3.ipynb
configs/finetune_config.yaml
```

## Evaluation

```bash
python scripts/evaluate.py --mode full
```

Evaluation metrics include:

* Recall@K
* MRR
* ROUGE
* BERTScore
* Faithfulness

## License

MIT
