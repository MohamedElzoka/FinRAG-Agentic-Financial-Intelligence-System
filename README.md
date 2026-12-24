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

## Measured on a real filing

The repo ships no financial documents. `data/raw/` is empty and the sample questions in `data/eval/eval_set.json` refer to filings that are not in the repository, so the corpus for this measurement is a real public filing, downloaded with `scripts/fetch_corpus.py`:

* Apple Inc., Form 10-K for the fiscal year ended September 26, 2026, filed 2026-11-03, SEC EDGAR accession 0000320193-26-000026
* 237,875 characters of plain text, ingested by the project's own chunker and embeddings into 682 chunks

Inference ran against a hosted model instead of local LLaMA 3 weights, because the machine that ran this has no GPU:

```bash
export LLM_BACKEND=hosted
export LLM_BASE_URL=https://api.groq.com/openai/v1
export HOSTED_MODEL=openai/gpt-oss-120b
export GROQ_API_KEY=...
export EMBEDDING_DEVICE=cpu
```

Groq no longer serves the Llama 3 models this project was written for: `llama-3.3-70b-versatile`, `llama-3.1-8b-instant` and the other Llama ids are decommissioned or not enabled on the account. The hosted backend therefore runs Groq's `openai/gpt-oss-120b`. The fine-tuning path, the QLoRA notebook and the LLaMA 3 design are unchanged; only the inference backend differs.

The 20 questions in `data/eval/finrag_questions.json` are answerable from that filing. `scripts/eval_orchestrator.py` runs each one through the whole pipeline (planner, retriever, reasoner, validator, synthesizer) and records the answer and the chunks it retrieved. Each answer was then read against the chunks that answer retrieved, by hand, and marked supported or not.

Result: 14 of 20 answers were fully supported by the retrieved chunks. 6 were not.

| Question | What happened |
| --- | --- |
| f07 operating income | the operating income line was never retrieved, and the answer said so instead of answering |
| f12 cash from operations | only part of the reconciliation was retrieved; the answer built an estimate of about $140.3B against the filing's $145,097M |
| f15 total assets | the balance-sheet total was never retrieved, and the answer said so |
| f16 cash and cash equivalents | the line was never retrieved; the answer gave the combined cash and securities figure and said the separate line was missing |
| f17 non-current term debt | the answer stated $68,208M from a debt schedule that was not among its retrieved chunks |
| f18 purchases of property and equipment | the cash-flow line was never retrieved; the answer reported gross PP&E instead |

All six failures are retrieval failures on statement tables. The 512-character chunks split table rows away from their labels, so balance-sheet and cash-flow lines rarely come back. Generation stayed close to the retrieved text. Table-aware chunking is the obvious next fix, and this number would move with it.

Per-question verdicts and the chunks behind them are in `data/eval/finrag_results_judged.json`.

## License

MIT
