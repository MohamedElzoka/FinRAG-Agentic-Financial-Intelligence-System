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
* 236,050 characters of plain text, ingested by the project's own chunker and embeddings into 691 chunks, 107 of them statement tables

Inference ran against a hosted model instead of local LLaMA 3 weights, because the machine that ran this has no GPU:

```bash
export LLM_BACKEND=hosted
export LLM_BASE_URL=https://api.groq.com/openai/v1
export HOSTED_MODEL=openai/gpt-oss-120b
export GROQ_API_KEY=...
export EMBEDDING_DEVICE=cpu
```

Groq no longer serves the Llama 3 models this project was written for: `llama-3.3-70b-versatile`, `llama-3.1-8b-instant` and the other Llama ids are decommissioned or not enabled on the account. The hosted backend therefore runs Groq's `openai/gpt-oss-120b`. The fine-tuning path, the QLoRA notebook and the LLaMA 3 design are unchanged; only the inference backend differs.

### Chunking: statement tables

The first run of this measurement chunked the whole document with one 512-character recursive splitter, and six of the twenty answers failed. All six were figures that live in a statement table, and in every case the row carrying the figure was cut away from its label: "Total assets $ 404,548 $ 359,241" arrived as two half rows in different chunks, so a question about total assets never matched it.

`rag/chunker.py` is the fix. It walks the text and groups consecutive rows of figures into table blocks, then chunks a block by rows instead of by characters. A row is never split, and every chunk repeats the table's caption and column header, so a chunk carries "CONSOLIDATED BALANCE SHEETS ... September 26, 2026 September 27, 2025" above its rows. Prose keeps the same recursive splitter as before.

Nothing else changed: the same twenty questions, the same embeddings, the same `top_k`, the same reranker, the same model. The chunker was written before the re-run and was not adjusted afterwards to chase individual questions.

### Result

14 of 19 answers were fully supported by the chunks that answer retrieved, 2 were partly supported and 3 were not. Each answer was read against the chunks it retrieved, question by question.

One question, f19 (total cost of sales), has no verdict: Groq's free tier allows 100 requests a day and the run hit that cap before f19's turn came round again, so it was never answered by the pipeline. It is not counted either way.

| Question | What happened |
| --- | --- |
| f15 total assets | The figure is right but it was not retrieved: no chunk carries the Total assets line. The answer reached 404,548 by adding total liabilities (292,455) and total equity (112,093) from two different chunks, then said the filing has no separate Total assets line, which is false. |
| f20 reportable segments | The five geographic segments are right, but the answer adds Corporate as a sixth reportable segment. The retrieved segment table shows Corporate only as a reconciling column. |
| f16 cash and cash equivalents | The balance-sheet line (36,305) was not retrieved. The answer says the figure is not in the excerpt, which is honest, but the question goes unanswered. |
| f17 non-current term debt | The balance-sheet line (68,208) was not retrieved. The answer subtracts a rounded $10.0B current portion from a rounded $78.7B principal and reports about $68.7B, which is not the filing's figure. |
| f18 purchases of property, plant and equipment | The investing-activity line (9,041) was not retrieved. The answer says it cannot be determined, which is honest, but the question goes unanswered. |

The remaining failures are the same kind of failure as before, one level down. The balance sheet and the cash-flow statement are wide tables that still split across two or three chunks, and the half that carries the line being asked about can lose the ranking to prose about the same subject. The obvious next lever is to keep a whole statement table in one chunk when it fits, since a balance sheet is only about 2,000 characters. That is a change to the table size budget rather than to the retrieval logic, and it has not been measured yet.

Per-question verdicts and the chunks behind them are in `data/eval/finrag_results_judged.json`; the raw run, including every chunk each answer retrieved, is in `data/eval/finrag_results.json`. The answers are stored as the current synthesizer returns them, without the repeated reasoning rounds the earlier build printed.

## License

MIT
