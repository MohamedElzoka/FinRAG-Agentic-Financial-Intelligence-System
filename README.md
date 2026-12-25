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
* 236,050 characters of plain text, ingested by the project's own chunker and embeddings into 658 chunks, 74 of them statement tables

Inference ran against a hosted model instead of local LLaMA 3 weights, because the machine that ran this has no GPU:

```bash
export LLM_BACKEND=hosted
export LLM_BASE_URL=https://api.groq.com/openai/v1
export HOSTED_MODEL=qwen/qwen3.8-27b
export GROQ_API_KEY=...
export EMBEDDING_DEVICE=cpu
```

The number below was measured on **qwen/qwen3.8-27b** on Groq's free tier. It is not the model the earlier run used: that run ran `openai/gpt-oss-120b`, and this account's 100-requests-a-day allowance for gpt-oss-120b was already spent, so the whole-table build was measured on a model that still had quota. Groq no longer serves the Llama 3 models this project was written for, and the fine-tuning path, the QLoRA notebook and the LLaMA 3 design are unchanged; only the inference backend differs.

### Chunking: statement tables

The first run of this measurement chunked the whole document with one 512-character recursive splitter, and six of the twenty answers failed. All six were figures that live in a statement table, and in every case the row carrying the figure was cut away from its label: "Total assets $ 404,548 $ 359,241" arrived as two half rows in different chunks, so a question about total assets never matched it.

`rag/chunker.py` fixes that in two steps. It walks the text and groups consecutive rows of figures into table blocks, so no row is ever split and every chunk repeats the table's caption and column header. Then, if the whole table fits inside `chunking.table_max_chars` (2600), the table stays in one chunk, because a balance sheet is one statement and splitting it in half is what separates a total from the line it totals. Only longer tables are grouped by row. Prose keeps the same recursive splitter as before.

On this corpus that gives 658 chunks against 691, and the statement tables now arrive whole: the balance sheet is a single 1,181-character chunk carrying Total assets 404,548, Cash and cash equivalents 36,305 and Term debt 68,208 together, and the cash-flow statement is a single 2,182-character chunk carrying the 9,041 property-and-equipment line.

### Orchestration: one retry, and it has to be different

The validator sends a question back to the reasoner when the answer does not look grounded, and the orchestrator used to loop retriever -> reasoner -> validator until the graph hit its recursion limit. Each round re-ran retrieval with the same sub-queries, so it got the same chunks back and could not change the answer, while it spent another model call per round and repeated the reasoning text in the output. It now retries once, and the retry widens the retrieval (`top_k + 5`) so the second pass actually brings back something new. The validator itself is unchanged.

### Result

All 20 questions were answered and judged. 14 answers were fully supported by the chunks that answer retrieved, 1 was partly supported and 5 were not. Each answer was read against the chunks it retrieved, question by question.

| Question | What happened |
| --- | --- |
| f04 total gross margin | both percentages are right, but the answer credits the improvement to a different mix of services, which the retrieved text says about the Services margin, not the total |
| f07 operating income | the 158,063 line was retrieved but sits in the third chunk, and the reasoner's 3000-character context window only fits the first two, so the answer says operating income is not stated |
| f16 cash and cash equivalents | the 36,305 line was retrieved but sits in the third chunk, behind the same 3000-character window, so the answer says the line is not in the excerpt |
| f17 non-current term debt | the 68,208 line was never retrieved; the answer derives about $68.7 billion from rounded figures instead |
| f18 purchases of property and equipment | the 9,041 investing line was never retrieved; the answer says it cannot be determined |
| f19 total cost of sales | the statements-of-operations chunk carrying 245,232 was not retrieved; the answer says the figure is not available |

Two of the five failures are not retrieval failures at all: f07 and f16 had the right chunk in hand and the prompt dropped it, because `FinancialReasonerAgent.reason` truncates the retrieved chunks at 3,000 characters and the new table chunks are larger, so only two of the five retrieved chunks reach the model. That is the next thing to fix: raise the context budget so every retrieved chunk is in front of the model, then measure again. It has not been measured yet, and it is not counted above.

Per-question verdicts and the chunks behind them are in `data/eval/finrag_results_judged.json`; the raw run, including every chunk each answer retrieved, is in `data/eval/finrag_results.json`.

## License

MIT
