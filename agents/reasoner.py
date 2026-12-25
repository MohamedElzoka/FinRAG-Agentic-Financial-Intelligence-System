import os
import logging
from typing import List, Dict, Any, Optional

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
from peft import PeftModel

# Inference backends:
#   "local"  - the fine-tuned QLoRA adapter on top of the base LLaMA 3 weights,
#              as the project was built (needs a GPU and the weights).
#   "hosted" - any OpenAI-compatible chat endpoint, used to run the same agent
#              pipeline without local weights (set LLM_BACKEND=hosted).
DEFAULT_HOSTED_BASE_URL = "https://api.groq.com/openai/v1"
DEFAULT_HOSTED_MODEL = "openai/gpt-oss-120b"

logger = logging.getLogger(__name__)

REASONING_PROMPT = """You are a professional financial analyst with deep expertise in interpreting financial documents, earnings reports, and market data.

Using the provided context from financial documents, answer the question with precision and factual accuracy. Support your answer with specific figures, percentages, and data points from the context. If the context does not contain sufficient information, clearly state what is missing.

Context:
{context}

Question: {query}

Analysis:"""


class FinancialReasonerAgent:
    def __init__(
        self,
        model_path: Optional[str] = None,
        base_model: Optional[str] = None,
        device: str = "auto",
        backend: Optional[str] = None,
        hosted_model: Optional[str] = None,
    ):
        self.model_path = model_path or os.getenv("MODEL_PATH", "./models/finetuned")
        self.base_model = base_model or os.getenv("BASE_MODEL", "meta-llama/Meta-Llama-3-8B-Instruct")
        self.device = device
        self.backend = (backend or os.getenv("LLM_BACKEND", "local")).lower()
        self.hosted_model = hosted_model or os.getenv("HOSTED_MODEL", DEFAULT_HOSTED_MODEL)
        self.pipe = None
        self.client = None
        if self.backend == "hosted":
            self._load_hosted_client()
        else:
            self._load_model()

    def _load_hosted_client(self):
        """Point the reasoner at an OpenAI-compatible endpoint instead of local weights."""
        from openai import OpenAI

        base_url = os.getenv("LLM_BASE_URL", DEFAULT_HOSTED_BASE_URL)
        api_key = os.getenv("GROQ_API_KEY") or os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise RuntimeError(
                "LLM_BACKEND=hosted needs GROQ_API_KEY or OPENAI_API_KEY to be set."
            )
        self.client = OpenAI(api_key=api_key, base_url=base_url)
        logger.info(f"Reasoner using hosted model {self.hosted_model} at {base_url}")

    def _load_model(self):
        logger.info(f"Loading tokenizer from {self.base_model}")
        tokenizer = AutoTokenizer.from_pretrained(self.base_model)
        tokenizer.pad_token = tokenizer.eos_token

        logger.info("Loading base model with 4-bit quantization...")
        from transformers import BitsAndBytesConfig
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=False,
        )

        base_model = AutoModelForCausalLM.from_pretrained(
            self.base_model,
            quantization_config=bnb_config,
            device_map=self.device,
            trust_remote_code=True,
        )

        if os.path.exists(self.model_path):
            logger.info(f"Loading QLoRA adapter from {self.model_path}")
            model = PeftModel.from_pretrained(base_model, self.model_path)
        else:
            logger.warning("Fine-tuned adapter not found, using base model.")
            model = base_model

        self.pipe = pipeline(
            "text-generation",
            model=model,
            tokenizer=tokenizer,
            max_new_tokens=512,
            temperature=0.1,
            do_sample=True,
            repetition_penalty=1.1,
        )
        logger.info("Model loaded successfully.")

    def reason(
        self,
        query: str,
        contexts: List[Dict[str, Any]],
        max_context_chars: int = int(os.getenv("REASONER_MAX_CONTEXT_CHARS", "14000")),
    ) -> str:
        context_text = self._format_contexts(contexts, max_context_chars)
        prompt = REASONING_PROMPT.format(context=context_text, query=query)

        if self.backend == "hosted":
            return self._reason_hosted(prompt)

        output = self.pipe(prompt)[0]["generated_text"]
        response = output[len(prompt):].strip()
        return response

    def _reason_hosted(self, prompt: str, max_new_tokens: int = 1024) -> str:
        response = self.client.chat.completions.create(
            model=self.hosted_model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.1,
            max_tokens=max_new_tokens,
        )
        return (response.choices[0].message.content or "").strip()

    def _format_contexts(self, contexts: List[Dict], max_chars: int) -> str:
        """Put the retrieved chunks in front of the model.

        The retriever returns five chunks; a 3000-character budget fitted only
        the first two once table chunks grew, so an answer could say a figure
        was not stated while it sat in chunk three. The default now covers
        every retrieved chunk at its normal size.
        """
        parts = []
        total = 0
        for ctx in contexts:
            chunk = ctx["content"]
            source = ctx["metadata"].get("source", "Unknown")
            entry = f"[{source}]\n{chunk}"
            if total + len(entry) > max_chars:
                break
            parts.append(entry)
            total += len(entry)
        return "\n\n".join(parts)
