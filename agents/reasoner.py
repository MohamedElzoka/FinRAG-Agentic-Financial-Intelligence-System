import os
import logging
from typing import List, Dict, Any, Optional

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
from peft import PeftModel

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
    ):
        self.model_path = model_path or os.getenv("MODEL_PATH", "./models/finetuned")
        self.base_model = base_model or os.getenv("BASE_MODEL", "meta-llama/Meta-Llama-3-8B-Instruct")
        self.device = device
        self.pipe = None
        self._load_model()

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
        max_context_chars: int = 3000,
    ) -> str:
        context_text = self._format_contexts(contexts, max_context_chars)
        prompt = REASONING_PROMPT.format(context=context_text, query=query)

        output = self.pipe(prompt)[0]["generated_text"]
        response = output[len(prompt):].strip()
        return response

    def _format_contexts(self, contexts: List[Dict], max_chars: int) -> str:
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
