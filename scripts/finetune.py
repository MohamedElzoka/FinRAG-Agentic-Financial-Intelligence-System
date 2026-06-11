import os
import json
import logging
import yaml
from dataclasses import dataclass, field
from typing import Optional

import torch
from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TrainingArguments,
    BitsAndBytesConfig,
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from trl import SFTTrainer

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

ALPACA_PROMPT = """Below is a financial analysis instruction. Write a professional response.

### Instruction:
{instruction}

### Input:
{input}

### Response:
{output}"""


def load_config(path: str = "configs/finetune_config.yaml") -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def load_dataset(path: str, train_split: float = 0.9):
    with open(path, "r") as f:
        records = json.load(f)

    split_idx = int(len(records) * train_split)
    train_records = records[:split_idx]
    val_records = records[split_idx:]

    def format_record(record):
        return {
            "text": ALPACA_PROMPT.format(
                instruction=record.get("instruction", ""),
                input=record.get("input", ""),
                output=record.get("output", ""),
            )
        }

    train_data = Dataset.from_list([format_record(r) for r in train_records])
    val_data = Dataset.from_list([format_record(r) for r in val_records])
    logger.info(f"Train: {len(train_data)} | Val: {len(val_data)}")
    return train_data, val_data


def build_model_and_tokenizer(config: dict):
    model_id = config["model"]["base_model"]

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=config["model"]["load_in_4bit"],
        bnb_4bit_quant_type=config["model"]["bnb_4bit_quant_type"],
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=config["model"]["use_nested_quant"],
    )

    logger.info(f"Loading base model: {model_id}")
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True,
    )
    model = prepare_model_for_kbit_training(model)

    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    lora_cfg = config["lora"]
    peft_config = LoraConfig(
        r=lora_cfg["r"],
        lora_alpha=lora_cfg["lora_alpha"],
        target_modules=lora_cfg["target_modules"],
        lora_dropout=lora_cfg["lora_dropout"],
        bias=lora_cfg["bias"],
        task_type=lora_cfg["task_type"],
    )

    model = get_peft_model(model, peft_config)
    model.print_trainable_parameters()

    return model, tokenizer, peft_config


def train(config_path: str = "configs/finetune_config.yaml"):
    config = load_config(config_path)
    train_data, val_data = load_dataset(
        config["dataset"]["path"],
        config["dataset"]["train_split"],
    )
    model, tokenizer, peft_config = build_model_and_tokenizer(config)

    tcfg = config["training"]
    training_args = TrainingArguments(
        output_dir=tcfg["output_dir"],
        num_train_epochs=tcfg["num_train_epochs"],
        per_device_train_batch_size=tcfg["per_device_train_batch_size"],
        gradient_accumulation_steps=tcfg["gradient_accumulation_steps"],
        learning_rate=tcfg["learning_rate"],
        weight_decay=tcfg["weight_decay"],
        warmup_ratio=tcfg["warmup_ratio"],
        lr_scheduler_type=tcfg["lr_scheduler_type"],
        fp16=tcfg["fp16"],
        logging_steps=tcfg["logging_steps"],
        save_steps=tcfg["save_steps"],
        evaluation_strategy=tcfg["evaluation_strategy"],
        eval_steps=tcfg["eval_steps"],
        load_best_model_at_end=True,
        report_to="none",
    )

    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=train_data,
        eval_dataset=val_data,
        peft_config=peft_config,
        dataset_text_field="text",
        max_seq_length=tcfg["max_seq_length"],
        args=training_args,
    )

    logger.info("Starting fine-tuning...")
    trainer.train()

    output_dir = tcfg["output_dir"]
    trainer.model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    logger.info(f"Model saved to {output_dir}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Fine-tune LLaMA 3 on financial data")
    parser.add_argument("--config", type=str, default="configs/finetune_config.yaml")
    args = parser.parse_args()
    train(args.config)
