"""
QLoRA fine-tune with Unsloth (optional GPU dependencies — see requirements-train.txt).

Usage:
  pip install -r requirements-train.txt
  python training/finetune_unsloth.py --dataset data/legal_rag_sft.jsonl
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def to_alpaca_text(row: dict) -> str:
    inst = row.get("instruction", "")
    inp = row.get("input", "")
    out = row.get("output", "")
    if inp:
        return (
            f"### Instruction:\n{inst}\n\n### Input:\n{inp}\n\n"
            f"### Response:\n{out}"
        )
    return f"### Instruction:\n{inst}\n\n### Response:\n{out}"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset",
        type=str,
        default="data/legal_rag_sft.jsonl",
    )
    parser.add_argument(
        "--base-model",
        type=str,
        default="unsloth/Qwen2.5-7B-Instruct-bnb-4bit",
    )
    parser.add_argument("--max-steps", type=int, default=120)
    parser.add_argument("--output-dir", type=str, default="training/output/legal-lora")
    args = parser.parse_args()

    dataset_path = Path(args.dataset)
    if not dataset_path.is_file():
        raise FileNotFoundError(
            f"Missing {dataset_path}. Run: python training/prepare_dataset.py"
        )

    try:
        from datasets import Dataset
        from unsloth import FastLanguageModel
        from trl import SFTTrainer
        from transformers import TrainingArguments
    except ImportError as e:
        raise SystemExit(
            "Install training deps: pip install -r requirements-train.txt\n" + str(e)
        ) from e

    raw = load_jsonl(dataset_path)
    texts = [to_alpaca_text(r) for r in raw if "REPLACE_WITH_HUMAN" not in r.get("output", "")]
    if len(texts) < 10:
        raise SystemExit(
            f"Need at least 10 reviewed examples; got {len(texts)}. "
            "Edit data/legal_rag_sft.jsonl or use prepare_dataset.py --synthetic."
        )

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=args.base_model,
        max_seq_length=2048,
        load_in_4bit=True,
    )
    model = FastLanguageModel.get_peft_model(
        model,
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    )

    ds = Dataset.from_dict({"text": texts})

    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=ds,
        dataset_text_field="text",
        max_seq_length=2048,
        args=TrainingArguments(
            per_device_train_batch_size=2,
            gradient_accumulation_steps=4,
            max_steps=args.max_steps,
            learning_rate=2e-4,
            logging_steps=10,
            output_dir=args.output_dir,
            optim="adamw_8bit",
        ),
    )
    trainer.train()
    model.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    print(f"Saved LoRA adapter to {args.output_dir}")
    print("Next: see training/EXPORT_OLLAMA.md to load in Ollama and set LLM_PROVIDER=ollama.")


if __name__ == "__main__":
    main()