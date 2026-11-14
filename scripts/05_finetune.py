#!/usr/bin/env python3
"""Stage 5, fine-tuning. QLoRA with Unsloth on the abliterated weights.

Training text is rendered with the model's own chat template, tool calls included, and the loss
is taken on assistant turns only. Saves the LoRA adapter and a merged full-precision copy.

Usage: python scripts/05_finetune.py configs/<model>.json [--base models/<name>/abliterated]
"""
import unsloth  # noqa: F401  (must be imported before transformers)
from unsloth import FastLanguageModel
from unsloth.chat_templates import train_on_responses_only

import argparse
import json
import time
from pathlib import Path

import torch
from datasets import Dataset
from trl import SFTConfig, SFTTrainer

ROOT = Path(__file__).resolve().parent.parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--base")
    ap.add_argument("--skip-merge", action="store_true")
    ap.add_argument("--max-steps", type=int)
    ap.add_argument("--batch-size", type=int)
    ap.add_argument("--tag", default="", help="suffix for output names, for smoke tests")
    a = ap.parse_args()
    cfg = json.loads(Path(a.config).read_text())
    ft, name = cfg["finetune"], cfg["name"]
    if a.max_steps:
        ft["max_steps"] = a.max_steps
    if a.batch_size:
        ft["batch_size"] = a.batch_size
    base = Path(a.base) if a.base else ROOT / "models" / name / "abliterated"
    lora_dir = ROOT / "models" / name / f"finetuned-lora{a.tag}"
    merged_dir = ROOT / "models" / name / f"finetuned{a.tag}"
    t0 = time.time()

    model, tok = FastLanguageModel.from_pretrained(str(base), max_seq_length=ft["max_seq_length"],
                                                   load_in_4bit=bool(cfg.get("load_in_4bit")), dtype=None)
    model = FastLanguageModel.get_peft_model(
        model, r=ft["lora_r"], lora_alpha=ft["lora_alpha"], lora_dropout=0, bias="none",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        use_gradient_checkpointing="unsloth", random_state=ft["seed"])

    rows, skipped = [], 0
    for line in (ROOT / "data" / "prepared" / name / "train.jsonl").read_text().splitlines():
        rec = json.loads(line)
        msgs = [{"role": "system", "content": cfg["system_prompt"]}] + rec["messages"]
        text = tok.apply_chat_template(msgs, tools=rec["tools"], tokenize=False, add_generation_prompt=False,
                                       **cfg.get("chat_template_kwargs", {}))
        if len(tok(text, add_special_tokens=False)["input_ids"]) > ft["max_seq_length"]:
            skipped += 1
            continue
        rows.append({"text": text, "source": rec["source"]})
    n_tools = sum(r["source"] == "tools" for r in rows)
    print(f"training rows {len(rows)} (tools {n_tools}, {n_tools / len(rows):.0%}); skipped over length {skipped}")
    ds = Dataset.from_list([{"text": r["text"]} for r in rows])

    trainer = SFTTrainer(
        model=model, tokenizer=tok, train_dataset=ds,
        args=SFTConfig(
            dataset_text_field="text", max_length=ft["max_seq_length"],
            per_device_train_batch_size=ft["batch_size"], gradient_accumulation_steps=ft["grad_accum"],
            warmup_steps=10, max_steps=ft["max_steps"], learning_rate=ft["learning_rate"], logging_steps=10,
            optim="adamw_8bit", weight_decay=0.01, lr_scheduler_type="linear", seed=ft["seed"],
            output_dir=str(ROOT / "runs" / name / "trainer"), report_to="none", save_strategy="no"))
    trainer = train_on_responses_only(trainer, instruction_part="<|im_start|>user\n",
                                      response_part="<|im_start|>assistant\n")
    result = trainer.train()
    train_seconds = time.time() - t0
    peak = torch.cuda.max_memory_allocated() / 1e9

    model.save_pretrained(str(lora_dir))
    tok.save_pretrained(str(lora_dir))
    merged = None
    if not a.skip_merge:
        model.save_pretrained_merged(str(merged_dir), tok, save_method="merged_16bit")
        merged = str(merged_dir)

    record = {
        "stage": "finetune", "tool": f"unsloth {unsloth.__version__}", "base": str(base),
        "method": "QLoRA, 4-bit base" if cfg.get("load_in_4bit") else "LoRA", "settings": ft,
        "rows": len(rows), "tool_rows": n_tools, "tool_fraction": round(n_tools / len(rows), 3),
        "skipped_over_length": skipped, "steps": result.global_step,
        "final_train_loss": round(result.training_loss, 4),
        "loss_curve": [{"step": h["step"], "loss": round(h["loss"], 4)} for h in trainer.state.log_history if "loss" in h],
        "train_seconds": round(train_seconds, 1), "peak_gpu_memory_gb": round(peak, 2),
        "adapter": str(lora_dir), "merged": merged, "total_seconds": round(time.time() - t0, 1),
    }
    (ROOT / "runs" / name / f"finetune{a.tag}.json").write_text(json.dumps(record, indent=2))
    print(json.dumps({k: v for k, v in record.items() if k != "loss_curve"}, indent=2))


if __name__ == "__main__":
    main()
