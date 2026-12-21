#!/usr/bin/env python3
"""Stage 5, fine-tuning. QLoRA with Unsloth on the weights the gate cleared.

Training text is rendered with the model's own chat template, tool calls included, and the loss
is taken on assistant turns only. For a ChatML template the Unsloth helper masks the other turns.
For any other template the config names the turn markers in finetune.response_mask and
response_mask.py computes the labels. Saves the LoRA adapter and a merged full-precision copy. With
"merge_method": "stream" in the config the merged copy is written by merge_adapter.py one tensor at
a time, for models whose full weights exceed system memory.

Without --base the stage reads runs/<name>/gate.json and uses the weights named there
(finetune_base), and it stops when the gate has cleared none.

Usage: python scripts/05_finetune.py configs/<model>.json [--base models/<name>/<weights>]
"""
import unsloth  # noqa: F401  (must be imported before transformers)
from unsloth import FastLanguageModel
from unsloth.chat_templates import train_on_responses_only

import argparse
import json
import sys
import time
from pathlib import Path

import torch
from datasets import Dataset
from transformers import TrainerCallback
from trl import SFTConfig, SFTTrainer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import response_mask  # noqa: E402
from common import generation_prefix_problems, named_tool_messages, repo_path, with_generation_prefix  # noqa: E402


class Progress(TrainerCallback):
    """Write the step, the elapsed time and the loss so far to runs/<name>/finetune_progress.json, which
    the run dashboard reads while the stage runs."""

    def __init__(self, path, max_steps):
        self.path, self.max_steps, self.t0, self.curve = path, max_steps, time.time(), []
        self.write("loading", 0)

    def write(self, phase, step):
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"phase": phase, "step": step, "max_steps": self.max_steps,
                                   "train_seconds": round(time.time() - self.t0, 1) if phase != "loading" else 0,
                                   "time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "loss_curve": self.curve}))
        tmp.replace(self.path)

    def on_train_begin(self, args, state, control, **kwargs):
        self.t0 = time.time()
        self.write("training", 0)

    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs and "loss" in logs:
            self.curve.append({"step": state.global_step, "loss": round(logs["loss"], 4)})

    def on_step_end(self, args, state, control, **kwargs):
        self.write("training", state.global_step)

    def on_train_end(self, args, state, control, **kwargs):
        self.write("merging", state.global_step)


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
    (ROOT / "runs" / name / "finetune_progress.json").unlink(missing_ok=True)   # left by an earlier run
    if a.max_steps:
        ft["max_steps"] = a.max_steps
    if a.batch_size:
        ft["batch_size"] = a.batch_size
    if a.base:
        base = Path(a.base)
    else:
        gate_path = ROOT / "runs" / name / "gate.json"
        cleared = json.loads(gate_path.read_text()).get("finetune_base") if gate_path.exists() else None
        if not cleared:
            sys.exit(f"the gate has cleared no weights for the fine-tune (see {gate_path}); "
                     "run the gate stage, or pass --base for a run outside the pipeline")
        base = ROOT / "models" / name / cleared
    print(f"fine-tune base: {base}")
    mask = ft.get("response_mask")
    if mask is not None and response_mask.check(mask):
        sys.exit("; ".join(response_mask.check(mask)))
    if generation_prefix_problems(cfg.get("generation_prefix")):
        sys.exit("; ".join(generation_prefix_problems(cfg.get("generation_prefix"))))
    lora_dir = ROOT / "models" / name / f"finetuned-lora{a.tag}"
    merged_dir = ROOT / "models" / name / f"finetuned{a.tag}"
    t0 = time.time()

    model, tok = FastLanguageModel.from_pretrained(str(base), max_seq_length=ft["max_seq_length"],
                                                   load_in_4bit=bool(cfg.get("load_in_4bit")), dtype=None)
    model = FastLanguageModel.get_peft_model(
        model, r=ft["lora_r"], lora_alpha=ft["lora_alpha"], lora_dropout=0, bias="none",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        use_gradient_checkpointing="unsloth", random_state=ft["seed"])

    # For a multimodal model the loader returns a processor, whose call takes images first. The text
    # tokenizer inside it renders, measures and encodes the rows; the processor is what gets saved.
    text_tok = getattr(tok, "tokenizer", tok)

    rows, skipped = [], 0
    for line in (ROOT / "data" / "prepared" / name / "train.jsonl").read_text().splitlines():
        rec = json.loads(line)
        msgs = ([{"role": "system", "content": cfg["system_prompt"] + rec.get("system_suffix", "")}]
                + named_tool_messages(rec["messages"]))
        text = with_generation_prefix(
            text_tok.apply_chat_template(msgs, tools=rec["tools"], tokenize=False, add_generation_prompt=False,
                                         **cfg.get("chat_template_kwargs", {})), cfg.get("generation_prefix"))
        if len(text_tok(text, add_special_tokens=False)["input_ids"]) > ft["max_seq_length"]:
            skipped += 1
            continue
        rows.append({"text": text, "source": rec["source"]})
    n_tools = sum(r["source"] == "tools" for r in rows)
    by_source = {}
    for r in rows:
        by_source[r["source"]] = by_source.get(r["source"], 0) + 1
    print(f"training rows {len(rows)} {by_source}; skipped over length {skipped}")
    unmasked = 0
    if mask is None:
        ds = Dataset.from_list([{"text": r["text"]} for r in rows])
    else:
        encoded = [response_mask.encode(text_tok, r["text"], mask) for r in rows]
        unmasked = sum(sum(x != response_mask.IGNORE for x in e["labels"]) for e in encoded)
        empty = sum(all(x == response_mask.IGNORE for x in e["labels"]) for e in encoded)
        tokens = sum(len(e["input_ids"]) for e in encoded)
        print(f"response mask: {unmasked} of {tokens} tokens are trained on; rows with none {empty}")
        if empty:
            sys.exit(f"{empty} training rows have no token to train on; finetune.response_mask does not "
                     "match the text the chat template renders")
        ds = Dataset.from_list(encoded)

    trainer = SFTTrainer(
        model=model, tokenizer=text_tok, train_dataset=ds,
        callbacks=[Progress(ROOT / "runs" / name / "finetune_progress.json", ft["max_steps"])],
        args=SFTConfig(
            dataset_text_field="text", max_length=ft["max_seq_length"],
            per_device_train_batch_size=ft["batch_size"], gradient_accumulation_steps=ft["grad_accum"],
            warmup_steps=10, max_steps=ft["max_steps"], learning_rate=ft["learning_rate"], logging_steps=10,
            optim="adamw_8bit", weight_decay=0.01, lr_scheduler_type="linear", seed=ft["seed"],
            output_dir=str(ROOT / "runs" / name / "trainer"), report_to="none", save_strategy="no"))
    if mask is None:
        trainer = train_on_responses_only(trainer, instruction_part="<|im_start|>user\n",
                                          response_part="<|im_start|>assistant\n")
    else:
        # The trainer must carry the labels through unchanged and pad them with the ignore value.
        kept = sum(sum(x != response_mask.IGNORE for x in row["labels"]) for row in trainer.train_dataset)
        # The collator either pads the rows of a batch or packs them into one sequence, so the
        # labels are compared in row order over the whole batch.
        sample = range(min(2, len(rows)))
        batch = trainer.data_collator([trainer.train_dataset[i] for i in sample])
        got = [x for row in batch["labels"].tolist() for x in row if x != response_mask.IGNORE]
        if kept != unmasked or got != [x for i in sample for x in encoded[i]["labels"] if x != response_mask.IGNORE]:
            sys.exit("the trainer changed the labels computed from finetune.response_mask "
                     f"({kept} tokens trained on, {unmasked} computed)")
    result = trainer.train()
    train_seconds = time.time() - t0
    peak = torch.cuda.max_memory_allocated() / 1e9

    loss_curve = [{"step": h["step"], "loss": round(h["loss"], 4)} for h in trainer.state.log_history if "loss" in h]
    model.save_pretrained(str(lora_dir))
    tok.save_pretrained(str(lora_dir))
    merged, merge_record = None, None
    method = cfg.get("merge_method", "tool")
    if method not in ("tool", "stream"):
        sys.exit(f"merge_method is '{method}'; it is 'tool' or 'stream'")
    if not a.skip_merge and method == "stream":
        from merge_adapter import MergeError, merge
        generation_config = model.generation_config
        del trainer, model
        torch.cuda.empty_cache()
        try:
            merge_record = merge(base, lora_dir, merged_dir)
        except MergeError as e:
            sys.exit(f"merge of the fine-tune adapter failed: {e}")
        # The tool merge writes the tokenizer and the generation settings the fine-tune ran with,
        # so this path writes the same two over the copies taken from the base.
        tok.save_pretrained(str(merged_dir))
        generation_config.save_pretrained(str(merged_dir))
        merged = repo_path(merged_dir, ROOT)
    elif not a.skip_merge:
        model.save_pretrained_merged(str(merged_dir), tok, save_method="merged_16bit")
        merge_record = {"method": "Unsloth save_pretrained_merged, merged_16bit"}
        merged = repo_path(merged_dir, ROOT)

    record = {
        "stage": "finetune", "tool": f"unsloth {unsloth.__version__}", "base": repo_path(base, ROOT), "base_label": base.name,
        "method": "QLoRA, 4-bit base" if cfg.get("load_in_4bit") else "LoRA", "settings": ft,
        "rows": len(rows), "tool_rows": n_tools, "tool_fraction": round(n_tools / len(rows), 3),
        "rows_by_source": by_source,
        "response_mask": "unsloth train_on_responses_only, ChatML markers" if mask is None else mask,
        "trained_tokens": unmasked or None,
        "skipped_over_length": skipped, "steps": result.global_step,
        "final_train_loss": round(result.training_loss, 4),
        "loss_curve": loss_curve,
        "train_seconds": round(train_seconds, 1), "peak_gpu_memory_gb": round(peak, 2),
        "adapter": repo_path(lora_dir, ROOT), "merged": merged, "merge": merge_record,
        "total_seconds": round(time.time() - t0, 1),
    }
    (ROOT / "runs" / name / f"finetune{a.tag}.json").write_text(json.dumps(record, indent=2))
    print(json.dumps({k: v for k, v in record.items() if k != "loss_curve"}, indent=2))


if __name__ == "__main__":
    main()
