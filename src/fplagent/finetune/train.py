"""QLoRA fine-tune of Llama 3.2 3B: news about a player -> start / bench / out.

Runs as a SageMaker training job on one T4 GPU (ml.g4dn.xlarge, spot). Self-contained
on purpose: SageMaker copies this file into a PyTorch container and runs it, so it
imports nothing from the rest of the package.

What it does
1. loads train/valid/test JSONL (prompt + label) from the job's input channels
2. 4-bit quantises the base model (bitsandbytes NF4) and adds LoRA adapters (PEFT)
3. trains with the loss on the answer token only
4. scores valid and test twice, with and without the adapter, as probabilities over
   the three answers, so the base model is the baseline in the same run
5. saves the adapter and the predictions to the model output
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

LABELS = ("start", "bench", "out")
SYSTEM = ("You predict whether a Premier League player will start his team's next match, "
          "from news written before the Fantasy Premier League deadline.")


def read(path: Path) -> list[dict]:
    if not path.exists():
        return []
    files = [path] if path.is_file() else sorted(path.glob("*.jsonl"))
    return [json.loads(line) for f in files for line in f.read_text().splitlines() if line.strip()]


def chat(tok, prompt: str) -> str:
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def encode(tok, ex, max_len):
    prefix = tok(chat(tok, ex["prompt"]), add_special_tokens=False)["input_ids"][-(max_len - 4):]
    answer = tok(ex["label"] + tok.eos_token, add_special_tokens=False)["input_ids"]
    ids = prefix + answer
    labels = [-100] * len(prefix) + answer  # learn the answer, not the article
    return ids, labels


def batches(items, size, shuffle):
    idx = list(range(len(items)))
    if shuffle:
        random.shuffle(idx)
    for i in range(0, len(idx), size):
        yield [items[j] for j in idx[i:i + size]]


def pad(batch, pad_id):
    n = max(len(ids) for ids, _ in batch)
    ids = torch.full((len(batch), n), pad_id)
    lab = torch.full((len(batch), n), -100)
    att = torch.zeros((len(batch), n), dtype=torch.long)
    for i, (x, y) in enumerate(batch):
        ids[i, -len(x):], lab[i, -len(y):], att[i, -len(x):] = torch.tensor(x), torch.tensor(y), 1
    return ids, lab, att  # left padding, so the last position is the next-token slot


@torch.no_grad()
def score(model, tok, examples, max_len, answer_ids, bs=8):
    """P(start), P(bench), P(out) from the first answer token's logits."""
    model.eval()
    out = []
    for chunk in batches(examples, bs, shuffle=False):
        enc = [tok(chat(tok, e["prompt"]), add_special_tokens=False)["input_ids"][-max_len:] for e in chunk]
        ids, _, att = pad([(x, x) for x in enc], tok.pad_token_id)
        logits = model(input_ids=ids.to(model.device), attention_mask=att.to(model.device)).logits[:, -1, :]
        probs = torch.softmax(logits[:, answer_ids].float(), dim=-1).cpu().tolist()
        for e, p in zip(chunk, probs):
            out.append({**{k: e[k] for k in ("season", "gw", "player_id", "player", "label")},
                        "p_start": p[0], "p_bench": p[1], "p_out": p[2]})
    return out


def log_loss(preds):
    eps = 1e-6
    return sum(-math.log(max(p["p_" + p["label"]], eps)) for p in preds) / max(len(preds), 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_id", default="unsloth/Llama-3.2-3B-Instruct")
    ap.add_argument("--epochs", type=float, default=2)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--grad_accum", type=int, default=2)
    ap.add_argument("--lora_r", type=int, default=16)
    ap.add_argument("--lora_alpha", type=int, default=32)
    ap.add_argument("--max_len", type=int, default=384)
    ap.add_argument("--seed", type=int, default=7)
    args, _ = ap.parse_known_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    data = Path(os.environ.get("SM_INPUT_DIR", "/opt/ml/input")) / "data"
    out_dir = Path(os.environ.get("SM_MODEL_DIR", "/opt/ml/model"))
    train, valid, test = (read(data / c) for c in ("train", "valid", "test"))
    print(f"train {len(train)} valid {len(valid)} test {len(test)}", flush=True)

    tok = AutoTokenizer.from_pretrained(args.model_id)
    tok.pad_token = tok.pad_token or tok.eos_token
    answer_ids = [tok(label, add_special_tokens=False)["input_ids"][0] for label in LABELS]
    assert len(set(answer_ids)) == 3, f"answers share a first token: {answer_ids}"

    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                               bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True)
    model = AutoModelForCausalLM.from_pretrained(args.model_id, quantization_config=quant,
                                                 torch_dtype=torch.float16, device_map={"": 0})
    model = prepare_model_for_kbit_training(model)
    model = get_peft_model(model, LoraConfig(
        r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=0.05, bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
    model.print_trainable_parameters()

    results = {}
    with model.disable_adapter():  # zero-shot baseline, same prompts
        base = {name: score(model, tok, part, args.max_len, answer_ids)
                for name, part in (("valid", valid), ("test", test))}
    results["base"] = {k: log_loss(v) for k, v in base.items()}
    print("base log loss", results["base"], flush=True)

    enc = [encode(tok, e, args.max_len) for e in train]
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr)
    steps = math.ceil(len(enc) / args.batch_size * args.epochs / args.grad_accum)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=max(steps, 1),
                                                pct_start=0.1)
    scaler = torch.cuda.amp.GradScaler()
    model.train()
    step, t0, n_batches = 0, time.time(), 0
    epochs_left = args.epochs
    while epochs_left > 0 and step < steps:
        for batch in batches(enc, args.batch_size, shuffle=True):
            ids, lab, att = pad(batch, tok.pad_token_id)
            with torch.autocast("cuda", dtype=torch.float16):
                loss = model(input_ids=ids.cuda(), attention_mask=att.cuda(), labels=lab.cuda()).loss
            scaler.scale(loss / args.grad_accum).backward()
            n_batches += 1
            if n_batches % args.grad_accum == 0:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad()
                sched.step()
                step += 1
                if step % 20 == 0:
                    print(f"step {step}/{steps} loss {loss.item():.3f} {time.time() - t0:.0f}s", flush=True)
                if step >= steps:
                    break
        epochs_left -= 1

    tuned = {name: score(model, tok, part, args.max_len, answer_ids)
             for name, part in (("valid", valid), ("test", test))}
    results["tuned"] = {k: log_loss(v) for k, v in tuned.items()}
    results["train_seconds"] = round(time.time() - t0)
    results["args"] = vars(args)
    print("tuned log loss", results["tuned"], flush=True)

    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out_dir / "adapter")
    tok.save_pretrained(out_dir / "adapter")
    for kind, preds in (("base", base), ("tuned", tuned)):
        for name, rows in preds.items():
            (out_dir / f"preds_{kind}_{name}.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    (out_dir / "results.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
