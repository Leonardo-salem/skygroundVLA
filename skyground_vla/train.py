import argparse
import json
import math
import os
import random
import time
from functools import partial

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import torch
from peft import LoraConfig, get_peft_model, set_peft_model_state_dict
from peft.helpers import disable_input_dtype_casting
from safetensors.torch import load_file
from torch.utils.data import DataLoader
from transformers import AutoModelForImageTextToText, get_cosine_schedule_with_warmup, set_seed

from skyground_vla import REVISIONS, data, inference, prompts, training
from skyground_vla.metrics import refdrone


def log(out, entry):
    print(json.dumps(entry), flush=True)
    with open(os.path.join(out, "metrics.jsonl"), "a") as f:
        f.write(json.dumps(entry) + "\n")


def logged_eval_steps(out):
    path = os.path.join(out, "metrics.jsonl")
    if not os.path.exists(path):
        return set()
    return {e["step"] for e in map(json.loads, open(path)) if "eval" in e}


def evaluate_actions(model, processor, samples, batch_size, scale, sensors) -> tuple[list[dict], dict]:
    """Teacher-forced action accuracy: the share of steps where the model names the expert's word, overall and per
    word, and the parse rate."""
    answers = inference.predict(model, processor, samples, batch_size, 8, "action", scale, sensors)
    rows = [
        {k: v for k, v in s.items() if k != "sensors"} | a | {"right": a["pred"] == s["word"]}
        for s, a in zip(samples, answers, strict=True)
    ]
    per_word = {}
    for r in rows:
        per_word.setdefault(r["word"], []).append(r["right"])
    score = {
        "n": len(rows),
        "accuracy": round(100 * sum(r["right"] for r in rows) / len(rows), 2),
        "parse": round(100 * sum(r["pred"] is not None for r in rows) / len(rows), 2),
        "per_word": {w: round(100 * sum(v) / len(v), 1) for w, v in sorted(per_word.items())},
    }
    return rows, score


def evaluate(model, processor, splits, out, step, epoch, batch_size, scale, sensors, answer="plain"):
    model.eval()
    start = time.time()
    entry = {"step": step, "epoch": round(epoch, 3), "eval": {}}
    with torch.autocast("cuda", dtype=torch.bfloat16), disable_input_dtype_casting(model):
        for name, samples in splits.items():
            if answer == "action":
                rows, entry["eval"][name] = evaluate_actions(model, processor, samples, batch_size, scale, sensors)
                with open(os.path.join(out, f"{name}-step{step}.jsonl"), "w") as f:
                    for r in rows:
                        f.write(json.dumps(r) + "\n")
                continue
            answers = inference.predict(model, processor, samples, batch_size, 1024, "plain", scale, sensors)
            rows = [
                {**s, **a, **refdrone.expression(a["pred"], s["targets"])}
                for s, a in zip(samples, answers, strict=True)
            ]
            with open(os.path.join(out, f"{name}-step{step}.jsonl"), "w") as f:
                for r in rows:
                    f.write(json.dumps(r) + "\n")
            score = refdrone.score(rows)
            parse = round(100 * sum(r["pred"] is not None for r in rows) / len(rows), 2)
            entry["eval"][name] = {k: score[k] for k in ("n", "f1_inst", "acc_inst", "f1_img", "acc_img")} | {
                "parse": parse,
                "image": score["image"],
            }
    model.train()
    entry["eval_s"] = round(time.time() - start)
    log(out, entry)


def main():
    p = argparse.ArgumentParser(description="LoRA fine-tuning on one dataset with plain box or action answers.")
    p.add_argument("--model", default="Qwen/Qwen3.5-4B")
    p.add_argument(
        "--dataset", choices=["refdrone", "dvref", "m3ot", "d6expert", "d6dagger", "d6dagger2"], default="refdrone"
    )
    p.add_argument("--answer", choices=["plain", "action"], default="plain", help="action: D6's one word per step")
    p.add_argument("--init-adapter", help="start from this adapter's LoRA weights (same rank and target modules)")
    p.add_argument(
        "--sensors", nargs="+", default=["rgb"], help="images per sample, in order; boxes refer to the first"
    )
    p.add_argument("--eval-splits", nargs="+", default=["val", "dev"])
    p.add_argument("--max-targets", type=int, default=40, help="drop training expressions with more targets")
    p.add_argument("--max-pixels", type=int, default=prompts.MAX_PIXELS)
    p.add_argument("--scale", type=float, default=1.0, help="resize each image by this factor per side first")
    p.add_argument("--out", required=True)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--warmup", type=float, default=0.03)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--grad-accum", type=int, default=8)
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--lora-alpha", type=int, default=32)
    p.add_argument("--lora-dropout", type=float, default=0.05)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--grad-ckpt", action="store_true", help="gradient checkpointing, when memory is short")
    p.add_argument("--save-every", type=int, default=200)
    p.add_argument("--eval-every", type=int, default=400)
    p.add_argument("--eval-batch-size", type=int, default=32)
    p.add_argument("--max-steps", type=int, default=0, help="stop early; the lr schedule still spans all epochs")
    p.add_argument("--limit", type=int, default=0, help="random train subset, for smoke tests")
    p.add_argument("--eval-limit", type=int, default=0, help="random subset of each eval split, for smoke tests")
    p.add_argument("--resume", action="store_true", help="continue from <out>/last if it exists")
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "args.json"), "w") as f:
        json.dump(vars(args), f, indent=1)

    set_seed(args.seed)
    model = AutoModelForImageTextToText.from_pretrained(
        args.model, revision=REVISIONS.get(args.model), dtype=torch.bfloat16, device_map="cuda"
    )
    if args.grad_ckpt:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    set_seed(args.seed)  # LoRA init and dropout draw from the RNG
    model = get_peft_model(
        model,
        LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            target_modules=training.LLM_LINEARS,
        ),
    )
    if args.init_adapter:
        loaded = set_peft_model_state_dict(
            model, load_file(os.path.join(args.init_adapter, "adapter_model.safetensors"))
        )
        if loaded.unexpected_keys or any("lora_" in k for k in loaded.missing_keys):
            raise ValueError(f"{args.init_adapter} does not match this LoRA configuration")
    params = [p for p in model.parameters() if p.requires_grad]
    processor = inference.load_processor(args.model, args.max_pixels)

    train = [s for s in data.load(args.dataset, "train") if len(s["targets"]) <= args.max_targets]
    if args.limit:
        train = random.Random(args.seed).sample(train, args.limit)
    splits = {}
    for name in args.eval_splits:
        samples = data.load(args.dataset, name)
        n = min(args.eval_limit, len(samples)) if args.eval_limit else 0
        splits[name] = random.Random(0).sample(samples, n) if n else samples
    rng = random.Random(args.seed)
    steps_per_epoch = len(training.size_batches(train, args.batch_size, random.Random())) // args.grad_accum
    total = args.epochs * steps_per_epoch
    stop = min(args.max_steps or total, total)
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    sched = get_cosine_schedule_with_warmup(opt, math.ceil(args.warmup * total), total)
    start = None
    if args.resume and os.path.isdir(os.path.join(args.out, "last")):
        last = os.path.join(args.out, "last")
        set_peft_model_state_dict(model, load_file(os.path.join(last, "adapter_model.safetensors")))
        start = torch.load(os.path.join(last, "state.pt"), weights_only=False)
        opt.load_state_dict(start["opt"])
        sched.load_state_dict(start["sched"])
        torch.set_rng_state(start["cpu_rng"])
        torch.cuda.set_rng_state_all(start["cuda_rng"])
    log(
        args.out,
        {
            "trainable_params": sum(p.numel() for p in params),
            "n_train": len(train),
            "n_eval": {k: len(v) for k, v in splits.items()},
            "steps_per_epoch": steps_per_epoch,
            "total_steps": total,
            "stop": stop,
        },
    )

    model.train()
    step, micro, loss_sum, n_log, t0 = 0, 0, 0.0, 0, time.time()
    epoch_idx, skip = 0, 0
    if start is not None:
        step, micro, epoch_idx, skip = start["step"], start["micro"], start["epoch_idx"], start["pos"]
        for _ in range(epoch_idx):
            training.size_batches(train, args.batch_size, rng)  # replay the data order of the finished epochs
        log(args.out, {"resumed_at_step": step})
        if (step % args.eval_every == 0 or step == stop) and step not in logged_eval_steps(args.out):
            evaluate(
                model,
                processor,
                splits,
                args.out,
                step,
                step / steps_per_epoch,
                args.eval_batch_size,
                args.scale,
                tuple(args.sensors),
                args.answer,
            )
    torch.cuda.reset_peak_memory_stats()
    while step < stop:
        batches = training.size_batches(train, args.batch_size, rng)
        loader = DataLoader(
            train,
            batch_sampler=batches[skip:],
            collate_fn=partial(
                training.collate,
                processor=processor,
                scale=args.scale,
                sensors=tuple(args.sensors),
                answer_format=args.answer,
            ),
            num_workers=6,
        )
        pos, skip = skip, 0
        for batch in loader:
            pos += 1
            batch = batch.to("cuda")
            # LoRA weights stay fp32 for the optimizer; without this PEFT runs every adapter in fp32 (14% slower).
            with torch.autocast("cuda", dtype=torch.bfloat16), disable_input_dtype_casting(model):
                loss = training.answer_loss(model, batch) / args.grad_accum
            loss.backward()
            loss_sum += loss.item()
            micro += 1
            if micro % args.grad_accum:
                continue
            grad_norm = torch.nn.utils.clip_grad_norm_(params, 1.0).item()
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            n_log += 1
            epoch = step / steps_per_epoch
            if step % 10 == 0 or step == stop:
                log(
                    args.out,
                    {
                        "step": step,
                        "epoch": round(epoch, 3),
                        "loss": round(loss_sum / n_log, 4),
                        "lr": sched.get_last_lr()[0],
                        "grad_norm": round(grad_norm, 3),
                        "s_per_step": round((time.time() - t0) / n_log, 2),
                        "peak_mem_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2),
                    },
                )
                loss_sum, n_log, t0 = 0.0, 0, time.time()
            save = step % args.save_every == 0 or step == stop
            if save:
                model.save_pretrained(os.path.join(args.out, f"step-{step}"))
                training.save_state(args.out, model, opt, sched, step, micro, epoch_idx, pos)
            evaluate_now = step % args.eval_every == 0 or step == stop
            if evaluate_now:
                evaluate(
                    model,
                    processor,
                    splits,
                    args.out,
                    step,
                    epoch,
                    args.eval_batch_size,
                    args.scale,
                    tuple(args.sensors),
                    args.answer,
                )
            if save or evaluate_now:
                t0 = time.time()  # keep checkpoint and eval time out of s_per_step
            if step == stop:
                break
        epoch_idx += 1


if __name__ == "__main__":
    main()
