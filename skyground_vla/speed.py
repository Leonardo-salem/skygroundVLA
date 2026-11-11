"""Speed of one model as an operator would use it: one question at a time (batch 1), adapter merged into bf16.

Each question is timed by stage (image loading, preprocessing, vision tower, prefill, decoding) on a fixed random
subset of a split, after a few warm-up questions; the summary gives medians and p90s, and the peak GPU memory.
"""

import argparse
import json
import os
import random
import statistics
import time

import torch

from skyground_vla import data, inference, prompts

WARMUP = 5
STAGES = ("load", "preprocess", "vision", "prefill", "decode", "total")


def _timed(fn):
    torch.cuda.synchronize()
    start = time.perf_counter()
    out = fn()
    torch.cuda.synchronize()
    return out, time.perf_counter() - start


@torch.no_grad()
def time_one(model, processor, sample: dict, answer: str, scale: float, sensors: tuple, max_new_tokens: int) -> dict:
    """Seconds per stage for one question, and its token counts."""
    start = time.perf_counter()
    images = inference.load_images(sample, sensors)
    if scale != 1.0:
        images = [inference.rescale(im, scale) for im in images]
    load = time.perf_counter() - start

    def prepare():
        text = inference.prompt_text(processor, sample, len(images), answer)
        return processor(text=[text], images=images, return_tensors="pt").to(model.device)

    inputs, preprocess = _timed(prepare)
    _, vision = _timed(lambda: model.get_image_features(inputs["pixel_values"], inputs["image_grid_thw"]))
    _, first = _timed(lambda: model(**inputs, logits_to_keep=1))  # vision + prefill, up to the first token
    eos = processor.tokenizer.convert_tokens_to_ids(["<|im_end|>", "<|endoftext|>"])  # as in inference.predict
    ids, generate = _timed(
        lambda: model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            eos_token_id=eos,
            pad_token_id=processor.tokenizer.pad_token_id,
        )
    )
    return {
        "load": load,
        "preprocess": preprocess,
        "vision": vision,
        "prefill": first - vision,
        "decode": generate - first,
        "total": load + preprocess + generate,
        "new_tokens": ids.shape[1] - inputs["input_ids"].shape[1],
        "vis_tokens": int(inputs["image_grid_thw"].prod(-1).sum()) // 4,
    }


def summary(rows: list[dict]) -> dict:
    """Median and p90 (nearest rank below) of each stage in ms, decoding ms per token, median token counts."""
    out = {"n": len(rows)}
    for k in STAGES:
        v = sorted(r[k] for r in rows)
        out[k] = {
            "median_ms": round(1000 * statistics.median(v), 1),
            "p90_ms": round(1000 * v[int(0.9 * (len(v) - 1))], 1),
        }
    out["decode_ms_per_token"] = round(
        1000 * statistics.median(r["decode"] / max(r["new_tokens"] - 1, 1) for r in rows), 2
    )
    out["new_tokens"] = statistics.median(r["new_tokens"] for r in rows)
    out["vis_tokens"] = statistics.median(r["vis_tokens"] for r in rows)
    return out


def main():
    p = argparse.ArgumentParser(description="Seconds per question at batch 1 and peak memory of one model.")
    p.add_argument("--model", default="Qwen/Qwen3.5-4B")
    p.add_argument("--adapter", help="LoRA adapter directory saved by train.py, merged before timing")
    p.add_argument("--dataset", choices=["refdrone", "dvref", "m3ot"], default="refdrone")
    p.add_argument(
        "--sensors", nargs="+", default=["rgb"], help="images per sample, in order; boxes refer to the first"
    )
    p.add_argument("--split", default="val")
    p.add_argument("--limit", type=int, default=200, help="random subset of the split (seed 0), all of it when smaller")
    p.add_argument("--max-pixels", type=int, default=prompts.MAX_PIXELS)
    p.add_argument("--scale", type=float, default=1.0, help="resize each image by this factor per side first")
    p.add_argument("--max-new-tokens", type=int, default=1024)
    p.add_argument("--answer", choices=prompts.ANSWERS, default="json", help="plain for adapters trained by train.py")
    p.add_argument("--out", required=True)
    args = p.parse_args()
    if args.split == "test":
        p.error("speed is measured on val or dev; test is read only for accuracy, once")

    pool = data.load(args.dataset, args.split)
    samples = random.Random(0).sample(pool, min(args.limit, len(pool)))
    model = inference.load_model(args.model, args.adapter)
    processor = inference.load_processor(args.model, args.max_pixels)

    torch.cuda.reset_peak_memory_stats()
    rows = []
    for i, s in enumerate(samples[:WARMUP] + samples):
        t = time_one(model, processor, s, args.answer, args.scale, tuple(args.sensors), args.max_new_tokens)
        if i >= WARMUP:
            rows.append({"expr": s["expr"], "n_targets": len(s["targets"]), **t})
    result = {
        **vars(args),
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "peak_mem_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2),
        **summary(rows),
    }
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "speed.jsonl"), "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    with open(os.path.join(args.out, "speed.json"), "w") as f:
        json.dump(result, f, indent=1)
    print(
        json.dumps(
            {k: v["median_ms"] for k, v in result.items() if isinstance(v, dict)}
            | {"peak_mem_gb": result["peak_mem_gb"]}
        )
    )


if __name__ == "__main__":
    main()
