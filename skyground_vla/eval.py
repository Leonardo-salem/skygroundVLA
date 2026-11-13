import argparse
import json
import os
import random
import time

import torch

from skyground_vla import data, inference, prompts
from skyground_vla.metrics import refdrone, selective


def main():
    p = argparse.ArgumentParser(description="Score a model on one split of a dataset.")
    p.add_argument("--model", default="Qwen/Qwen3.5-4B")
    p.add_argument("--adapter", help="LoRA adapter directory saved by train.py")
    p.add_argument("--dataset", choices=["refdrone", "dvref", "m3ot", "d5probe"], default="refdrone")
    p.add_argument(
        "--sensors", nargs="+", default=["rgb"], help="images per sample, in order; boxes refer to the first"
    )
    p.add_argument("--split", default="val")
    p.add_argument("--final", action="store_true", help="required for test: final models only, read once")
    p.add_argument("--limit", type=int, default=0, help="random subset, for smoke tests")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--max-pixels", type=int, default=prompts.MAX_PIXELS)
    p.add_argument("--scale", type=float, default=1.0, help="resize each image by this factor per side first")
    p.add_argument("--max-new-tokens", type=int, default=1024)
    p.add_argument(
        "--answer",
        choices=prompts.ANSWERS,
        default="json",
        help="plain for adapters trained by train.py, thermoground for its own adapters",
    )
    p.add_argument("--out", required=True)
    args = p.parse_args()
    if args.split == "test" and not args.final:
        p.error("test is read once per final model; pass --final")

    samples = data.load(args.dataset, args.split)
    if args.limit:
        samples = random.Random(0).sample(samples, args.limit)
    model = inference.load_model(args.model, args.adapter)
    processor = inference.load_processor(args.model, args.max_pixels)

    torch.cuda.reset_peak_memory_stats()
    start = time.time()
    answers = inference.predict(
        model, processor, samples, args.batch_size, args.max_new_tokens, args.answer, args.scale, tuple(args.sensors)
    )
    elapsed = time.time() - start

    rows = [{**s, **a, **refdrone.expression(a["pred"], s["targets"])} for s, a in zip(samples, answers, strict=True)]
    for r in rows:
        for kind in selective.KINDS:
            r[f"conf_{kind}"] = round(selective.confidence(r["token_logprobs"], kind), 4)
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "predictions.jsonl"), "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    n = len(rows)
    m = {
        **vars(args),
        **refdrone.score(rows),
        "parse": round(100 * sum(r["pred"] is not None for r in rows) / n, 2),
        "hit_token_limit": sum(r["new_tokens"] >= args.max_new_tokens for r in rows),
        "samples_per_s": round(n / elapsed, 2),
        "vis_tokens": round(sum(r["vis_tokens"] for r in rows) / n, 1),
        "new_tokens": round(sum(r["new_tokens"] for r in rows) / n, 1),
        "peak_mem_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2),
        "by": {k: refdrone.score_by(rows, k) for k in ("illumination", "type") if any(k in r for r in rows)},
        "selective": {
            k: selective.risk_coverage([r[f"conf_{k}"] for r in rows], [r["correct"] for r in rows])
            for k in selective.KINDS
        },
    }
    with open(os.path.join(args.out, "metrics.json"), "w") as f:
        json.dump(m, f, indent=1)
    print(json.dumps({k: v for k, v in m.items() if k not in vars(args) and k != "by"}))


if __name__ == "__main__":
    main()
