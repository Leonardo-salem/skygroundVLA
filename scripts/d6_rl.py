"""D6's RL step (#129): GRPO with a binary success reward, from a LoRA adapter, in a running AirSimNH. Each iteration
takes the next training episodes (scenarios.airsim_nh.train_candidates, from a seed the demonstrations and DAgger did
not use), flies each --group times with words sampled at --temperature, rewards a flight 1 when it succeeds by the
suite's rule (#109) and 0 otherwise, and updates the LoRA over every step of the episodes whose flights disagree (a
group that all succeeds or all fails carries no signal): one pass in --minibatches optimiser steps, PPO-clipped,
advantages normalised within each episode's group, no KL term (skyground_vla/rl.py). The log-probabilities the ratios
start from are computed after the flights by the same weights; LoRA dropout is off, so flights and update see one
policy. Steps whose answer is not a word (flown as "stop") are left out of the update.

Every iteration appends its flights to <out>/rollouts.jsonl and its numbers to <out>/metrics.jsonl, saves the adapter
in <out>/iter-<n> and, with the optimiser and the episode cursor, in <out>/last; --resume goes on from there (an
iteration cut short is flown again from its first episode; its rows in rollouts.jsonl are replaced by the later ones
with the same iteration number). The run stops early when the flights collapse (--collapse); metrics.jsonl then
names the RL model, the last iteration before the fall.

    AIRSIM_CLOCK=3 scripts/airsim.sh AirSimNH && PYTHONPATH=. .venv/bin/python scripts/d6_rl.py \
        --adapter runs/d6_dagger2/last --out runs/d6_rl
"""

import argparse
import json
import os
import random
import shutil
import statistics
import time

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import torch
from peft import set_peft_model_state_dict
from peft.helpers import disable_input_dtype_casting
from safetensors.torch import load_file
from transformers import AutoModelForImageTextToText, set_seed

from skyground_vla import REVISIONS, inference, rl, training
from skyground_vla.agents import vla
from skyground_vla.scenarios import airsim_nh as nh
from skyground_vla.sim import airsim as sim

# candidates generated per task, whatever the run's length: one random stream draws every task in turn, so the list
# (and the episode a saved cursor points to) depends on this number
CANDIDATES_PER_TASK = 300  # as scripts/d6_record.py --per-task 50 draws them


def log(path: str, entry: dict) -> None:
    print(json.dumps(entry), flush=True)
    with open(path, "a") as f:
        f.write(json.dumps(entry) + "\n")


def autocast(model):
    return torch.autocast("cuda", dtype=torch.bfloat16), disable_input_dtype_casting(model)


def fly_group(client, model, processor, episode, args) -> list[tuple[dict, list[dict]]] | None:
    """The episode flown args.group times with sampled words: per flight its record and its steps (the question the
    model was asked and the word it said, None if it said no word); None if the simulator could not set it up."""
    flights = []
    for _ in range(args.group):
        try:
            nh.setup(client, episode)
        except RuntimeError as err:
            print(f"{episode['id']:24s} setup failed: {err}", flush=True)
            return None
        steps = []

        def decide(sample, steps=steps):
            t0 = time.perf_counter()
            cast, nocast = autocast(model)
            with cast, nocast:
                (a,) = inference.predict(
                    model, processor, [sample], 1, 8, "action", 1.0, tuple(args.sensors), args.temperature
                )
            steps.append(sample | {"word": a["pred"]})
            return {"word": a["pred"], "raw": a["raw"], "seconds": time.perf_counter() - t0}

        flights.append((vla.flight(client, episode, decide), steps))
    return flights


def logprobs(model, processor, samples: list[dict], args) -> list[torch.Tensor]:
    """Each sample's answer-token log-probabilities under the current weights, without gradients."""
    out = []
    cast, nocast = autocast(model)
    with torch.no_grad(), cast, nocast:
        for i in range(0, len(samples), args.eval_batch_size):
            batch = training.collate(
                samples[i : i + args.eval_batch_size], processor, 1.0, tuple(args.sensors), "action"
            ).to("cuda")
            lp, mask = training.answer_logprobs(model, batch, args.temperature)
            out += [row[m] for row, m in zip(lp, mask, strict=True)]
    return out


def _aligned(rows: list[torch.Tensor], k: int) -> torch.Tensor:
    """Per-sample token values right-aligned in a (batch, k) window, as training.answer_logprobs returns them."""
    out = torch.zeros(len(rows), k, device="cuda")
    for i, r in enumerate(rows):
        out[i, k - len(r) :] = r
    return out


def update(model, processor, opt, params, samples, old, args, rng) -> dict:
    """One pass over the samples in args.minibatches optimiser steps of the clipped surrogate."""
    order = list(range(len(samples)))
    rng.shuffle(order)
    stats = {"loss": 0.0, "clipped": 0.0, "grad_norm": []}
    n_all = sum(len(o) for o in old)
    model.train()
    for chunk in (order[i :: args.minibatches] for i in range(args.minibatches)):
        n_tok = sum(len(old[i]) for i in chunk)
        for j in range(0, len(chunk), args.batch_size):
            idx = chunk[j : j + args.batch_size]
            batch = training.collate([samples[i] for i in idx], processor, 1.0, tuple(args.sensors), "action")
            cast, nocast = autocast(model)
            with cast, nocast:
                lp, mask = training.answer_logprobs(model, batch.to("cuda"), args.temperature)
                adv = torch.tensor([samples[i]["adv"] for i in idx], device="cuda")
                loss, clipped = rl.clipped_loss(
                    lp, _aligned([old[i] for i in idx], lp.shape[1]), adv, mask, args.clip_low, args.clip_high
                )
            (loss / n_tok).backward()
            stats["loss"] += loss.item() / n_all
            stats["clipped"] += clipped.item() * mask.sum().item() / n_all
        stats["grad_norm"].append(round(torch.nn.utils.clip_grad_norm_(params, 1.0).item(), 4))
        opt.step()
        opt.zero_grad(set_to_none=True)
    model.eval()
    return {"loss": round(stats["loss"], 5), "clipped": round(stats["clipped"], 4), "grad_norm": stats["grad_norm"]}


def save(out: str, model, opt, iteration: int, cursor: int) -> None:
    """The adapter after an iteration in <out>/iter-<n>, and with the optimiser and the cursor in <out>/last."""
    model.save_pretrained(os.path.join(out, f"iter-{iteration}"))
    tmp, last = os.path.join(out, "last.tmp"), os.path.join(out, "last")
    shutil.rmtree(tmp, ignore_errors=True)
    model.save_pretrained(tmp)
    torch.save({"iteration": iteration, "cursor": cursor, "opt": opt.state_dict()}, os.path.join(tmp, "state.pt"))
    shutil.rmtree(last, ignore_errors=True)
    os.rename(tmp, last)


def main():
    p = argparse.ArgumentParser(description="GRPO for D6's VLA in AirSimNH.")
    p.add_argument("--adapter", required=True, help="the LoRA adapter RL starts from")
    p.add_argument("--model", default="Qwen/Qwen3.5-4B")
    p.add_argument("--sensors", nargs="+", default=["rgb", "tir"])
    p.add_argument("--max-pixels", type=int, default=1_000_000)
    p.add_argument("--seed", type=int, default=3, help="train episodes' seed: 0 to 2 were demonstrations and DAgger")
    p.add_argument("--ids", nargs="*", help="only these candidate ids (smoke tests)")
    p.add_argument("--iterations", type=int, default=12)
    p.add_argument("--episodes", type=int, default=8, help="episodes per iteration")
    p.add_argument("--group", type=int, default=8, help="flights per episode")
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--minibatches", type=int, default=4, help="optimiser steps per iteration")
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--eval-batch-size", type=int, default=16, help="batch of the log-probability passes")
    p.add_argument("--clip-low", type=float, default=0.2)
    p.add_argument("--clip-high", type=float, default=0.28)
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--lora-alpha", type=int, default=32)
    p.add_argument(
        "--collapse",
        type=float,
        default=10.0,
        help="stop when two iterations in a row each fly this many points below iteration 1's success (0: never)",
    )
    p.add_argument("--out", required=True)
    p.add_argument("--resume", action="store_true", help="continue from <out>/last if it exists")
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "args.json"), "w") as f:
        json.dump(vars(args), f, indent=1)
    metrics, rollouts = os.path.join(args.out, "metrics.jsonl"), os.path.join(args.out, "rollouts.jsonl")

    set_seed(args.seed)
    model = AutoModelForImageTextToText.from_pretrained(
        args.model, revision=REVISIONS.get(args.model), dtype=torch.bfloat16, device_map="cuda"
    )
    model = training.add_lora(model, args.lora_r, args.lora_alpha, 0.0, args.adapter).eval()
    params = [p for p in model.parameters() if p.requires_grad]
    processor = inference.load_processor(args.model, args.max_pixels)
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    iteration, cursor = 0, 0
    last = os.path.join(args.out, "last")
    if args.resume and os.path.isdir(last):
        set_peft_model_state_dict(model, load_file(os.path.join(last, "adapter_model.safetensors")))
        state = torch.load(os.path.join(last, "state.pt"), weights_only=False)
        opt.load_state_dict(state["opt"])
        iteration, cursor = state["iteration"], state["cursor"]
        log(metrics, {"resumed_at_iteration": iteration})
    candidates = nh.train_candidates(nh.load_inventory(), args.seed, CANDIDATES_PER_TASK)
    if args.ids:
        candidates = [e for e in candidates if e["id"] in set(args.ids)]
    client = sim.connect()

    while iteration < args.iterations:
        torch.manual_seed(1000 * args.seed + iteration)
        t0 = time.time()
        flown, samples, mixed, setup_failed = [], [], 0, 0
        while len({r["id"] for r in flown}) < args.episodes and cursor < len(candidates):
            e = candidates[cursor]
            cursor += 1
            group = fly_group(client, model, processor, e, args)
            if group is None:
                setup_failed += 1
                continue
            adv = rl.group_advantages([float(rec["success"]) for rec, _ in group])
            mixed += any(adv)
            for k, ((rec, steps), a) in enumerate(zip(group, adv, strict=True)):
                row = {"iteration": iteration + 1, "id": e["id"], "task": e["task"], "light": e["light"], "flight": k}
                row |= {key: rec[key] for key in ("success", "seconds", "distance_m", "collided", "finished")}
                row |= {key: rec[key] for key in ("model_calls", "invalid", "words")}
                row |= {"advantage": round(a, 4), "model_s_median": round(statistics.median(rec["model_s"]), 3)}
                log(rollouts, row)
                flown.append(row)
                if a:
                    samples += [s | {"adv": a} for s in steps if s["word"] is not None]
        fly_s = time.time() - t0
        if not flown:
            raise SystemExit("no candidate episodes left")

        entry = {"iteration": iteration + 1, "episodes": len({r["id"] for r in flown}), "flights": len(flown)}
        entry["success"] = round(100 * statistics.mean(r["success"] for r in flown), 1)
        entry["by_task"] = {
            t: f"{sum(r['success'] for r in flown if r['task'] == t)}/{sum(r['task'] == t for r in flown)}"
            for t in nh.TASKS
        }
        calls = sum(r["model_calls"] for r in flown)
        entry |= {"mixed_groups": mixed, "setup_failed": setup_failed, "samples": len(samples)}
        entry |= {"parse": round(100 * (1 - sum(r["invalid"] for r in flown) / calls), 2)}
        t1 = time.time()
        if samples:
            old = logprobs(model, processor, samples, args)
            entry |= update(model, processor, opt, params, samples, old, args, random.Random(iteration))
            new = logprobs(model, processor, samples, args)
            n_tok = sum(len(o) for o in old)
            # the advantage-weighted log-likelihood the update raises, before and after it on the same steps
            for key, rows in (("objective_before", old), ("objective_after", new)):
                total = sum(s["adv"] * r.sum().item() for s, r in zip(samples, rows, strict=True))
                entry[key] = round(total / n_tok, 5)
            entry["kl"] = round(sum((o - n).sum().item() for o, n in zip(old, new, strict=True)) / n_tok, 6)
            entry["tokens"] = n_tok
        iteration += 1
        save(args.out, model, opt, iteration, cursor)
        entry |= {"fly_s": round(fly_s), "update_s": round(time.time() - t1)}
        entry["model_s_median"] = round(statistics.median(r["model_s_median"] for r in flown), 3)
        log(metrics, entry)
        del samples
        success = {m["iteration"]: m["success"] for m in map(json.loads, open(metrics)) if "success" in m}
        n = iteration
        if args.collapse and n >= 3 and all(success[k] <= success[1] - args.collapse for k in (n - 1, n)):
            log(metrics, {"stopped": "collapse", "rl_model": f"iter-{n - 2}"})
            break


if __name__ == "__main__":
    main()
