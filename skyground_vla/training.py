"""Pieces of the LoRA fine-tuning loop: batches, inputs with answer labels, the loss, resumable state."""

import os
import random
import shutil

import torch
from PIL import Image

from skyground_vla import inference, prompts

# Every linear projection in the LLM blocks: Gated DeltaNet, full attention and MLP: 248 in Qwen3.5-4B. Vision
# tower untouched.
LLM_LINEARS = (
    r".*language_model\.layers\.\d+\.("
    r"linear_attn\.(in_proj_qkv|in_proj_z|in_proj_a|in_proj_b|out_proj)"
    r"|self_attn\.(q_proj|k_proj|v_proj|o_proj)"
    r"|mlp\.(gate_proj|up_proj|down_proj))"
)


def add_lora(model, r: int, alpha: int, dropout: float, init_adapter: str | None = None):
    """The model with LoRA on every LLM linear (LLM_LINEARS), from an adapter's weights when given (same rank and
    target modules)."""
    from peft import LoraConfig, get_peft_model, set_peft_model_state_dict
    from safetensors.torch import load_file

    model = get_peft_model(model, LoraConfig(r=r, lora_alpha=alpha, lora_dropout=dropout, target_modules=LLM_LINEARS))
    if init_adapter:
        loaded = set_peft_model_state_dict(model, load_file(os.path.join(init_adapter, "adapter_model.safetensors")))
        if loaded.unexpected_keys or any("lora_" in k for k in loaded.missing_keys):
            raise ValueError(f"{init_adapter} does not match this LoRA configuration")
    return model


def size_batches(samples: list[dict], batch_size: int, rng: random.Random) -> list[list[int]]:
    """Micro-batches of samples whose first images have the same size (equal image token counts), in random order."""
    groups = {}
    for i, s in enumerate(samples):
        groups.setdefault(Image.open(next(iter(s["sensors"].values()))).size, []).append(i)
    batches = []
    for idx in groups.values():
        rng.shuffle(idx)
        batches += [idx[i : i + batch_size] for i in range(0, len(idx), batch_size)]
    rng.shuffle(batches)
    return batches


def collate(
    batch: list[dict], processor, scale: float = 1.0, sensors: tuple = ("rgb",), answer_format: str = "plain"
) -> dict:
    """Prompt + answer per sample (plain boxes, or the sample's action word for "action"), labels on the answer tokens
    only; images resized by scale per side."""
    texts, images, answers = [], [], []
    for s in batch:
        ims = inference.load_images(s, sensors)
        # the grid is relative to the image, so the answer is written from the original size
        w, h = ims[0].size
        if scale != 1.0:
            ims = [inference.rescale(im, scale) for im in ims]
        text = s["word"] if answer_format == "action" else prompts.answer_text(s["targets"], w, h)
        answer = text + "<|im_end|>"
        texts.append(inference.prompt_text(processor, s, len(ims), answer_format) + answer)
        answers.append(processor.tokenizer(answer, add_special_tokens=False)["input_ids"])
        images += ims
    inputs = processor(text=texts, images=images, padding=True, return_tensors="pt")
    # Left padding puts every answer at the end of its row, so logits are only needed for the last few positions.
    labels = torch.full_like(inputs["input_ids"], -100)
    for i, ids in enumerate(answers):
        assert inputs["input_ids"][i, -len(ids) :].tolist() == ids, "answer tokens differ inside the prompt"
        labels[i, -len(ids) :] = torch.tensor(ids)
    inputs["labels"] = labels
    return inputs


def answer_loss(model, batch: dict) -> torch.Tensor:
    labels = batch.pop("labels")
    k = int((labels != -100).sum(1).max())
    logits = model(**batch, logits_to_keep=k + 1).logits[:, :-1].float()
    return torch.nn.functional.cross_entropy(logits.flatten(0, 1), labels[:, -k:].flatten(), ignore_index=-100)


def answer_logprobs(model, batch: dict, temperature: float = 1.0) -> tuple[torch.Tensor, torch.Tensor]:
    """Log-probability of each answer token at a temperature, right-aligned in a (batch, k) window of the longest
    answer, and the mask of the window positions that are answer tokens."""
    labels = batch.pop("labels")
    k = int((labels != -100).sum(1).max())
    logits = model(**batch, logits_to_keep=k + 1).logits[:, :-1].float() / temperature
    target = labels[:, -k:]
    mask = target != -100
    logp = torch.log_softmax(logits, -1).gather(-1, target.clamp(min=0).unsqueeze(-1)).squeeze(-1)
    return logp * mask, mask


def save_state(out: str, model, opt, sched, step: int, micro: int, epoch_idx: int, pos: int) -> None:
    """Everything needed to continue the run: adapter, optimizer, schedule, RNG and data position, in <out>/last."""
    tmp, last = os.path.join(out, "last.tmp"), os.path.join(out, "last")
    shutil.rmtree(tmp, ignore_errors=True)
    model.save_pretrained(tmp)
    state = {"step": step, "micro": micro, "epoch_idx": epoch_idx, "pos": pos, "opt": opt.state_dict()}
    state |= {"sched": sched.state_dict(), "cpu_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state_all()}
    torch.save(state, os.path.join(tmp, "state.pt"))
    shutil.rmtree(last, ignore_errors=True)
    os.rename(tmp, last)
