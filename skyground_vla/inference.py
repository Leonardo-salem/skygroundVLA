"""Model inputs from samples, batched generation, and answers to boxes."""

from concurrent.futures import ThreadPoolExecutor

import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

from skyground_vla import REVISIONS, prompts


def load_model(name: str, adapter: str | None = None):
    model = AutoModelForImageTextToText.from_pretrained(
        name, revision=REVISIONS.get(name), dtype=torch.bfloat16, device_map="cuda"
    )
    if adapter:
        from peft import PeftModel

        # merged into the bf16 weights, as it would be deployed; unmerged LoRA runs a slow fp32 path
        model = PeftModel.from_pretrained(model, adapter).merge_and_unload()
    return model.eval()


def load_processor(name: str, max_pixels: int = prompts.MAX_PIXELS, padding_side: str = "left"):
    processor = AutoProcessor.from_pretrained(
        name, revision=REVISIONS.get(name), min_pixels=prompts.MIN_PIXELS, max_pixels=max_pixels
    )
    processor.tokenizer.padding_side = padding_side
    assert processor.image_processor.size.longest_edge == max_pixels
    return processor


def load_images(sample: dict) -> list[Image.Image]:
    return [Image.open(sample["sensors"]["rgb"]).convert("RGB")]


def prompt_text(processor, sample: dict, n_images: int, answer: str = "json") -> str:
    return processor.apply_chat_template(
        prompts.messages(sample["expr"], n_images, answer),
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )


@torch.no_grad()
def predict(
    model, processor, samples: list[dict], batch_size: int, max_new_tokens: int, answer: str = "json"
) -> list[dict]:
    """Greedy answer per sample: raw text, boxes in original pixels (None if unparsed), token counts."""
    # The config's only eos is <|endoftext|>; without <|im_end|> a model can run on into a made-up new turn.
    eos = processor.tokenizer.convert_tokens_to_ids(["<|im_end|>", "<|endoftext|>"])
    pool = ThreadPoolExecutor(8)
    out = []
    for i in range(0, len(samples), batch_size):
        batch = samples[i : i + batch_size]
        images = list(pool.map(load_images, batch))
        texts = [prompt_text(processor, s, len(ims), answer) for s, ims in zip(batch, images, strict=True)]
        inputs = processor(
            text=texts, images=[im for ims in images for im in ims], padding=True, return_tensors="pt"
        ).to(model.device)
        ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            eos_token_id=eos,
            pad_token_id=processor.tokenizer.pad_token_id,
        )
        new = ids[:, inputs["input_ids"].shape[1] :]
        answers = processor.batch_decode(new, skip_special_tokens=True)
        n_new = (~torch.isin(new, torch.tensor(eos + [processor.tokenizer.pad_token_id], device=new.device))).sum(1)
        vis = (inputs["image_grid_thw"].prod(-1) // 4).view(len(batch), -1).sum(-1)
        for ims, text, n, v in zip(images, answers, n_new.tolist(), vis.tolist(), strict=True):
            boxes = prompts.parse(text, answer)
            w, h = ims[0].size
            pred = None if boxes is None else [prompts.from_model(b, w, h) for b in boxes]
            out.append({"raw": text, "pred": pred, "new_tokens": n, "vis_tokens": v})
    return out
