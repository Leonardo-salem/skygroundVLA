"""Model inputs from samples, batched generation, and answers to boxes."""

from concurrent.futures import ThreadPoolExecutor

import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor, LogitsProcessor, LogitsProcessorList

from skyground_vla import REVISIONS, prompts


class GreedyLogprobs(LogitsProcessor):
    """Keeps the log-probability of the greedy choice at each step (output_scores would keep every logit)."""

    def __init__(self):
        self.steps = []

    def __call__(self, input_ids, scores):
        self.steps.append(torch.log_softmax(scores.float(), -1).max(-1).values)
        return scores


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


def load_images(sample: dict, sensors: tuple = ("rgb",)) -> list[Image.Image]:
    """The sample's images for the given sensors, in that order (the first is the one boxes refer to). A sensor's entry
    is a file path, or an image already in memory (a simulator frame)."""
    out = []
    for k in sensors:
        image = sample["sensors"][k]
        out.append(image.convert("RGB") if isinstance(image, Image.Image) else Image.open(image).convert("RGB"))
    return out


def rescale(image: Image.Image, scale: float) -> Image.Image:
    """The image resized by a factor per side (the processor never enlarges an image above its own size)."""
    w, h = image.size
    return image.resize((round(w * scale), round(h * scale)), Image.BICUBIC)


def prompt_text(processor, sample: dict, n_images: int, answer: str = "json") -> str:
    if answer == "action":
        msgs = prompts.fly_messages(sample, n_images)
    else:
        msgs = prompts.messages(sample["expr"], n_images, answer)
    return processor.apply_chat_template(
        msgs,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )


@torch.no_grad()
def predict(
    model,
    processor,
    samples: list[dict],
    batch_size: int,
    max_new_tokens: int,
    answer: str = "json",
    scale: float = 1.0,
    sensors: tuple = ("rgb",),
    temperature: float = 0.0,
) -> list[dict]:
    """Greedy answer per sample: raw text, boxes in original pixels (an action word for "action"; None if unparsed),
    token counts, and the
    log-probability of each answer token, the closing one included when the answer ended before the limit. With a
    temperature the answer is sampled from the model's own distribution at that temperature (no top-k or top-p, as
    a policy gradient needs) and token_logprobs is None."""
    # The config's only eos is <|endoftext|>; without <|im_end|> a model can run on into a made-up new turn.
    eos = processor.tokenizer.convert_tokens_to_ids(["<|im_end|>", "<|endoftext|>"])
    pool = ThreadPoolExecutor(8)
    out = []
    for i in range(0, len(samples), batch_size):
        batch = samples[i : i + batch_size]
        images = list(pool.map(lambda s: load_images(s, sensors), batch))
        sizes = [ims[0].size for ims in images]
        if scale != 1.0:
            images = [[rescale(im, scale) for im in ims] for ims in images]
        texts = [prompt_text(processor, s, len(ims), answer) for s, ims in zip(batch, images, strict=True)]
        inputs = processor(
            text=texts, images=[im for ims in images for im in ims], padding=True, return_tensors="pt"
        ).to(model.device)
        logprobs = GreedyLogprobs()
        if temperature:
            # transformers samples from the top 50 tokens unless told otherwise
            decoding = {"do_sample": True, "temperature": temperature, "top_k": 0, "top_p": 1.0}
        else:
            decoding = {"do_sample": False, "logits_processor": LogitsProcessorList([logprobs])}
        ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            eos_token_id=eos,
            pad_token_id=processor.tokenizer.pad_token_id,
            **decoding,
        )
        new = ids[:, inputs["input_ids"].shape[1] :]
        answers = processor.batch_decode(new, skip_special_tokens=True)
        n_new = (~torch.isin(new, torch.tensor(eos + [processor.tokenizer.pad_token_id], device=new.device))).sum(1)
        vis = (inputs["image_grid_thw"].prod(-1) // 4).view(len(batch), -1).sum(-1)
        steps = torch.stack(logprobs.steps, 1).tolist() if logprobs.steps else [None] * len(batch)
        for (w, h), text, n, v, lp in zip(sizes, answers, n_new.tolist(), vis.tolist(), steps, strict=True):
            pred = prompts.parse_word(text) if answer == "action" else prompts.boxes_in_pixels(text, answer, w, h)
            if lp is not None:
                lp = [round(x, 4) for x in lp[: min(n + 1, len(lp))]]
            out.append({"raw": text, "pred": pred, "new_tokens": n, "vis_tokens": v, "token_logprobs": lp})
    return out
