import pytest


@pytest.mark.data
def test_collate_answer_does_not_depend_on_scale():
    from skyground_vla import data, inference, training

    processor = inference.load_processor("Qwen/Qwen3.5-4B", 6_000_000)
    sample = next(s for s in data.load("refdrone", "val") if len(s["targets"]) >= 2)
    one, two = training.collate([sample], processor, 1.0), training.collate([sample], processor, 2.0)

    def answer(inputs):
        return inputs["labels"][inputs["labels"] != -100].tolist()

    assert answer(one) == answer(two)
    assert two["image_grid_thw"].prod() > 3 * one["image_grid_thw"].prod()


def test_answer_logprobs_reads_the_answer_tokens_at_the_end():
    import torch

    from skyground_vla import training

    vocab = 5
    logits = torch.randn(2, 6, vocab)

    class Model:
        def __call__(self, input_ids, attention_mask, logits_to_keep):
            class Out:
                pass

            out = Out()
            out.logits = logits[:, -logits_to_keep:]
            return out

    labels = torch.full((2, 6), -100)
    labels[0, -2:] = torch.tensor([3, 1])  # a two-token answer
    labels[1, -1:] = torch.tensor([4])  # a one-token answer
    batch = {"input_ids": torch.zeros(2, 6, dtype=torch.long), "attention_mask": torch.ones(2, 6), "labels": labels}
    logp, mask = training.answer_logprobs(Model(), batch, temperature=2.0)
    assert mask.tolist() == [[True, True], [False, True]]
    expected = torch.log_softmax(logits / 2.0, -1)
    # the token at position i is predicted by the logits at i - 1
    assert logp[0].tolist() == pytest.approx([expected[0, 3, 3].item(), expected[0, 4, 1].item()])
    assert logp[1].tolist() == pytest.approx([0.0, expected[1, 4, 4].item()])
