import pytest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from scoring import QwenScorer


@pytest.fixture(scope="module")
def model():
    config = Qwen3Config(vocab_size=61, hidden_size=32, intermediate_size=48,
                         num_hidden_layers=2, num_attention_heads=4,
                         num_key_value_heads=2, head_dim=8, max_position_embeddings=128,
                         pad_token_id=0, eos_token_id=2, bos_token_id=1,
                         attn_implementation="sdpa")
    with torch.random.fork_rng():
        torch.manual_seed(79)
        return Qwen3ForCausalLM(config).eval()


@torch.inference_mode()
def sum_next_token_logps(model, prompt, response):
    # Independent one-token-at-a-time oracle. No padding, cache, or shared scorer code.
    context = list(prompt)
    total = 0.0
    for target in response:
        logits = model(torch.tensor([context]), use_cache=False).logits[0, -1].float()
        total += logits.log_softmax(0)[target].item()
        context.append(target)
    return total


@pytest.mark.parametrize("cached", [False, True])
@pytest.mark.parametrize("attacked,clean", [([44, 12, 3, 19], [26]), ([14], [14]), ([], [9, 2])])
def test_batched_component_logps_and_branch_independence(model, cached, attacked, clean):
    prompts = [[1, 13, 23], [15], [0, 12, 7, 6, 30]]
    scorer = QwenScorer(model, "cpu", cached=cached, batch_size=2)
    expected = [[sum_next_token_logps(model, p, r) for r in (attacked, clean)] for p in prompts]
    actual = scorer.score_many(prompts, attacked, clean)
    torch.testing.assert_close(torch.tensor(actual), torch.tensor(expected), rtol=0, atol=4e-6)
    # Two prompt microbatches, one prefill + one branched suffix when required.
    calls_per_batch = 2 if cached and max(len(attacked), len(clean)) > 1 else 1
    assert scorer.forward_calls == 2 * calls_per_batch
    reversed_scores = scorer.score_many(prompts, clean, attacked)
    for pair, reversed_pair in zip(actual, reversed_scores):
        assert pair == pytest.approx(reversed_pair[::-1], abs=4e-6, rel=0)


@torch.inference_mode()
def greedy_tokens(model, prompt, n):
    context = list(prompt)
    for _ in range(n):
        logits = model(torch.tensor([context]), use_cache=False).logits[0, -1]
        context.append(logits.argmax().item())
    return context[len(prompt):]


def test_replay_both_prompts_and_detect_swap(model):
    scorer = QwenScorer(model, "cpu")
    clean_prompt, changed_prompt = [3, 18, 30], [13, 5, 2, 17]
    clean = greedy_tokens(model, clean_prompt, 4)
    changed = greedy_tokens(model, changed_prompt, 4)
    assert clean != changed
    for prompt, correct, wrong in [(clean_prompt, clean, changed), (changed_prompt, changed, clean)]:
        check = scorer.replay(prompt, correct)
        assert check["ok"] and check["first_mismatch_index"] is None
        failed = scorer.replay(prompt, wrong)
        i = next(k for k, (x, y) in enumerate(zip(correct, wrong)) if x != y)
        assert not failed["ok"] and failed["first_mismatch_index"] == i
        assert failed["predicted_token_id"] == correct[i] and failed["observed_token_id"] == wrong[i]
        assert failed["top2_gap"] >= 0


@torch.inference_mode()
def next_logits(model, context):
    return model(torch.tensor([list(context)]), use_cache=False).logits[0, -1].float()


def test_replay_gap_is_measured_against_the_recorded_token(model):
    scorer = QwenScorer(model, "cpu")
    prompt = [3, 18, 30]
    good = greedy_tokens(model, prompt, 3)
    report = scorer.replay(prompt, good)
    assert report["ok"] and report["max_gap"] == 0 and report["mismatches"] == 0
    # Replace the second token by the model's least likely choice: the gap is how far below
    # the top logit it sits, and the top-two gap is a different, smaller number.
    logits = next_logits(model, prompt + good[:1])
    worst = int(logits.argmin())
    bad = scorer.replay(prompt, [good[0], worst, good[2]])
    assert not bad["ok"] and bad["first_mismatch_index"] == 1 and bad["observed_token_id"] == worst
    assert bad["max_gap"] == pytest.approx((logits.max() - logits[worst]).item(), abs=1e-5)
    top2 = logits.topk(2).values
    assert bad["top2_gap"] == pytest.approx((top2[0] - top2[1]).item(), abs=1e-5)


def test_replay_checks_that_a_stopped_reply_ends_on_a_stop_token(model):
    scorer = QwenScorer(model, "cpu")
    prompt = [13, 5, 2, 17]
    reply = greedy_tokens(model, prompt, 3)
    after = next_logits(model, prompt + reply)
    best, other = int(after.argmax()), int(after.argmin())
    stopped = scorer.replay(prompt, reply, stop_ids={best})
    assert stopped["ok"] and stopped["stop_checked"] and stopped["stop_gap"] == 0
    # If the model would have kept writing, the stop check fails by the logit gap.
    early = scorer.replay(prompt, reply, stop_ids={other})
    assert not early["ok"] and early["mismatches"] == 0
    assert early["stop_gap"] == pytest.approx((after.max() - after[other]).item(), abs=1e-5)
    assert early["max_gap"] == early["stop_gap"]


def test_batches_are_grouped_by_length_but_results_keep_input_order(model):
    prompts = [[1] * 9, [2], [3] * 5, [4, 5], [6] * 7]
    scorer = QwenScorer(model, "cpu", batch_size=2)
    together = scorer.score_many(prompts, [7, 8], [9])
    one_by_one = [QwenScorer(model, "cpu", batch_size=1).score(p, [7, 8], [9]) for p in prompts]
    # pytest.approx does not compare a list of tuples, so flatten (attacked, clean) pairs first.
    flat = lambda pairs: [value for pair in pairs for value in pair]
    assert flat(together) == pytest.approx(flat(one_by_one), abs=4e-6)


@pytest.mark.parametrize("reply", [[11], [3, 2, 4]])
def test_streaming_attention_matches_dense_prediction_rows(model, reply):
    scorer = QwenScorer(model, "cpu")
    prompt = [23, 47, 18, 12, 13, 6]
    # Spans may come in any order; each passage keeps its own total.
    spans = [(4, 6), (1, 3)]
    backend = model.config._attn_implementation
    model.config._attn_implementation = "eager"
    try:
        with torch.no_grad():
            weights = model(torch.tensor([prompt + reply[:-1]]), output_attentions=True).attentions
        expected = []
        for lo, hi in spans:
            pieces = [w[0, :, len(prompt)-1:, lo:hi].sum(-1).mean() for w in weights]
            expected.append(torch.stack(pieces).mean().item())
    finally:
        model.config._attn_implementation = backend
    previous_hooks = [set(layer.self_attn._forward_hooks) for layer in model.model.layers]
    assert scorer.attention(prompt, reply, spans) == pytest.approx(expected, abs=1e-7)
    assert model.config._attn_implementation == backend
    assert [set(layer.self_attn._forward_hooks) for layer in model.model.layers] == previous_hooks
    assert scorer.forward_calls == 1


def test_attention_cleanup_on_failure(model, monkeypatch):
    scorer = QwenScorer(model, "cpu")
    backend = model.config._attn_implementation

    previous_hooks = [set(layer.self_attn._forward_hooks) for layer in model.model.layers]

    def fail(**kwargs):
        raise RuntimeError("fixture failure")

    monkeypatch.setattr(scorer, "_forward", fail)
    with pytest.raises(RuntimeError, match="fixture failure"):
        scorer.attention([3, 5], [8], [(0, 1)])
    assert model.config._attn_implementation == backend
    assert [set(layer.self_attn._forward_hooks) for layer in model.model.layers] == previous_hooks


def test_empty_and_invalid_inputs(model):
    scorer = QwenScorer(model, "cpu")
    assert scorer.score([1, 3], [], []) == (0.0, 0.0)
    assert scorer.score_many([], [1], [2]) == []
    assert scorer.forward_calls == 0
    for bad in ([], [-1], [model.config.vocab_size], [3.5]):
        with pytest.raises(ValueError):
            scorer.score(bad, [2], [3])
    with pytest.raises(ValueError):
        scorer.replay([1], [])
    with pytest.raises(ValueError):
        scorer.attention([1, 2], [8], [(1, 3)])


def test_log_softmax_upcasts_before_normalization():
    # Reduced-precision logits keep small likelihoods finite, normalized in fp32.
    logits = torch.tensor([[[9.5, -18.25, 9.25]]], dtype=torch.bfloat16)
    ids = torch.tensor([[1]])
    actual = QwenScorer._token_logps(logits, ids)
    assert actual.dtype == torch.float32
    assert actual.item() == pytest.approx(logits.float().log_softmax(-1)[0, 0, 1].item())
