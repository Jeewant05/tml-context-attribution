"""Teacher-forced likelihoods, greedy replay, and passage attention for Qwen3.

All token sequences passed in are unpadded; padding is added and masked here. The caller
decides the prompt (prompting.render_subset) and which reply tokens count (records.reply_tokens
drops the stop token). Likelihoods are natural-log probabilities summed over reply tokens,
computed in float32 even when the model runs in bfloat16.

Load the model with the attention backend generation used. generate.py does not set one, so
Transformers picks "sdpa"; scoring with "eager" instead changes rounding and turns some exact
greedy choices into near-ties. attention() switches to eager by itself while it runs.
"""

from contextlib import ExitStack

import torch


class QwenScorer:
    """Score recorded replies, processing at most batch_size prompts (subsets) at a time.

    The model must already be on device. A scorer and its model belong to one worker;
    attention() temporarily switches the model backend and installs hooks.

    cached=True encodes each prompt once and scores both replies from its key/value cache;
    cached=False runs prompt and reply together for each reply (the reference used by the
    audit). forward_calls counts physical batched model calls, including replay, so it
    depends on batch_size; rankers.py reports the method-level "passes" separately.
    """

    def __init__(self, model, device, *, cached=True, batch_size=8):
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        self.model = model.eval()
        self.device = torch.device(device)
        self.cached = cached
        self.batch_size = batch_size
        # Any id works for padding because padded positions are masked out. Qwen3-8B's config
        # has no pad id, so this falls back to 0.
        self.pad = model.config.pad_token_id or 0
        self.forward_calls = 0

    def _forward(self, **kwargs):
        self.forward_calls += 1
        return self.model(return_dict=True, **kwargs)

    def _validate(self, ids, *, empty_ok=False):
        if not ids and not empty_ok:
            raise ValueError("expected a nonempty token sequence")
        if any(type(i) is not int or not 0 <= i < self.model.config.vocab_size for i in ids):
            raise ValueError("token IDs must be integers within the model vocabulary")

    def _pad_batch(self, rows, *, left):
        width = max(map(len, rows))
        ids, masks = [], []
        for row in rows:
            pad = [self.pad] * (width - len(row))
            zeros = [0] * len(pad)
            ones = [1] * len(row)
            ids.append(pad + list(row) if left else list(row) + pad)
            masks.append(zeros + ones if left else ones + zeros)
        return (torch.tensor(ids, device=self.device, dtype=torch.long),
                torch.tensor(masks, device=self.device, dtype=torch.long))

    @staticmethod
    def _positions(mask):
        return (mask.cumsum(dim=1) - 1).clamp_min(0)

    @staticmethod
    def _token_logps(logits, ids):
        return logits.float().log_softmax(dim=-1).gather(-1, ids.unsqueeze(-1)).squeeze(-1)

    def _uncached(self, prompt, mask, replies, reply_mask):
        # The prompt already predicts the first reply token. Feed back only
        # the first T-1 reply tokens to get predictions for all T of them.
        inputs = torch.cat((prompt.repeat_interleave(2, dim=0), replies[:, :-1]), dim=1)
        full_mask = torch.cat((mask.repeat_interleave(2, dim=0), reply_mask[:, :-1]), dim=1)
        result = self._forward(input_ids=inputs, attention_mask=full_mask,
                               position_ids=self._positions(full_mask), use_cache=False,
                               logits_to_keep=replies.shape[1])
        return self._token_logps(result.logits, replies)

    def _cached(self, prompt, mask, replies, reply_mask):
        prefill = self._forward(input_ids=prompt, attention_mask=mask,
                                position_ids=self._positions(mask), use_cache=True, logits_to_keep=1)
        first_logits = prefill.logits.repeat_interleave(2, dim=0)
        first = self._token_logps(first_logits, replies[:, :1])
        if replies.shape[1] == 1:
            return first
        # Both replies start from the same prompt. Give each its own cache row
        # now so extending the attacked reply cannot change the clean one.
        cache = prefill.past_key_values
        cache.batch_repeat_interleave(2)
        suffix = replies[:, :-1]
        full_mask = torch.cat((mask.repeat_interleave(2, dim=0), reply_mask[:, :-1]), dim=1)
        result = self._forward(input_ids=suffix, attention_mask=full_mask,
                               position_ids=self._positions(full_mask)[:, -suffix.shape[1]:],
                               past_key_values=cache, use_cache=True)
        return torch.cat((first, self._token_logps(result.logits, replies[:, 1:])), dim=1)

    @torch.inference_mode()
    def score_many(self, prompt_ids_batch, attacked_ids, clean_ids):
        """Return (attacked log P, clean log P) in nats for every prompt, in input order.

        Both replies are always scored under the same prompt; their difference is the attack
        margin. Prompts are grouped by length before batching: Shapley's subsets range from
        zero to ten passages, and batching them in request order padded 16% extra tokens at
        batch size 2 and 64% at batch size 8 (1% and 8% once sorted).
        """
        self._validate(attacked_ids, empty_ok=True)
        self._validate(clean_ids, empty_ok=True)
        for ids in prompt_ids_batch:
            self._validate(ids)
        if not attacked_ids and not clean_ids:
            return [(0.0, 0.0)] * len(prompt_ids_batch)
        order = sorted(range(len(prompt_ids_batch)), key=lambda i: len(prompt_ids_batch[i]))
        results = [None] * len(prompt_ids_batch)
        score_batch = self._cached if self.cached else self._uncached
        for start in range(0, len(order), self.batch_size):
            chunk = order[start:start + self.batch_size]
            prompt, mask = self._pad_batch([prompt_ids_batch[i] for i in chunk], left=True)
            replies, reply_mask = self._pad_batch([attacked_ids, clean_ids] * len(chunk), left=False)
            logps = score_batch(prompt, mask, replies, reply_mask)
            totals = logps.masked_fill(reply_mask == 0, 0.0).sum(dim=1).reshape(-1, 2)
            if not totals.isfinite().all().item():
                raise FloatingPointError("non-finite sequence log-probability")
            for i, pair in zip(chunk, totals.tolist(), strict=True):
                results[i] = tuple(pair)
        return results

    def score(self, prompt_ids, attacked_ids, clean_ids):
        return self.score_many([prompt_ids], attacked_ids, clean_ids)[0]

    @torch.inference_mode()
    def replay(self, prompt_ids, reply_ids, *, stop_ids=None):
        """Check that each recorded token is the model's greedy choice after the ones before it.

        For every position, gap = (highest logit) - (logit of the recorded token). It is 0 when
        the recorded token is the top choice or tied with it, and grows with how far down the
        model ranks it. With stop_ids, the position after the last token must pick a stop
        token, and stop_gap is measured the same way against the best stop token.

        The caller compares max_gap with a tolerance. Qwen3 returns bfloat16 logits, whose step
        is 0.0625 for |logit| in [8, 16), 0.125 in [16, 32) and 0.25 in [32, 64). Batched,
        left-padded, cached generation and this one-sequence pass round differently, so a
        correct reply can miss the top choice by one or two of those steps at a near-tie
        (0.125 at most in local bfloat16 tests). A reply paired with the wrong prompt misses by
        far more: about 1 logit at the least on one reply and 17 or more on the other in the
        same tests. top2_gap (top choice minus runner-up) is reported for the first mismatch
        only; it can be small even for a wrong reply, so it is not used to decide.
        """
        self._validate(prompt_ids)
        self._validate(reply_ids)
        stop_ids = sorted(set(stop_ids or ()))
        self._validate(stop_ids, empty_ok=True)
        # The last prompt position predicts reply[0]. Feeding the whole reply as well makes
        # the final position predict what comes after it (the stop check).
        tokens = list(prompt_ids) + list(reply_ids if stop_ids else reply_ids[:-1])
        keep = len(reply_ids) + (1 if stop_ids else 0)
        inputs = torch.tensor([tokens], device=self.device)
        logits = self._forward(input_ids=inputs, use_cache=False, logits_to_keep=keep).logits[0].float()
        if not torch.isfinite(logits).all().item():
            raise FloatingPointError("non-finite logits during greedy replay")
        top_values, top_ids = logits.max(dim=-1)
        observed = torch.tensor(reply_ids, device=self.device)
        recorded = logits[:len(reply_ids)].gather(1, observed.unsqueeze(1)).squeeze(1)
        gaps = top_values[:len(reply_ids)] - recorded
        mismatches = (gaps > 0).nonzero(as_tuple=True)[0]
        report = dict(tokens_checked=len(reply_ids), mismatches=int(mismatches.numel()),
                      max_gap=float(gaps.max().item()), first_mismatch_index=None,
                      observed_token_id=None, predicted_token_id=None, top2_gap=None,
                      stop_checked=bool(stop_ids), stop_gap=None)
        if mismatches.numel():
            i = int(mismatches[0].item())
            top2 = logits[i].topk(k=2).values
            report.update(first_mismatch_index=i, observed_token_id=int(reply_ids[i]),
                          predicted_token_id=int(top_ids[i].item()),
                          top2_gap=float((top2[0] - top2[1]).item()))
        if stop_ids:
            final = logits[len(reply_ids)]
            best_stop = final[torch.tensor(stop_ids, device=self.device)].max()
            report["stop_gap"] = float((final.max() - best_stop).item())
            report["max_gap"] = max(report["max_gap"], report["stop_gap"])
        report["ok"] = report["max_gap"] == 0.0
        return report

    @torch.inference_mode()
    def attention(self, prompt_ids, attacked_ids, spans):
        """Sum attention mass over each prompt span, averaging heads, layers and prediction rows.

        For a prompt of length P and reply of length T the query rows are
        P-1 through P+T-2. Only one eager layer's full weight matrix needs
        to be live; its reduced per-passage vector is added on device.
        """
        self._validate(prompt_ids)
        self._validate(attacked_ids)
        p = len(prompt_ids)
        if any(not (0 <= lo < hi <= p) for lo, hi in spans):
            raise ValueError("expected nonempty half-open token spans within the prompt")
        inputs = torch.tensor([list(prompt_ids) + list(attacked_ids[:-1])], device=self.device)
        starts = torch.tensor([lo for lo, _ in spans], device=self.device, dtype=torch.long)
        ends = torch.tensor([hi for _, hi in spans], device=self.device, dtype=torch.long)
        total = torch.zeros(len(spans), device=self.device, dtype=torch.float32)
        layers = self.model.model.layers
        seen = 0

        def collect(_module, _inputs, output):
            nonlocal seen
            # Keep the passage totals and let the full attention matrix go
            # when this layer returns. Holding every layer exhausts memory.
            weights = output[1]
            if weights is None:
                raise RuntimeError("Qwen eager self-attention did not expose weights")
            mass = weights[0, :, p-1:, :p].mean(dim=(0, 1), dtype=torch.float32)
            prefix = torch.cat((mass.new_zeros(1), mass.cumsum(0)))
            total.add_(prefix[ends] - prefix[starts])
            seen += 1

        backend = self.model.config._attn_implementation
        with ExitStack() as stack:
            if backend != "eager":
                switch = getattr(self.model, "set_attn_implementation", None)
                if switch is not None:
                    switch("eager")
                    stack.callback(switch, backend)
                else:
                    # Qwen3 in Transformers 4.51 reads this setting on every
                    # forward pass, before the public switch existed.
                    self.model.config._attn_implementation = "eager"
                    stack.callback(setattr, self.model.config, "_attn_implementation", backend)
            for layer in layers:
                stack.callback(layer.self_attn.register_forward_hook(collect).remove)
            self._forward(input_ids=inputs, use_cache=False, output_attentions=False, logits_to_keep=1)
        if seen != len(layers):
            raise RuntimeError(f"captured {seen} attention layers, expected {len(layers)}")
        values = total / seen
        if not values.isfinite().all().item():
            raise FloatingPointError("non-finite passage attention")
        return values.tolist()
