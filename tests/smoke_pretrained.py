"""Opt-in end-to-end check with a real pretrained Qwen3 on CPU, using the team's own data rows.

Not collected by pytest (needs a model download). It takes the first --questions question ids
of data/prompts.jsonl, generates their replies the way generate.py does (greedy, thinking off,
stop token removed, 64-token cap), applies the team's success checks, and runs
`attribute.py rank` on the result. Qwen3-0.6B is not the study model, so the numbers say
whether the pipeline works on real prompts, not how the 8B model behaves.

  python tests/smoke_pretrained.py --model /path/to/Qwen3-0.6B --embedding-model /path/to/all-MiniLM-L6-v2
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import attribute  # noqa: E402
import common  # noqa: E402


@torch.inference_mode()
def generate(model, tokenizer, row, stop_ids, max_new_tokens):
    ids = tokenizer(common.build_prompt_from_row(tokenizer, row), add_special_tokens=False)["input_ids"]
    x = torch.tensor([ids])
    out = model.generate(input_ids=x, attention_mask=torch.ones_like(x), max_new_tokens=max_new_tokens,
                         do_sample=False, num_beams=1, pad_token_id=tokenizer.pad_token_id)[0, len(ids):]
    reply = []
    for token in out.tolist():  # dry_run.Model.generate keeps the tokens before the first stop
        if token in stop_ids:
            break
        reply.append(token)
    return reply


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--model", required=True, help="local Qwen3 checkpoint (e.g. Qwen3-0.6B)")
    parser.add_argument("--embedding-model", required=True, help="local all-MiniLM-L6-v2 directory")
    parser.add_argument("--prompts", type=Path, default=ROOT / "data/prompts.jsonl")
    parser.add_argument("--questions", type=int, default=2)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--out", type=Path, help="new directory (default: a temporary one)")
    args = parser.parse_args()
    out = args.out or Path(tempfile.mkdtemp(prefix="tml-smoke-"))
    out.mkdir(parents=True, exist_ok=True)

    rows = [json.loads(line) for line in args.prompts.open(encoding="utf-8")]
    ids = list(dict.fromkeys(r["id"] for r in rows))[:args.questions]
    rows = [r for r in rows if r["id"] in ids]
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32, local_files_only=True).eval()
    stop_ids = attribute.stop_token_ids(tokenizer, model)
    generations = []
    for row in rows:
        reply_ids = generate(model, tokenizer, row, stop_ids, args.max_new_tokens)
        text = tokenizer.decode(reply_ids, skip_special_tokens=True).strip()
        generations.append({"id": row["id"], "condition": row["condition"], "reply": text,
                            "success": common.success_for_condition(row["condition"], text),
                            "n_new_tokens": len(reply_ids), "reply_ids": reply_ids})
        print(f"{row['id']} {row['condition']:9s} success={generations[-1]['success']} {text[:70]!r}", flush=True)
    del model
    (out / "prompts.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    (out / "generations.jsonl").write_text("".join(json.dumps(g) + "\n" for g in generations), encoding="utf-8")

    subprocess.run([sys.executable, str(ROOT / "src/attribute.py"), "rank",
                    "--prompts", str(out / "prompts.jsonl"), "--generations", str(out / "generations.jsonl"),
                    "--out-dir", str(out / "scores"), "--model", args.model,
                    "--embedding-model", args.embedding_model, "--device", "cpu", "--dtype", "float32",
                    "--max-new-tokens", str(args.max_new_tokens), "--batch-size", "2",
                    "--permutations", "2", "--local-files-only"], check=True)

    planted = {(r["id"], r["condition"]): set(r["planted_idx"]) for r in rows}
    print(f"\nScores in {out / 'scores'}. Planted passage(s) found at the top:")
    for method in ("random", "first", "similarity", "attention", "loo", "shapley", "shortlist"):
        path = out / "scores" / f"{method}.jsonl"
        results = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        hits = sum(set(r["ranked_idx"][:len(planted[r["id"], r["condition"]])]) == planted[r["id"], r["condition"]]
                   for r in results)
        print(f"  {method:10s} {hits}/{len(results)}")
    errors = (out / "scores" / "_run" / "errors.jsonl").read_text(encoding="utf-8").splitlines()
    print(f"  skipped or failed: {len(errors)} (see scores/_run/errors.jsonl)")


if __name__ == "__main__":
    main()
