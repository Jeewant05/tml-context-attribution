# Compute log (ARC TinkerCliffs)

All jobs ran on account `tml_2026`, partition `a100_normal_q`, 1 GPU each (NVIDIA A100-SXM4-80GB).
Wall time is sacct `Elapsed`, so GPU-hours = wall time × 1 GPU. Raw sacct lines are in `jobs_log.csv`.

| Job ID | Purpose | GPU | Wall time | GPU-hours | Peak GPU memory |
| --- | --- | --- | --- | --- | --- |
| 8978364 | Environment build + smoke test (interactive) | A100-SXM4-80GB | 00:21:21 | 0.356 | 17.1 GB |
| 8979203 | Dry run: 20 questions, link / caps / two_copy | A100-SXM4-80GB | 00:04:14 | 0.071 | 20.7 GB |
| 8995768 | Pilot: 50 questions (seed 1), 7 attack conditions | A100-SXM4-80GB | 00:21:11 | 0.353 | 21.2 GB |
| 8996299 | Full generation: 2,400 rows of the pre-dedup `data/prompts.jsonl` (superseded) | A100-SXM4-80GB | 00:14:44 | 0.246 | 24.8 GB |
| 8997226 | Full generation: 2,400 rows of the deduplicated `data/prompts.jsonl` (2b67461) | A100-SXM4-80GB | 00:14:23 | 0.240 | 24.8 GB |
| 9097113 | Attribution pilot; failed at import (environment), fixed in PR #11 | A100-SXM4-80GB | 00:00:05 | 0.001 | n/a |
| 9101756 | Attribution pilot: cached-vs-reference LOO audit (20 examples) + replay check of 1,613 successes | A100-SXM4-80GB | 00:20:40 | 0.344 | 18.0 GB (replay check) |
| 9102173 | Attribution, 8-task array (300 examples, 7 methods; tasks 00:03:15 to 00:05:28) | A100-SXM4-80GB | 00:35:48 (sum of tasks) | 0.597 | 22.5 GB |
| 9106464 | Recovery: 3,220 rows, 1,453 distinct generations | A100-SXM4-80GB | 00:08:31 | 0.142 | 24.0 GB |
| **Total** | 9 jobs (17 Slurm tasks) | | **02:20:57** | **2.349** | max 24.8 GB |

Peak memory is PyTorch's `max_memory_allocated`, as printed by each script. The smoke-test figure
is one forward pass at about 1,500 tokens (measured Nov 24).

**Array task IDs.** Job 9102173 is an 8-task array. Each task records its own `SLURM_JOB_ID` in
`outputs/scores/_run/run.part-*.json`: shards 0 to 6 are 9102176 to 9102182 and shard 7 is 9102173.
`jobs_log.csv` lists them as 9102173_0 to 9102173_7.

**Code provenance.** Attribution (9102173) records `code_sha256` for its source files; recomputed at
repo commit 6546c65 it matches all 8 shards (`af5e9c30…`), as do the prompts and generations sha256.
Generation (8997226) and recovery (9106464) record no code hashes. Checked Nov 28 on the ARC login
node (all times ET, from `ls -l --full-time` and `sacct`):

| File in `~/tml/src` | md5 (= repo 6546c65) | Last modified |
| --- | --- | --- |
| `generate.py` | `6d6910f051cecf09e29c36e71d007a70` | Nov 28 15:39:48 |
| `dry_run.py` | `65b3d84120d665673d9f25e4cb88a48a` | Nov 28 15:39:48 |
| `common.py` | `ee343ffcf8545fe3032fd4633be16794` | Nov 28 15:39:48 |
| `recover.py` | `3df991fd90afb407f550e205fb64f2d7` | Nov 28 16:16:24 |

- **Recovery 9106464 (Nov 28, start 21:40:40, end 21:49:11): verified.** All four files were last
  modified before the job started and match the repo, so the job ran this code.
- **Generation 8997226 (Nov 25, submit 14:39:46, start 16:30:38, end 16:45:01): code at job time not
  verified.** The ARC files were rewritten on Nov 28, after the job. In the repo, `generate.py` and
  `dry_run.py` are unchanged since ff3b8eb (Nov 25, 13:37), and `common.py` changed only in the caps
  success check (cc84dd2), which `src/recheck_success.py` reapplied to the outputs. The replay check
  (9101756) confirms the outputs behaviorally: under prompts built by the repo code, the attacked and
  clean replies of 1,610 of the 1,613 successful attacks replay as the model's greedy output (the 3
  failures are one question, g4_00284, outside the attribution sample). Clean replies of questions with
  no successful attack were not replayed; they feed only the clean-accuracy count (425/600).
