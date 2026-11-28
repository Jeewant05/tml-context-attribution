#!/bin/bash
#SBATCH --job-name=attribute
#SBATCH --account=tml_2026
#SBATCH --partition=a100_normal_q
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --array=0-7
#SBATCH --output=/home/%u/tml/logs/%x-%A_%a.out

# Attribution (Yash's code), one shard per array task. Proposed for Jeewant; adjust paths.
#
# Before submitting:
#   1. outputs/generations.jsonl must come from the current data/prompts.jsonl. generate.py skips
#      rows already in its output file, so move the old file away before regenerating:
#        mv outputs/generations.jsonl outputs/generations_pre_dedup.jsonl
#        sbatch jobs/generate.sbatch
#      A shard where more than 10% of examples fail the replay check publishes nothing.
#   2. Download the similarity model once on the login node (compute nodes may be offline):
#        python -c "from sentence_transformers import SentenceTransformer as S; S('sentence-transformers/all-MiniLM-L6-v2')"
#   3. Pilot on an interact GPU node, each in its own --out-dir so nothing lands in outputs/scores:
#        python src/attribute.py audit --prompts ~/repo/data/prompts.jsonl \
#          --generations outputs/generations.jsonl --out-dir outputs/pilot --limit 20
#      (prints how often cached scoring changes the LOO top 1 / top 2; rows in outputs/pilot/_run/audit.jsonl)
#      Calibrate the replay tolerance: replay every successful example without scoring.
#        python src/attribute.py rank --methods random --max-cases 600 --shapley-cases 0 \
#          --max-skip-fraction 1 --prompts ~/repo/data/prompts.jsonl \
#          --generations outputs/generations.jsonl --out-dir outputs/replay_check
#      Correct replies have checks.replay.*.max_gap near 0 in outputs/replay_check/random.jsonl;
#      failures are in outputs/replay_check/_run/errors.jsonl. Pass --replay-tolerance if needed.
#
# After every task has finished, merge the shards into outputs/scores/{method}.jsonl:
#   python src/attribute.py merge --out-dir outputs/scores
# A task that hit the time limit can be resubmitted with the same index; it resumes.
# Run other method subsets for the same shards only after this array finishes (the shard lock
# refuses a second job on a shard that is still running).
module reset
module load Miniforge3
source activate ~/.conda/envs/tml_a100
# Use the env's python by full path: a job submitted from an already-activated shell can end up
# with plain `python` lacking torch (job 9097113 failed this way). Stop early if the env is broken.
PY="$HOME/.conda/envs/tml_a100/bin/python"
"$PY" -c "import torch, transformers" || { echo "tml_a100 env not usable; aborting" >&2; exit 1; }
cd ~/tml
nvidia-smi --query-gpu=name,memory.total --format=csv
# Record which data this run used (run.json also stores the hashes).
sha256sum ~/repo/data/prompts.jsonl outputs/generations.jsonl
git -C ~/repo log -1 --format='prompts.jsonl from commit %h (%cd)' -- data/prompts.jsonl
export HF_HUB_OFFLINE=1  # both models must load from disk on the compute node
# --shard-count must equal the number of tasks in --array above (0-7 = 8).
"$PY" src/attribute.py rank \
  --prompts ~/repo/data/prompts.jsonl --generations outputs/generations.jsonl \
  --out-dir outputs/scores \
  --shard-index "$SLURM_ARRAY_TASK_ID" --shard-count 8
