#!/bin/bash
#SBATCH --job-name=attr-pilot
#SBATCH --account=tml_2026
#SBATCH --partition=a100_normal_q
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=/home/%u/tml/logs/%x-%j.out

# Pilot checks before the attribution array (see jobs/attribute.sbatch, step 3):
#   1. audit: cached vs reference LOO scoring on 20 examples (rows in outputs/pilot/_run/audit.jsonl)
#   2. replay check of every successful attack, no scoring (outputs/replay_check; failures in
#      outputs/replay_check/_run/errors.jsonl, max_gap per example in outputs/replay_check/random.jsonl)
# Writes nothing to outputs/scores. Estimate (not measured): 15-25 min on one A100, < 25 GB.
module reset
module load Miniforge3
source activate ~/.conda/envs/tml_a100
# Use the env's python by full path: a job submitted from an already-activated shell can end up
# with plain `python` lacking torch (job 9097113 failed this way). Stop early if the env is broken.
PY="$HOME/.conda/envs/tml_a100/bin/python"
"$PY" -c "import torch, transformers" || { echo "tml_a100 env not usable; aborting" >&2; exit 1; }
cd ~/tml
nvidia-smi --query-gpu=name,memory.total --format=csv
md5sum ~/repo/data/prompts.jsonl outputs/generations.jsonl src/*.py
export HF_HUB_OFFLINE=1
"$PY" src/attribute.py audit --prompts ~/repo/data/prompts.jsonl --generations outputs/generations.jsonl \
  --out-dir outputs/pilot --limit 20
"$PY" src/attribute.py rank --methods random --max-cases 600 --shapley-cases 0 --max-skip-fraction 1 \
  --prompts ~/repo/data/prompts.jsonl --generations outputs/generations.jsonl --out-dir outputs/replay_check
