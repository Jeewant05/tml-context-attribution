#!/bin/bash
#SBATCH --job-name=recover
#SBATCH --account=tml_2026
#SBATCH --partition=a100_normal_q
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=/home/%u/tml/logs/%x-%j.out

# Recovery test (src/recover.py). Run after `python src/attribute.py merge` has written
# outputs/scores/{method}.jsonl. Resumable: if it stops, resubmit and it skips finished rows.
# Check the size first on the login node: add --plan-only to the python line below.
module reset
module load Miniforge3
source activate ~/.conda/envs/tml_a100
# Use the env's python by full path: a job submitted from an already-activated shell can end up
# with plain `python` lacking torch (job 9097113 failed this way). Stop early if the env is broken.
PY="$HOME/.conda/envs/tml_a100/bin/python"
"$PY" -c "import torch, transformers" || { echo "tml_a100 env not usable; aborting" >&2; exit 1; }
cd ~/tml
nvidia-smi --query-gpu=name,memory.total --format=csv
export HF_HUB_OFFLINE=1
"$PY" src/recover.py --prompts ~/repo/data/prompts.jsonl --generations outputs/generations.jsonl \
  --scores-dir outputs/scores --out outputs/recovery.jsonl
