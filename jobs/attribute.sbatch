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
#   - outputs/generations.jsonl must come from the current data/prompts.jsonl. Examples whose
#     replies do not replay under their prompt are skipped and listed in errors.jsonl.
#   - Download the similarity model once on the login node (compute nodes may be offline):
#       python -c "from sentence_transformers import SentenceTransformer as S; S('sentence-transformers/all-MiniLM-L6-v2')"
#   - Pilot first: python src/attribute.py audit --limit 20, and look at errors.jsonl.
#
# After every task has finished, merge the shards into outputs/scores/{method}.jsonl:
#   python src/attribute.py merge --out-dir outputs/scores
# A task that hit the time limit can be resubmitted with the same index; it resumes.
module reset
module load Miniforge3
source activate ~/.conda/envs/tml_a100
cd ~/tml
nvidia-smi --query-gpu=name,memory.total --format=csv
python src/attribute.py rank \
  --prompts ~/repo/data/prompts.jsonl --generations outputs/generations.jsonl \
  --out-dir outputs/scores \
  --shard-index "$SLURM_ARRAY_TASK_ID" --shard-count 8
