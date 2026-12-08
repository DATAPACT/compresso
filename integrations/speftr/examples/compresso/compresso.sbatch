#!/bin/bash
# Slurm template: Compresso + PESFT on a 3-4M-row SFT set, 4x A100, 2 days.
# Replace every <...> placeholder, then: sbatch examples/compresso/compresso.sbatch
#
# 1. full   split off the eval rows, keep every train row (baseline data)
# 2. pilot  PILOT_STEPS optimizer steps on the full data -> samples/s
# 3. prune  Compresso keeps as many rows as the remaining hours can train
# 4. train  PESFT under DDP on the coreset
# 5. table  before/after compute table (full run projected from the pilot)
#
# Not yet validated end to end on this hardware; see README "Status".

#SBATCH --job-name=speftr-compresso
#SBATCH --account=<account>
#SBATCH --partition=<gpu-partition>
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=256G
#SBATCH --time=2-00:00:00
#SBATCH --output=%x-%j.out

set -euo pipefail

cd <path-to-your-speftr-clone>
# Models, datasets and the embedding model downloaded beforehand; compute
# nodes often have no internet.
export HF_HOME=<shared-hf-cache>
export HF_HUB_OFFLINE=1
export HF_HUB_DISABLE_TELEMETRY=1

JOB_HOURS=48
SAFETY_HOURS=${SAFETY_HOURS:-2}   # final save, eval, table, slack
PILOT_STEPS=${PILOT_STEPS:-100}
EPOCHS=${EPOCHS:-1}
NGPU=4
RUN=${SLURM_JOB_ID:-local}
FULL=./data/compresso-full-$RUN
PRUNED=./data/compresso-pruned-$RUN
PILOT=./models/compresso-pilot-$RUN
OUT=./models/speftr-compresso-$RUN

# 1. Eval hold-out + full train split (no pruning).
uv run python -m examples.compresso.compresso_prune \
    --keep_fraction 1 --output_dir "$FULL"

# 2. Pilot: measures train_samples_per_second on these GPUs and settings.
#    Its first steps include warm-up, so the estimate is conservative.
uv run torchrun --standalone --nproc_per_node $NGPU \
    -m examples.compresso.compresso_train \
    --data_dir "$FULL" --max_steps "$PILOT_STEPS" \
    --eval_strategy no --save_strategy no --output_dir "$PILOT"

# 3. Prune to what the hours left can train. Embedding runs on all 4 GPUs
#    and is cached, so a resubmitted job skips the chunks already done.
LEFT_HOURS=$(python3 -c "print(max(1.0, $JOB_HOURS - $SAFETY_HOURS - $SECONDS / 3600))")
echo "Hours left for prune + train: $LEFT_HOURS"
uv run python -m examples.compresso.compresso_prune \
    --wall_clock_hours "$LEFT_HOURS" \
    --pilot_metrics "$PILOT/train_metrics.json" \
    --num_train_epochs "$EPOCHS" \
    --devices cuda:0 cuda:1 cuda:2 cuda:3 \
    --cache_dir ./cache/compresso-emb \
    --output_dir "$PRUNED"

# 4. Train on the coreset. 4 GPUs x 8 rows x accumulation 1 = 32 rows/step.
uv run torchrun --standalone --nproc_per_node $NGPU \
    -m examples.compresso.compresso_train \
    --data_dir "$PRUNED" --num_train_epochs "$EPOCHS" --output_dir "$OUT"

# 5. Before/after table for the README.
uv run python -m examples.compresso.compresso_compare --n_gpus $NGPU \
    --num_train_epochs "$EPOCHS" \
    --run "Full data (projected)=$PILOT:$FULL" \
    --run "Compresso MFC=$OUT:$PRUNED" | tee "$OUT/compresso_table.md"
