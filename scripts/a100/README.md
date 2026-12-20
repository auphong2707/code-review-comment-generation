# Revision Campaign on `A100-vast` (Slurm + Hugging Face Sync)

`A100-vast` runs **Slurm** with NVIDIA A100 80GB GPUs. The entire revision campaign runs through one launcher and batch script: [`revision.slurm`](revision.slurm). All datasets, legacy judge inputs, and campaign outputs sync through the single public Hugging Face dataset repository [`PhucInAI/code-review-comment-generation`](https://huggingface.co/datasets/PhucInAI/code-review-comment-generation).

## 1. Code and Hugging Face Inputs (No Rsync Required)

Pull tracked code via Git on the `A100-vast` login node, then fetch inputs and judge weights directly from Hugging Face:

```bash
git pull

# Create the isolated Hugging Face CLI virtualenv once (if not present)
python3 -m venv "$HOME/.cache/rcg-hf-cli"
"$HOME/.cache/rcg-hf-cli/bin/python" -m pip install 'huggingface-hub==0.34.3'

# Download datasets, 54 legacy judge inputs, and any completed revision outputs from HF
conda activate dieuvh_phuc_codereview
export RCG_A100_ATTENTION=eager RCG_DATASET_SERIAL=1
bash scripts/a100/revision.slurm --hf-sync-only

# Download Qwen2.5-Coder-3B-Instruct and gated Llama-3.1-8B-Instruct judge weights
bash scripts/pool/fetch_judge_models.sh
```

Keep `.env` at mode `600` in the server checkout root. Set `HF_TOKEN` in `.env` with write access to `PhucInAI/code-review-comment-generation` and read access to `meta-llama/Llama-3.1-8B-Instruct`.

## 2. Server Environment (`dieuvh_phuc_codereview`)

Activate the server Conda environment before running the launcher:

```bash
source /data2/shared/apps/conda/etc/profile.d/conda.sh
module load slurm
conda activate dieuvh_phuc_codereview
export RCG_A100_ATTENTION=eager RCG_DATASET_SERIAL=1
```

If creating `dieuvh_phuc_codereview` from scratch on the CUDA 11.7 / PyTorch 2.0.1 stack:

```bash
conda create -n dieuvh_phuc_codereview python=3.11 ipython pip -y
conda activate dieuvh_phuc_codereview
python -m pip install torch==2.0.1 torchvision==0.15.2 torchaudio==2.0.2 --index-url https://download.pytorch.org/whl/cu117
DS_BUILD_OPS=0 python -m pip install -r requirements.txt
export NLTK_DATA="$PWD/assets/cache/nltk_data"
python -m nltk.downloader -d "$NLTK_DATA" wordnet omw-1.4 punkt punkt_tab
```

With `RCG_A100_ATTENTION=eager`, the launcher and `--status` default to `assets/results/revision-a100-eager`, `assets/results/a100-eager-judges`, and `assets/results/a100-eager-preflight`.

## 3. Submit and Monitor

```bash
# Preview the sbatch command (no submission)
RCG_A100_ATTENTION=eager RCG_DATASET_SERIAL=1 bash scripts/a100/revision.slurm --preview

# Submit on 1 x A100 80GB (default)
RCG_A100_ATTENTION=eager RCG_DATASET_SERIAL=1 bash scripts/a100/revision.slurm --gpus 1

# Read-only status table + Slurm queue
RCG_A100_ATTENTION=eager bash scripts/a100/revision.slurm --status
```

Optional environment overrides:
- `RCG_A100_GPUS` (`1..4`, default `1`), `--mem-gb` (default `32` GB/GPU), `--time` (default `7-00:00:00`).
- `RCG_A100_PARTITION` (explicit Slurm partition; unset uses the cluster default) and `RCG_A100_ACCOUNT` (optional `--account`).
- `RCG_HF_SYNC=0` (skip Section 02 download when compute nodes lack outbound internet, after running `--hf-sync-only` on the login node).

## 4. Six Job Sections and Logs

Job logs write to `assets/logs/a100/jobs/`:

| Path | Content |
|---|---|
| `dieuvh_phuc_codereview-<jobid>.out` | Start/end banners, exit codes, durations, and 30-minute progress tables |
| `<jobid>/01-environment.log` | Modules, Python/PyTorch/CUDA check, allocated A100 80GB verification |
| `<jobid>/02-hf-status.log` | Hugging Face download of missing files + A–D / judge / pool status |
| `<jobid>/03-inputs.log` | Datasets, `cr_judge_subset.json`, judge safetensors, HF model cache |
| `<jobid>/04-campaign.log` | Periodic pool status snapshots |
| `<jobid>/04-campaign-pool.log` | Pool scheduler events (`scripts/pool/pool.sh`) |
| `<jobid>/05-hf-push.log` | Periodic (every 20 min after task completion) and final HF uploads |
| `<jobid>/06-summary.log` | Final summary and `afterany` walltime continuation status |

Per-task logs write to `assets/logs/a100/pool/<jobid>/chunk_<id>_<ts>.log` and `assets/logs/a100/chunk_<id>/`.

## 5. Results Sync via Hugging Face

While running, the job pushes `assets/results/revision-a100-*`, `assets/results/a100-*-judges`, and `assets/logs/a100*` to `PhucInAI/code-review-comment-generation`. Checkpoints (`checkpoint-*`), `.pool/` state, locks, and progress journals are excluded, and secret scanning runs before every push.

To pull results from Hugging Face onto another machine:

```bash
hf download PhucInAI/code-review-comment-generation --repo-type dataset --local-dir <target-dir>
```

## 6. Stop, Resume, and Mock Verification

- **Graceful stop**: `touch assets/results/revision-a100-eager/.pool/stop` under `RCG_A100_ATTENTION=eager` (or `revision-a100-native/.pool/stop` under default `sdpa`). Active tasks checkpoint and continuation is skipped. Remove the file before resubmitting.
- **Retry a failed task**: inspect the task log from `--status`, fix the root cause, remove `.pool/failed/<id>`, and resubmit.
- **Bash mock verification (no GPU, no Python environment needed)**:
  ```bash
  bash scripts/a100/check_job.sh
  bash scripts/pool/check_pool.sh
  ```
