#!/usr/bin/env bash
# Build portable, checksummed GitHub Release assets from local experiment outputs.
set -euo pipefail
export LC_ALL=C
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
out="$(realpath -m -- "${1:?Usage: bash scripts/package_experiment_release.sh OUTPUT_DIR}")"
cd "$root"

if [[ -d "$out" ]]; then
  cd "$out"
  sha256sum -c SHA256SUMS
  exit 0
fi
mkdir -p -- "$(dirname -- "$out")"
build="$(mktemp -d --tmpdir="$(dirname -- "$out")" .release-build.XXXXXXXX)"
stage=''
trap 'rm -rf -- "$build"; if [[ -n "$stage" ]]; then rm -rf -- "$stage"; fi' EXIT
stage="$(mktemp -d --tmpdir="$(git rev-parse --absolute-git-dir)" release-stage.XXXXXXXX)"

data_paths=(Experiments/results reports/selected_run logs)
printf '%s\n' 'Staging experiment records'
cp -al --parents -- "${data_paths[@]}" "$stage"

# Convert local absolute links in the staged copy to relative paths. The tar
# archive preserves the links, so reused A data is shipped once.
python3 - "$root" "$stage" <<'PY'
import os
import sys
from pathlib import Path

root, stage = map(Path, sys.argv[1:])
for folder, directories, files in os.walk(stage):
    for name in [*directories, *files]:
        link = Path(folder) / name
        relative = link.relative_to(stage)
        if link.suffix == '.pt' and not link.is_dir():
            is_replay_state = (name == 'origin_state.pt' and
                               relative.is_relative_to('Experiments/results/exp3'))
            if not is_replay_state:
                link.unlink()
                continue
        if not link.is_symlink():
            continue
        original = root / relative
        target = Path(os.path.normpath(original.parent / os.readlink(link)))
        if not target.is_relative_to(root):
            raise SystemExit(f"Archive link points outside the project: {original}")
        relative_target = os.path.relpath(stage / target.relative_to(root), link.parent)
        link.unlink()
        link.symlink_to(relative_target)
PY

excluded=(
  --exclude='__pycache__' --exclude='.pytest_cache' --exclude='.DS_Store'
  --exclude='.venv' --exclude='.env' --exclude='.env.*' --exclude='wandb'
  --exclude='.git' --exclude='.netrc' --exclude='*.key' --exclude='*.pem'
  --exclude='*.lock' --exclude='*.pid' --exclude='*.pyc'
  --exclude='checkpoints' --exclude='model_checkpoints'
  --exclude='*.pth' --exclude='*.ckpt'
  --exclude='*.safetensors' --exclude='*.onnx'
  --exclude='*.gif'
)
printf '%s\n' 'Packing experiments, reports, trajectories, and plots'
tar -C "$stage" "${excluded[@]}" -cf - "${data_paths[@]}" \
  | gzip -1 | split --verbose -b 1500M -d -a 3 - "$build/experiments.tar.gz.part-"

cd "$build"
sha256sum -- experiments.tar.gz.part-* > SHA256SUMS
cat > RELEASE_NOTES.md <<'NOTES'
Experiment 2, 3 and 5 datasets, fixed-100 benchmarks, per-episode and step
records, trajectories, and plots.
Start with [Experiments/RESULTS.md](https://github.com/Ku-Zibeth/mpr_mpc_v2/blob/main/Experiments/RESULTS.md).
The trained model checkpoints remain local. Experiment 3 replay state files
(`origin_state.pt`) are included with the raw experiment data.

Download every part and SHA256SUMS into a single directory. Then run
the following, replacing the project path with your checkout:

```bash
sha256sum -c SHA256SUMS
cat experiments.tar.gz.part-* | tar -xzf - -C /path/to/mpr_mpc_v2
```
NOTES
mv -T -- "$build" "$out"
printf 'Release assets ready in %s\n' "$out"
