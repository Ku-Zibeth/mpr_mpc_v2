#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.."
out="${1:-logs/exp3/cross_space_20261130}"
for split in development test; do
  if [[ "$split" == development ]]; then expected=60; else expected=100; fi
  while true; do
    ready=$(python - "$out" "$split" "$expected" <<'PY'
from pathlib import Path
import json,sys
p=Path(sys.argv[1]);s=json.loads((p/'status.json').read_text()) if (p/'status.json').exists() else {}
if s.get('status')=='incomplete':print('failed')
else:print('ready' if len(list((p/'labels'/sys.argv[2]).glob('*/*/labels.json')))>=int(sys.argv[3]) else 'waiting')
PY
)
    if [[ "$ready" == failed ]]; then printf 'Main queue incomplete; supplemental results already saved remain intact.\n'; exit 0; fi
    if [[ "$ready" == ready ]]; then break; fi
    sleep 30
  done
  bash Experiments/exp3/diagnosis/supplement.sh "$out" "$split" --final-values
done
while true; do
  state=$(python - "$out" <<'PY'
from pathlib import Path
import json,sys
print(json.loads((Path(sys.argv[1])/'status.json').read_text()).get('status'))
PY
)
  if [[ "$state" == complete || "$state" == incomplete ]]; then break; fi
  sleep 30
done
if [[ "$state" == complete ]]; then
  bash Experiments/exp3/diagnosis/effect_checks.sh "$out"
  bash Experiments/exp3/diagnosis/finalize.sh "$out"
fi
python - "$out" <<'PY'
from pathlib import Path
import sys
p=Path(sys.argv[1]);report=p/'FINAL_REPORT.md'
if report.exists():
    note='\n## Supplemental offline diagnostics\n\nSee phase1_diagnosis/supplement/SUPPLEMENTAL_DIAGNOSIS.md and exp3a_ranking/supplement/SUPPLEMENTAL_DIAGNOSIS.md for5/10-step ranking, physical–WM disagreement, per-candidate reward/feedback errors, measured offline horizon costs and replay-verified final-pool value preferences. These analyses do not change the locked online method. exp3b_realized_value/effect_check_verification.json checks actual P0 continuation against its original complete trajectory; native_route_progress_corrected.csv uses the real PRE-intervention native navigation progress, preserving the original post-first-step legacy labels separately.\n'
    if '## Supplemental offline diagnostics' not in report.read_text():report.write_text(report.read_text()+note)
PY
