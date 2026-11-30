"""Show saved GIF counts and running batch logs without importing CUDA."""
import json
from pathlib import Path
root=Path(__file__).resolve().parent
p=root/'status.json'
if p.exists():
    status=json.loads(p.read_text())
    print(f"Status: {status['status']}  GIFs: {status['completed']}/{status['expected']}")
    for method,row in status['methods'].items():
        print(f"{method:24s} {row['completed']:3d}/100  reference mismatches={row['reference_mismatches']}")
    for job in status.get('active',[]):
        print('RUNNING:',job['method'],'PID',job['pid'],'LOG',job['log'])
        path=Path(job['log'])
        if path.exists():
            with path.open('rb') as stream:
                stream.seek(max(0,path.stat().st_size-2048))
                lines=stream.read().decode(errors='replace').splitlines()
            if lines:print('  ',lines[-1])
    for failed in status.get('failed_batches',[]):print('FAILED:',failed)
else:print('Visualization has not started yet.')
