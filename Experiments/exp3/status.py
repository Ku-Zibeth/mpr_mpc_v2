"""Read-only progress; base Python is sufficient."""
import argparse,json
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--output-dir',type=Path,default=Path(__file__).resolve().parents[2]/'logs/exp3/cross_space_20261130');a=p.parse_args();root=a.output_dir
def count(pattern):return len(list(root.glob(pattern)))
status=json.loads((root/'status.json').read_text()) if (root/'status.json').exists() else {'status':'not_started'}
print(json.dumps(status,ensure_ascii=False,indent=2))
for split in ['development','validation','test','regression']:
    print(f'{split:12s} source full episodes={count("sources/"+split+"/*/episode.json")} labelled origins={count("labels/"+split+"/*/*/labels.json")} closed method episodes={count("closed/"+split+"/*/*/episode.json")}')
print('Real H1 paired origins:',count('exp3b_realized_value/h1/*/*/results.json'),'fixed-reference paired origins:',count('exp3b_realized_value/fixed/*/*/results.json'))
print('Report:',root/'FINAL_REPORT.md')
