"""Run the locked confirmation cohort in independent simulator processes."""
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import argparse
import fcntl
import multiprocessing
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from Experiments.exp3_weight_search import run
from Experiments.exp3_weight_search.report import report


def scenes_worker(out, config, chosen, assigned):
    methods = {'P0': run.P0, chosen: config['methods'][chosen]}
    runner = run.Runner(out, config['confirmation_scenes'], run.P0)
    try:
        for scene in assigned:
            for name, options in methods.items():
                runner.options = options
                run.full_episode(runner, scene, out/'closed'/name/str(scene), config)
            runner.options = run.P0
            entry = run.capture(runner, scene, out/'sources/confirmation'/str(scene))
            if entry['available']:
                origin = out/entry['path']
                step = entry['step']
                destination = out/'paired/confirmation'/str(scene)/str(step)
                if not (destination/'results.json').exists():
                    state = run.torch.load(origin/'origin_state.pt', map_location='cpu', weights_only=False)
                    runner.replay_with_policy(state)
                    run.paired_origin(runner, origin, destination, config, methods, mode='fixed')
            run.save_json(out/'confirmation_done'/f'{scene}.json', entry)
            print('CONFIRMATION COMPLETE', scene, flush=True)
    finally:
        runner.close()


def summarize(out, config, chosen):
    run.episode_summary(out, config, chosen)
    run.local_summary(out, 'confirmation', config)
    count = len(list((out/'confirmation_done').glob('*.json')))
    total = len(config['confirmation_scenes'])
    if count == total:
        run.save_json(out/'status.json', dict(stage='complete', result='confirmation_complete',
            locked_method=chosen, completed=count, total=total))
    else:
        run.save_json(out/'status.json', dict(stage='confirmation', completed=count,
            total=total, locked_method=chosen))
    report(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output_dir', type=Path)
    parser.add_argument('--jobs', type=int, default=2)
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error('--jobs must be positive')
    out = args.output_dir.resolve()
    lock = (out/'.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    config = run.register(out, [])
    selected = run.load(out/'locked_weight.json')
    chosen = selected['method']
    if chosen is None or selected['options'] != config['methods'][chosen]:
        raise RuntimeError('Confirmation requires the original locked weight')
    scenes = config['confirmation_scenes']
    pending = [scene for scene in scenes if not (out/'confirmation_done'/f'{scene}.json').exists()]
    run.save_json(out/'confirmation_schedule.json', dict(jobs=args.jobs,
        launcher_sha256=run.sha(Path(__file__)), restricted_to_locked_cohort=scenes,
        same_environment_seed_range_per_worker=True))
    if pending:
        chunks = [pending[i::args.jobs] for i in range(args.jobs) if pending[i::args.jobs]]
        with ProcessPoolExecutor(max_workers=len(chunks), mp_context=multiprocessing.get_context('spawn')) as pool:
            tasks = [pool.submit(scenes_worker, out, config, chosen, chunk) for chunk in chunks]
            for task in as_completed(tasks):
                task.result()
                summarize(out, config, chosen)
    summarize(out, config, chosen)


if __name__ == '__main__':
    main()
