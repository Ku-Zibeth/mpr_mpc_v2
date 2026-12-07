"""Reuse the 16-map retest, collect 32 new maps, and redraw the pooled analysis."""
import argparse
import fcntl
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np

from Experiments.exp3 import retest
from Experiments.exp3.retest import load, save_json

RESULTS = ROOT / 'Experiments/results/exp3'
SOURCE = RESULTS / 'retained_retest_20261202'
OUTPUT = RESULTS / 'retained_retest_48_20261207'
NEW_SCENE_SEED = 20261207


def register(source, out, jobs):
    archived = load(source / 'protocol.json')
    old_scenes = archived['scenes']
    if len(old_scenes) != 16 or len(set(old_scenes)) != 16:
        raise RuntimeError('Expected 16 unique maps in the archived protocol')
    if load(source / 'status.json') != {'stage': 'complete', 'maps': 16}:
        raise RuntimeError('The original 16-map retest must be complete')
    with TemporaryDirectory(prefix='exp3-protocol-') as tmp:
        current = retest.protocol(Path(tmp), archived['jobs'], len(old_scenes))
    if archived != current:
        raise RuntimeError('The archived settings or recorded code/model hashes differ from this checkout')

    excluded = set(old_scenes)
    for path in [ROOT / 'scenarios/selected100.json', *sorted((ROOT / 'Experiments/exp3/splits').glob('*.json'))]:
        excluded.update(load(path)['scenarios'])
    pool = np.setdiff1d(np.arange(8_500_000, 8_600_000), sorted(excluded))
    new_scenes = np.random.default_rng(NEW_SCENE_SEED).choice(pool, size=32, replace=False).tolist()
    cfg = dict(archived, scenes=old_scenes + new_scenes, jobs=jobs,
               extension=dict(source=str(source), old_scenes=old_scenes, new_scenes=new_scenes,
                              new_scene_seed=NEW_SCENE_SEED, pool=[8_500_000, 8_600_000]))
    path = out / 'protocol.json'
    if path.exists() and load(path) != cfg:
        raise RuntimeError('The registered 48-map protocol changed. Resume with the original settings.')
    if not path.exists():
        save_json(path, cfg)
    return cfg


def verify_completed(out, scenes, methods):
    for scene in scenes:
        for stage in ('candidate', 'paired'):
            marker = out / 'progress' / stage / f'{scene}.json'
            if not marker.is_file() or load(marker)['scene'] != scene:
                raise RuntimeError(f'Missing {stage} completion marker for scene {scene}')
        entry = load(out / 'sources/retest' / str(scene) / 'capture.json')
        if entry['scene'] != scene:
            raise RuntimeError(f'Capture record does not match scene {scene}')
        if entry['available']:
            step = f"{entry['step']:04d}"
            files = [out / entry['path'] / 'candidates.npz',
                     out / 'labels/retest' / str(scene) / step / 'labels.json',
                     out / 'paired' / str(scene) / step / 'results.json']
            for path in files:
                if not path.is_file():
                    raise RuntimeError(f'Missing experiment record {path}')
        for method in methods:
            episode = out / 'closed' / method / str(scene) / 'episode.json'
            row = load(episode)
            if row['scenario'] != scene or row['technical_cutoff'] or row['method_options'] != methods[method]:
                raise RuntimeError(f'Incompatible closed-loop episode {episode}')


def import_archive(source, out, cfg):
    scenes = cfg['extension']['old_scenes']
    marker = out / 'archive_import.json'
    if not marker.exists():
        verify_completed(source, scenes, cfg['methods'])
        # The saved manifests refer to these paths relative to the experiment root.
        for name in ('initial_states', 'sources', 'labels', 'paired', 'closed', 'progress'):
            if (source / name).is_dir():
                shutil.copytree(source / name, out / name, dirs_exist_ok=True)
        verify_completed(out, scenes, cfg['methods'])
        save_json(marker, cfg['extension'])
    elif load(marker) != cfg['extension']:
        raise RuntimeError('Archived input does not match the registered extension')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=SOURCE)
    parser.add_argument('--output-dir', type=Path, default=OUTPUT)
    parser.add_argument('--jobs', type=int, default=4)
    parser.add_argument('--stage', choices=('prepare', 'all', 'analyze'), default='all')
    args = parser.parse_args()
    source, out = args.source.resolve(), args.output_dir.resolve()
    if args.jobs < 1 or source == out or source in out.parents or out in source.parents:
        parser.error('Use at least one worker and a separate results directory')
    out.mkdir(parents=True, exist_ok=True)
    with (out / '.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        cfg = register(source, out, args.jobs)
        import_archive(source, out, cfg)
        print(f'Exp3: 16 archived maps + 32 new maps. Results: {out}', flush=True)
        if args.stage == 'prepare':
            return
        try:
            if args.stage == 'all':
                # A CUDA context can be available even when the NVML utility fails.
                retest.torch.empty(1, device='cuda')
                retest.dispatch(out, cfg, 'candidate')
                retest.dispatch(out, cfg, 'paired')
            verify_completed(out, cfg['scenes'], cfg['methods'])

            from Experiments.exp3.retest_cases import main as plot_cases
            from Experiments.exp3.retest_report import information, performance, publish

            print('Analyzing and plotting all 48 maps', flush=True)
            info = information(out, cfg)
            stats = performance(out, cfg)
            if stats['episodes'] != 96:
                raise RuntimeError('Expected 96 completed episodes before plotting')
            publish(out, cfg, info, stats)
            plot_cases(out)
            report = out / 'REPORT.md'
            report.write_text(report.read_text().replace(
                '注册 48 个新地图', '合并原有 16 张地图和新增 32 张地图，共 48 张', 1))
            coverage = dict(maps=48, episodes=stats['episodes'], reused_maps=16, new_maps=32,
                            candidate_maps=info['origins_with_labels'],
                            fixed_reference_maps={window: values['discounted_return']['maps']
                                                  for window, values in stats['fixed_reference'].items()})
            save_json(out / 'coverage.json', coverage)
            save_json(out / 'status.json', dict(stage='complete', **coverage))
            print(f'Complete. Report: {out / "REPORT.md"}. Figures: {out / "figures"}', flush=True)
        except BaseException as error:
            save_json(out / 'status.json', dict(stage='incomplete', error=repr(error)))
            raise


if __name__ == '__main__':
    main()
