"""Import only the original A journals, raw traces and exact fixed references."""
import json
from pathlib import Path

from Experiments.common.io import METHODS, save_json, sha
from Experiments.exp2_execution_gap.run_closed_loop import unit_id


def _read(path):
    return json.loads(path.read_text())


def verify_protocol(source, expected, runtime):
    manifest_path = source / 'manifest.json'
    original = _read(manifest_path)
    for key in ('checkpoint_sha256', 'profile_sha256', 'all_protocol_scenarios',
                'jobs', 'perturbations', 'severity_levels', 'noise_seeds',
                'skip_fixed_reference', 'experiment'):
        if original[key] != expected[key]:
            raise RuntimeError(f'Saved A protocol differs: {key}')
    for key, value in runtime.items():
        if original[key] != value:
            raise RuntimeError(f'Saved A runtime differs: {key}')
    experiment = expected['protocol'] | {'methods': original['protocol']['methods']}
    if experiment != original['protocol'] or original['smoke']:
        raise RuntimeError('Expected saved A from the same formal experiment protocol')
    scenarios = expected['scenarios']
    if original['scenarios'][:len(scenarios)] != scenarios:
        raise RuntimeError('Saved A scenario order differs')
    return {'directory': str(source), 'manifest_sha256': sha(manifest_path)}


def reuse_baseline(source, out, tasks, scenarios, protocol):
    baseline = METHODS[0]
    files = set()

    def require(path):
        path = Path(path)
        if path.is_absolute() or '..' in path.parts or not (source/path).is_file():
            raise RuntimeError(f'Missing or invalid saved A file: {path}')
        files.add(path)

    initial = {}
    for scene in scenarios:
        rel = Path('initial_states') / f'{scene}.json'
        require(rel)
        initial[scene] = _read(source / rel)
    require(Path('effective_configs') / f'{baseline}_runtime.json')
    for task in tasks:
        unit = unit_id(task)
        require(Path('effective_configs') / f'{unit}.yaml')
        for scene in scenarios:
            rel = Path('completed') / unit / f'{scene}.json'
            require(rel)
            row = _read(source / rel)
            expected = dict(method=baseline, scenario=scene, condition=task['kind'],
                            severity=task['severity'], noise_seed=task['noise_seed'],
                            test_seed=protocol['seed'], episode_seed=(protocol['seed']+scene)%2**32,
                            technical_smoke=False, initial_hashes=initial[scene]['hashes'],
                            initial_geometry_hash=initial[scene]['geometry_hash'])
            if any(row.get(key) != value for key, value in expected.items()):
                raise RuntimeError(f'Saved A episode does not match protocol: {rel}')
            for field in ('telemetry_path', 'trajectory_path', 'road_geometry_path'):
                if Path(row[field]).parent.name != unit:
                    raise RuntimeError(f'Saved A path has wrong condition: {rel} {field}')
                require(row[field])

    coverage = {}
    for scene in scenarios[:protocol['fixed_reference']['map_count']]:
        for step in protocol['fixed_reference']['origin_steps']:
            origin_file = Path('exp2/origins') / f'{scene}_{step}.json'
            if not (source / origin_file).exists():
                continue
            require(origin_file)
            origin = _read(source / origin_file)
            if float(origin['reference']['horizon']) < 1.5:
                continue
            pair = Path('exp2/fixed_reference_pairs') / f'{scene}_{step}'
            baseline_file = source / pair / 'baseline_reuse.json'
            if baseline_file.exists():
                checks = _read(baseline_file)['checks']
            else:
                checks = _read(source / pair / 'pair.json')['checks'][baseline]
            if (checks['hashes'] != origin['snapshot']['hashes']
                    or checks['policy_history'] != origin['post_plan_history']
                    or checks['reference_hash'] != origin['reference_hash']):
                raise RuntimeError(f'Saved A fixed-reference checks differ from origin: {pair}')
            require(pair / f'{baseline}.jsonl.gz')
            require(pair / f'{baseline}_road.json')
            coverage[pair] = {'checks': checks}

    saved_coverage = _read(source/'exp2/fixed_reference_coverage.json')
    if len(scenarios) >= protocol['fixed_reference']['map_count'] and len(coverage) != saved_coverage['available']:
        raise RuntimeError('Saved A fixed-reference coverage is incomplete')

    for rel in sorted(files):
        target = out / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists() or target.is_symlink():
            if target.resolve() != (source/rel).resolve():
                raise RuntimeError(f'Saved A conflicts with existing data: {target}')
        else:
            target.symlink_to(source/rel)
    for pair, payload in coverage.items():
        save_json(out / pair / 'baseline_reuse.json', payload)
    return len(tasks) * len(scenarios), len(coverage)
