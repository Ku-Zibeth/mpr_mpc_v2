"""Screen a fixed weight grid, then compare one locked joint objective to Physical MPPI."""
from pathlib import Path
import argparse
import fcntl
import json
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import evaluate_model_suite  # loads the repository runtime imports
import numpy as np
import torch

from Experiments.common.io import atomic_csv, read_steps, save_json, sha
from Experiments.exp3.diagnosis.analyze import datasets, ranking
from Experiments.exp3.evaluation.collect import full_episode
from Experiments.exp3.evaluation.engine import Runner
from Experiments.exp3.evaluation.paired import paired_origin
from Experiments.exp3.evaluation.summary import FIELDS, paired
from Experiments.exp3.mechanism_followup.analysis import interval, measured
from Experiments.exp3.mechanism_followup.run import METHODS, capture
from Experiments.exp3_weight_search.objective import relative_score

SOURCE = ROOT / 'logs/exp3/cross_space_20261130'
INPUTS = {'physical': 'i0_physical_scores', 'reward': 'i0_wm_prefix_reward',
          'q': 'i0_wm_discounted_terminal_q'}
P0 = METHODS['P0']
GRID = {
    'R025': (.25, 0.), 'R1': (1., 0.), 'R3': (3., 0.),
    'Q025': (0., .25), 'RQ025': (.25, .0625), 'RQ1': (1., .25),
    'RQ3': (3., .75), 'RQ1_equal': (1., 1.),
}
LOCAL_FIELDS = ('lateral_error_rms', 'heading_error_rms', 'lateral_jerk_rms',
                'mean_geometry_risk', 'unsafe_exposure', 'body_clearance',
                'actor_clearance', 'obstacle_clearance', 'discounted_return', 'cost',
                'crash', 'out_of_road', 'planning_p95')
DIRECTIONS = {'lateral_error_rms': -1, 'mean_geometry_risk': -1, 'discounted_return': 1}
BOOTSTRAP = dict(bootstrap_samples=5000, bootstrap_seed=20261202, permutation_samples=5000)


def load(path):
    return json.loads(path.read_text())


def register(out, development):
    path = out / 'protocol.json'
    files = [Path(__file__), Path(__file__).with_name('objective.py'), ROOT/'planning/local_mppi.py',
             ROOT/'wm_elite_mppi/scoring.py', ROOT/'Experiments/exp3/evaluation/engine.py',
             ROOT/'Experiments/exp3/evaluation/paired.py', ROOT/'profiles/selected.yaml']
    identity = {str(p.relative_to(ROOT)): sha(p) for p in files}
    identity['models/wm200k_rl300k.pt'] = sha(ROOT/'models/wm200k_rl300k.pt')
    if path.exists():
        config = load(path)
        if config['sha256'] != identity:
            raise RuntimeError('Code, profile or checkpoint changed. Use a new output directory.')
        return config
    scales = {}
    for name, key in INPUTS.items():
        scales[name + '_scale'] = max(.01, float(np.median([
            np.std(data[key]) for _, data, _ in development])))
    methods = {name: {'joint_objective': dict(scales, reward_weight=r, q_weight=q)}
               for name, (r, q) in GRID.items()}
    dev = load(SOURCE/'manifest.json')['splits']['development']
    holdout = np.random.default_rng(20261202).choice(
        np.arange(8_100_000, 8_200_000), size=24, replace=False).tolist()
    config = dict(sha256=identity, git_head=subprocess.check_output(
        ['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
        development_scenes=dev, confirmation_scenes=holdout, methods=methods,
        local_development_rule='One earliest labelled risk origin per development map',
        offline_selection='Rank by realized 5-step gain, then near-pair accuracy; best reward-only and best reward-plus-Q go to fixed-reference trials.',
        lock_rule='Prefer candidates with at least one favorable local primary mean, no added observed collision/offroad; rank by number of favorable primary means, then 1s reward and physical-near ranking. A candidate failing this screen is not promoted.',
        evidence_rule='On fresh maps, positive strict success difference, no added mean crash/offroad, and a favorable primary fixed-reference mean. All effects and uncertainty reported; no retuning on the fresh data.',
        fixed_window=10, local_primary=list(DIRECTIONS), offline_near_physical_gap=.0021619831095449626,
        tie_epsilon=1e-4, **BOOTSTRAP)
    save_json(path, config)
    return config


def offline(out, data, config):
    rows = []
    for labels, values, _ in data:
        physical, reward, q = [torch.as_tensor(values[key], dtype=torch.float64) for key in INPUTS.values()]
        anchor = int(physical.argmax())
        combined = [
            torch.cat((torch.as_tensor(values[key].reshape(-1)[:1], dtype=torch.float64), v))
            for key, v in zip(('final_physical_score', 'baseline_wm_prefix_reward',
                               'baseline_wm_discounted_terminal_q'), (physical, reward, q))
        ]
        branches = {x['candidate']: x for x in labels['results'] if x['label'] == 'sequence_feedback'}
        truth = np.array([next(x['discounted_return'] for x in branches[i]['measured_windows']
                               if x['window'] == 5) for i in range(1, 9)])
        physical_array = physical.numpy()
        beta = float(values['physical_beta'])
        i, j = np.triu_indices(8, 1)
        use = (np.abs(beta*(physical_array[i] - physical_array[j])) <= config['offline_near_physical_gap'])
        use &= np.abs(truth[i] - truth[j]) > config['tie_epsilon']
        for name, options in {'P0': P0, **config['methods']}.items():
            score = physical_array
            if name != 'P0':
                score = relative_score(*combined, options['joint_objective'])[0][1:].numpy()
            metric = ranking(score, truth)
            sign = np.sign(score[i][use] - score[j][use])
            correct = np.where(sign == 0, .5, sign == np.sign(truth[i][use] - truth[j][use]))
            rows.append(dict(scenario=labels['scene'], step=labels['step'], method=name,
                gain=float(metric['selected_actual_return'] - truth[anchor]),
                near_accuracy=float(correct.mean()) if len(correct) else None,
                all_accuracy=metric['pair_accuracy'], regret=metric['top1_regret']))
    atomic_csv(out/'offline_origins.csv', rows)
    summary = {}
    for name in ['P0', *config['methods']]:
        selected = [r for r in rows if r['method'] == name]
        summary[name] = {field: interval(selected, field, config)
                         for field in ('gain', 'near_accuracy', 'all_accuracy', 'regret')}
    eligible = sorted(
        (name for name, w in GRID.items() if w[0] > 0),
        key=lambda k: (summary[k]['gain']['mean'], summary[k]['near_accuracy']['mean']), reverse=True)
    # Compare one reward-only option and one with Q, using matched true returns.
    shortlist = [next(k for k in eligible if GRID[k][1] == 0),
                 next(k for k in eligible if GRID[k][1] > 0)]
    save_json(out/'offline_screen.json', dict(summary=summary, shortlist=shortlist,
        anchor='Cached SAC baseline anchors scores; actual gain measured versus physical Top-1 in the same Top-8.'))
    return shortlist, summary


def local_summary(out, split, config):
    rows = []
    for marker in sorted((out/'paired'/split).glob('*/*/results.json')):
        pair = load(marker)
        traces = {b['method']: read_steps(out/b['raw_path'])[:config['fixed_window']]
                  for b in pair['branches']}
        if not pair['initial_state_reference_rng_verified'] or not all(
                row['action_mapping_verified'] for trace in traces.values() for row in trace):
            raise RuntimeError(f'Unmatched reference or action execution: {marker}')
        for name, trace in traces.items():
            if name == 'P0':
                continue
            base = traces['P0']
            common = min(len(trace), len(base))
            a, b = measured(trace[:common]), measured(base[:common])
            own_a, own_b = measured(trace), measured(base)
            row = dict(scenario=pair['scenario'], origin_step=pair['origin_step'], method=name,
                       first_action_changed=trace[0]['applied_action'] != base[0]['applied_action'],
                       common_steps=common)
            for field in LOCAL_FIELDS:
                x, y = (own_a[field], own_b[field]) if field in ('discounted_return', 'cost', 'crash', 'out_of_road') else (a[field], b[field])
                row[field] = x-y if x is not None and y is not None else None
            rows.append(row)
    atomic_csv(out/f'{split}_fixed_reference_pairs.csv', rows)
    stats = {}
    for name in sorted({r['method'] for r in rows}):
        group = [r for r in rows if r['method'] == name]
        stats[name] = {field: interval(group, field, config) for field in LOCAL_FIELDS}
        stats[name]['changed_first_actions'] = sum(r['first_action_changed'] for r in group)
    save_json(out/f'{split}_fixed_reference.json', stats)
    return stats


def develop(out, data, config, shortlist, offline_stats):
    first = {}
    for labels, _, origin in sorted(data, key=lambda x: (x[0]['scene'], x[0]['step'])):
        first.setdefault(labels['scene'], (labels['step'], origin))
    scenes = list(first)
    methods = {'P0': P0, **{name: config['methods'][name] for name in shortlist}}
    runner = Runner(out, config['development_scenes'], P0)
    try:
        for index, scene in enumerate(scenes, 1):
            step, origin = first[scene]
            marker = out/'paired/development'/str(scene)/str(step)/'results.json'
            if not marker.exists():
                state = torch.load(origin/'origin_state.pt', map_location='cpu', weights_only=False)
                runner.replay_with_policy(state)
                paired_origin(runner, origin, marker.parent, config, methods, mode='fixed')
            print('DEVELOPMENT', index, '/', len(scenes), scene, flush=True)
            stats = local_summary(out, 'development', config)
    finally:
        runner.close()
    eligible = []
    for name in shortlist:
        stats_method = stats[name]
        positive = sum(stats_method[f]['mean'] * d > 0 for f, d in DIRECTIONS.items())
        if positive and stats_method['crash']['mean'] <= 0 and stats_method['out_of_road']['mean'] <= 0:
            eligible.append((positive, stats_method['discounted_return']['mean'],
                             offline_stats[name]['near_accuracy']['mean'], name))
    selected = max(eligible)[-1] if eligible else None
    save_json(out/'locked_weight.json', dict(method=selected, options=methods.get(selected),
        rule=config['lock_rule'], development_maps=scenes, locked_before_confirmation=True))
    return selected


def episode_summary(out, config, chosen):
    rows = []
    for method in ['P0', chosen]:
        for file in sorted((out/'closed'/method).glob('*/episode.json')):
            row = load(file)
            if row['technical_cutoff']:
                raise RuntimeError('Truncated diagnostic episode in confirmation')
            rows.append(dict(row, method=method))
    if not rows:
        return None
    atomic_csv(out/'closed_episodes.csv', rows)
    stats = {}
    for method in ['P0', chosen]:
        subset = [r for r in rows if r['method'] == method]
        stats[method] = dict(episodes=len(subset))
        for field in FIELDS:
            values = [r[field] for r in subset if r.get(field) is not None]
            stats[method][field] = float(np.mean(values)) if values else None
    comparisons = paired(rows, samples=config['bootstrap_samples'], seed=config['bootstrap_seed'])
    save_json(out/'closed_statistics.json', dict(means=stats, paired=comparisons,
        planned_maps=len(config['confirmation_scenes'])))
    return stats, comparisons


def confirm(out, config, chosen):
    scenes = config['confirmation_scenes']
    method = config['methods'][chosen]
    methods = {'P0': P0, chosen: method}
    runner = Runner(out, scenes, P0)
    try:
        for index, scene in enumerate(scenes, 1):
            for name, options in methods.items():
                runner.options = options
                full_episode(runner, scene, out/'closed'/name/str(scene), config)
            episode_summary(out, config, chosen)
            runner.options = P0
            entry = capture(runner, scene, out/'sources/confirmation'/str(scene))
            if entry['available']:
                origin = out/entry['path']
                step = entry['step']
                destination = out/'paired/confirmation'/str(scene)/str(step)
                if not (destination/'results.json').exists():
                    state = torch.load(origin/'origin_state.pt', map_location='cpu', weights_only=False)
                    runner.replay_with_policy(state)
                    paired_origin(runner, origin, destination, config, methods, mode='fixed')
            local_summary(out, 'confirmation', config)
            save_json(out/'status.json', dict(stage='confirmation', completed=index,
                total=len(scenes), locked_method=chosen))
    finally:
        runner.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--stage', choices=['offline', 'develop', 'all'], default='all')
    args = parser.parse_args()
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    lock = (out/'.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    data = list(datasets(SOURCE, 'development'))
    config = register(out, data)
    shortlist, stats = offline(out, data, config)
    print('OFFLINE SHORTLIST', shortlist, flush=True)
    if args.stage == 'offline':
        return
    save_json(out/'status.json', dict(stage='development'))
    target = out/'locked_weight.json'
    selected = load(target)['method'] if target.exists() else develop(out, data, config, shortlist, stats)
    if args.stage == 'develop':
        return
    if selected is None:
        save_json(out/'status.json', dict(stage='complete', result='no_weight_passed_development'))
        return
    confirm(out, config, selected)
    save_json(out/'status.json', dict(stage='complete', result='confirmation_complete', locked_method=selected))


if __name__ == '__main__':
    main()
