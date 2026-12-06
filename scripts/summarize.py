"""Validate a complete experiment matrix and regenerate publication tables/figures."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import statistics
import sys
import tempfile

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

METRICS = ('upright_accuracy', 'c4_accuracy', 'rotation_agreement', 'training_seconds')
LABELS = {'cnn': 'A: CNN', 'cnn_aug': 'B: CNN + C4 augmentation', 'c4': 'C: C4-equivariant CNN'}


def collect(runs_dir, config, methods):
    """Require every expected run; never report a partial matrix as complete."""
    expected_hash = hashlib.sha256(json.dumps(config, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    rows = []
    for method in methods:
        for size in config['sizes']:
            for seed in config['seeds']:
                path = Path(runs_dir) / method / f'n{size}' / f'seed{seed}' / 'metrics.json'
                if not path.is_file():
                    raise ValueError(f'Missing complete run: {path}')
                row = json.loads(path.read_text(encoding='utf-8'))
                if (row.get('method'), row.get('size'), row.get('seed')) != (method, size, seed):
                    raise ValueError(f'Run identity mismatch: {path}')
                if row.get('status') != 'complete' or row.get('epochs_completed') != config['epochs']:
                    raise ValueError(f'Incomplete run: {path}')
                if row.get('config_sha256') != expected_hash:
                    raise ValueError(f'Configuration hash mismatch: {path}')
                if method == 'c4':
                    from rotation_project.c4_environment import verify_dependencies
                    verify_dependencies(row)
                for field in METRICS:
                    value = row.get(field)
                    if not isinstance(value, (float, int)) or not (0 <= value < float('inf')):
                        raise ValueError(f'Invalid metric {field}: {path}')
                    if field != 'training_seconds' and value > 1:
                        raise ValueError(f'Accuracy/agreement outside [0,1]: {path}')
                rows.append(row)
    if len({row['split_sha256'] for row in rows}) != 1:
        raise ValueError('Runs have different data splits')
    for method in methods:
        if len({r['source_sha256'] for r in rows if r['method'] == method}) != 1:
            raise ValueError(f'Runs for {method} mix source versions')
    baselines = {r['source_sha256'] for r in rows if r['method'] in ('cnn', 'cnn_aug')}
    if len(baselines) > 1:
        raise ValueError('A/B baselines use different shared execution code')
    return rows


def validate_current_sources(rows, expected_sources):
    for row in rows:
        if row['source_sha256'] != expected_sources[row['method']]:
            raise ValueError(f'Recorded {row["method"]} source differs from this checkout; use the matching code revision')


def aggregate(rows):
    groups = {}
    for row in rows:
        groups.setdefault((row['method'], row['size']), []).append(row)
    result = []
    for (method, size), members in groups.items():
        if len({r['seed'] for r in members}) != len(members) or len(members) < 2:
            raise ValueError('Need at least two distinct seeds to compute sample standard deviation')
        item = {'method': method, 'size': size, 'n_seeds': len(members), 'parameter_count': members[0]['parameter_count']}
        if len({r['parameter_count'] for r in members}) != 1:
            raise ValueError('Parameter count changed within a group')
        for metric in METRICS[:3]:
            values = [r[metric] for r in members]
            item[metric + '_mean'] = statistics.mean(values)
            item[metric + '_std'] = statistics.stdev(values)
        result.append(item)
    return result


def paired_differences(rows, reference='cnn', comparison='cnn_aug'):
    indexed = {(r['method'], r['size'], r['seed']): r for r in rows}
    differences = []
    for (method, size, seed), row in sorted(indexed.items()):
        if method != comparison:
            continue
        base = indexed.get((reference, size, seed))
        if base is None:
            raise ValueError('Missing matched seed for paired difference')
        differences.append({'comparison': comparison, 'reference': reference, 'size': size, 'seed': seed,
                            'c4_accuracy_delta_pp': 100 * (row['c4_accuracy'] - base['c4_accuracy']),
                            'upright_accuracy_delta_pp': 100 * (row['upright_accuracy'] - base['upright_accuracy'])})
    return differences


def write_csv(path, rows):
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def markdown_table(summary):
    lines = ['| Method | Train images | C4 accuracy | Upright accuracy | Rotation agreement |',
             '|---|---:|---:|---:|---:|']
    for item in summary:
        values = [f'{100*item[m+"_mean"]:.2f} ± {100*item[m+"_std"]:.2f}'
                  for m in ('c4_accuracy', 'upright_accuracy', 'rotation_agreement')]
        lines.append(f'| {LABELS[item["method"]]} | {item["size"]:,} | ' + ' | '.join(values) + ' |')
    return lines


def save_figures(summary, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False, 'savefig.dpi': 180})
    colors = {'cnn': '#27659E', 'cnn_aug': '#D76B24', 'c4': '#27805B'}
    for name, fields in [('accuracy_vs_data', [('c4_accuracy', 'Mean C4 accuracy (%)'), ('upright_accuracy', 'Upright accuracy (%)')]),
                         ('rotation_agreement', [('rotation_agreement', 'All-four rotation agreement (%)')])]:
        fig, axes = plt.subplots(1, len(fields), figsize=(9 if len(fields) == 2 else 7.2, 3.9),
                                 squeeze=False, sharey=True)
        for ax, (field, ylabel) in zip(axes[0], fields):
            for method in LABELS:
                members = sorted((s for s in summary if s['method'] == method), key=lambda s: s['size'])
                if not members:
                    continue
                ax.errorbar([s['size'] for s in members], [100*s[field+'_mean'] for s in members],
                            yerr=[100*s[field+'_std'] for s in members], capsize=3,
                            marker={'cnn': 'o', 'cnn_aug': 's', 'c4': '^'}[method],
                            markersize=5, markerfacecolor='white', markeredgewidth=1.4,
                            color=colors[method], label=LABELS[method], linewidth=1.8)
            ax.set_xscale('log')
            ax.minorticks_off()
            ax.margins(x=0.09)
            sizes = sorted({s['size'] for s in summary})
            ax.set_xticks(sizes, [f'{s:,}' for s in sizes])
            ax.set_xlabel('Training images')
            ax.set_ylabel(ylabel)
            ax.tick_params(axis='y', labelleft=True)
            if field == 'rotation_agreement':
                ax.set_ylim(-3, 104)
            else:
                ax.margins(y=0.15)
            ax.grid(alpha=0.2)
        handles, labels = axes[0][0].get_legend_handles_labels()
        fig.legend(handles, labels, loc='lower center', frameon=False, ncol=len(labels),
                   columnspacing=1.5, fontsize=9)
        fig.suptitle(f'Fashion-MNIST | mean ± sample SD across {summary[0]["n_seeds"]} training seeds', fontsize=11)
        fig.tight_layout(rect=(0, 0.09, 1, 1))
        fig.savefig(output / (name + '.png'))
        fig.savefig(output / (name + '.pdf'))
        plt.close(fig)


def per_run_records(rows):
    columns = ('method','size','seed','parameter_count','best_epoch','best_validation_c4_accuracy',*METRICS,
               'train_seconds','validation_seconds','checkpoint_io_seconds','test_seconds','config_sha256','split_sha256','source_sha256')
    records = []
    for row in rows:
        environment = dict(row['environment'])
        if row['method'] == 'c4':
            environment['c4_dependencies'] = row['c4_dependencies']
        records.append({**{key: row[key] for key in columns},
                        'environment_json': json.dumps(environment, sort_keys=True)})
    return records


def _write_results(config, rows, summary, methods, runs_dir, output, archive):
    write_csv(output / 'per_run.csv', per_run_records(rows))
    write_csv(output / 'summary.csv', summary)
    if 'cnn' in methods and 'cnn_aug' in methods:
        write_csv(output / 'paired_augmentation_differences.csv', paired_differences(rows))
    if 'c4' in methods and 'cnn_aug' in methods:
        write_csv(output / 'paired_equivariance_differences.csv', paired_differences(rows, 'cnn_aug', 'c4'))
    table = ['# Recorded experiment results', '', f'{len(rows)} complete runs; {config["epochs"]} epochs each; seeds {config["seeds"]}.',
             'Values are mean ± sample standard deviation across training seeds. Accuracy/agreement are percentages.', '']
    table += markdown_table(summary)
    table += ['', 'Checkpoints are selected only by mean C4 validation accuracy. No test-time ensemble is used.',
              'Seeds share a fixed data split; standard deviations do not measure split uncertainty.',
              'Timing remains raw per-run audit data with environment metadata; no cross-machine timing aggregate is produced.',
              ('See paired_equivariance_differences.csv for the matched C minus B differences in percentage points.'
               if 'c4' in methods and 'cnn_aug' in methods else
               'Only methods listed above are included in this export.'),
              '', '![Accuracy versus data](accuracy_vs_data.png)', '', '![Rotation agreement](rotation_agreement.png)', '']
    (output / 'README.md').write_text('\n'.join(table), encoding='utf-8')
    save_figures(summary, output)
    if archive:
        for row in rows:
            relative = Path(row['method']) / f'n{row["size"]}' / f'seed{row["seed"]}'
            destination = output / 'runs' / relative
            destination.mkdir(parents=True, exist_ok=True)
            for name in ('metrics.json','history.csv','config.json','best.pt'):
                source = Path(runs_dir) / relative / name
                target = destination / name
                shutil.copy2(source, target)
    manifest = {}
    for path in sorted(output.rglob('*')):
        if path.is_file() and path.name != 'SHA256SUMS.json':
            manifest[path.relative_to(output).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
    (output / 'SHA256SUMS.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')


def publish_results(config, rows, summary, methods, runs_dir, output, archive=False):
    """Publish into a new directory only, without exposing partial exports."""
    output = Path(output)
    if output.exists():
        raise FileExistsError(f'Refusing to replace existing results: {output}; choose a new --output-dir')
    if archive:
        for row in rows:
            relative = Path(row['method']) / f'n{row["size"]}' / f'seed{row["seed"]}'
            for name in ('metrics.json','history.csv','config.json','best.pt'):
                source = Path(runs_dir) / relative / name
                if not source.is_file():
                    raise ValueError(f'Missing archive artifact: {source}')
    output.parent.mkdir(parents=True, exist_ok=True)
    lock = output.with_name('.' + output.name + '.lock')
    try:
        descriptor = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError as exc:
        raise RuntimeError(f'Export locked: {lock}; check for an active export before removing a stale lock') from exc
    os.close(descriptor)
    try:
        if output.exists():
            raise FileExistsError(f'Results already published: {output}')
        with tempfile.TemporaryDirectory(prefix='.summary-', dir=output.parent) as temporary:
            staged = Path(temporary) / 'archive'
            staged.mkdir()
            _write_results(config, rows, summary, methods, runs_dir, staged, archive)
            if output.exists():
                raise FileExistsError(f'Results already published: {output}')
            staged.rename(output)
    finally:
        lock.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs-dir', default='runs')
    parser.add_argument('--config', default='configs/protocol.json')
    parser.add_argument('--methods', nargs='+', choices=list(LABELS), default=['cnn', 'cnn_aug'])
    parser.add_argument('--output-dir', default='results/reproduced')
    parser.add_argument('--archive', action='store_true', help='Copy complete run metadata/logs/best checkpoints into a NEW output directory')
    args = parser.parse_args()
    config = json.loads(Path(args.config).read_text(encoding='utf-8'))
    rows = collect(args.runs_dir, config, args.methods)
    from rotation_project.train import source_hash
    validate_current_sources(rows, {method: source_hash(method) for method in args.methods})
    summary = aggregate(rows)
    publish_results(config, rows, summary, args.methods, args.runs_dir, args.output_dir, args.archive)
    print(f'Validated and summarized {len(rows)} complete runs in {args.output_dir}', flush=True)


if __name__ == '__main__':
    main()
