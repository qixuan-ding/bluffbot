"""Progress page and summary for the one-day Model A diagnostic (model_a/diagnostic.sh).

    python -m model_a.diagnostic model_a/runs/diagnostic            # write progress.html + summary.md once
    python -m model_a.diagnostic model_a/runs/diagnostic --watch    # every 60 s until log says finished
"""
import argparse
import html
import json
from pathlib import Path
import time

CHECKPOINTS = (20, 40, 60, 80, 100)
ABLATIONS = {
    'a_seed3': 'baseline config, seed 3 (seed-noise reference)',
    'b_avg3000': 'average_hands 3000 (10x)',
    'c_avg3000_h128': 'average_hands 3000 + hidden 128',
    'd_trav3000': 'traversals 3000 (only if time allows)',
}
OPPONENTS = ('random', 'call', 'aggressive', 'fold', 'tight', 'mixture')


def read(path):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return None


def lbr_cell(report):
    if not report:
        return '…'
    return f"{report['lbr_bb_per_100']:.0f} ± {report['ci95_half_width']:.0f}"


def bench_cell(report, opponent):
    if not report:
        return '…'
    r = report['scripted'][opponent]
    low, high = r['session_bootstrap_95_interval']
    return f"{r['bb_per_100']:.0f} [{low:.0f}, {high:.0f}]"


def fold_share(report, opponent='tight'):
    if not report:
        return '…'
    counts = report['scripted'][opponent]['action_counts']
    return f"{counts[0] / max(1, sum(counts)):.1%}"


def eval_rows(label, folder):
    lbr_a, lbr_c = read(folder / 'lbr_average.json'), read(folder / 'lbr_current.json')
    bench = read(folder / 'benchmark.json')
    return [label, lbr_cell(lbr_a), lbr_cell(lbr_c)] + [bench_cell(bench, o) for o in OPPONENTS] + \
        [fold_share(bench, 'tight')]


EVAL_HEADER = ['', 'LBR average', 'LBR current'] + [f'vs {o}' for o in OPPONENTS] + ['fold % vs tight']


def tables(root):
    root = Path(root)
    out = []
    rows = [eval_rows(f'iteration {n}', root / 'block1' / f'iteration_{n:05d}') for n in CHECKPOINTS]
    out.append(('Block 1: campaign checkpoints (LBR 5,000 hands/seat, bb/100 ± 95% CI; '
                'benchmark 200 sessions × 50 hands/seat, bb/100 [95% interval])', EVAL_HEADER, rows))
    for n in (20, 100):
        probe = read(root / 'block2' / f'fold_{n:05d}.json')
        if not probe:
            out.append((f'Block 2: fold probe at iteration {n}', ['status'], [['pending']]))
            continue
        for opponent, entries in probe['tables'].items():
            rows = [[e['street'], e['equity'], e['spots'],
                     f"{e['average_fold']:.2f} / {e['average_call']:.2f} / {e['average_raise']:.2f}",
                     f"{e['current_fold']:.2f} / {e['current_call']:.2f} / {e['current_raise']:.2f}",
                     f"{e['uniform_fallback']:.2f}"] for e in entries]
            out.append((f'Block 2: facing a bet, iteration {n}, vs {opponent} '
                        f'(probabilities fold / call / raise; equity vs a random hand)',
                        ['street', 'equity', 'spots', 'average policy', 'current strategy', 'uniform fallback'],
                        rows))
    rows = [eval_rows('campaign seed 2 (iteration 20)', root / 'block1' / 'iteration_00020')]
    for name, description in ABLATIONS.items():
        folder = root / 'block3' / name
        metrics = [json.loads(line) for line in (folder / 'metrics.jsonl').read_text().splitlines()
                   if line.strip()] if (folder / 'metrics.jsonl').exists() else []
        label = f'{name}: {description}'
        if (root / 'block3' / f'{name}.skipped').exists():
            label += ' — skipped (out of time)'
        elif metrics and not (folder / 'eval' / 'benchmark.json').exists():
            label += f' — training {metrics[-1]["iteration"]}/20'
        rows.append(eval_rows(label, folder / 'eval'))
    out.append(('Block 3: 20-iteration ablations from scratch (same scoring as Block 1)', EVAL_HEADER, rows))
    rows = []
    for name in ABLATIONS:
        metrics = [json.loads(line) for line in (root / 'block3' / name / 'metrics.jsonl').read_text().splitlines()
                   if line.strip()] if (root / 'block3' / name / 'metrics.jsonl').exists() else []
        if metrics:
            seconds = sorted(m['seconds'] for m in metrics)
            last = metrics[-1]
            rows.append([name, last['iteration'], f"{seconds[len(seconds) // 2]:.0f}",
                         f"{last['policy_loss']:.3f}", last['average_seen'],
                         last.get('max_traversal_nodes', '')])
    out.append(('Block 3 training', ['run', 'iterations', 'median s/iteration', 'policy loss', 'average_seen',
                                     'max traversal nodes (last)'], rows))
    return out


def markdown(root):
    lines = ['# Model A one-day diagnostic', '']
    for title, header, rows in tables(root):
        lines += [f'## {title}', '', '| ' + ' | '.join(map(str, header)) + ' |',
                  '|' + '---|' * len(header)]
        lines += ['| ' + ' | '.join(map(str, row)) + ' |' for row in rows]
        lines.append('')
    return '\n'.join(lines)


def render(root):
    root = Path(root)
    log = root / 'log.txt'
    lines = log.read_text().splitlines() if log.exists() else []
    finished = any(line.startswith('finished') for line in lines)
    failed = [line for line in lines if 'FAILED' in line or 'Traceback' in line]
    body = ''
    for title, header, rows in tables(root):
        body += f'<h2>{html.escape(title)}</h2><table><tr>' + ''.join(
            f'<th>{html.escape(str(h))}</th>' for h in header) + '</tr>'
        body += ''.join('<tr>' + ''.join(f'<td>{html.escape(str(c))}</td>' for c in row) + '</tr>' for row in rows)
        body += '</table>'
    stages = [line for line in lines if line.startswith(('start', 'stage', 'done', 'finished', 'skip', 'FAILED'))]
    alert = f'<p class="alert">{html.escape("; ".join(failed))}</p>' if failed else ''
    page = f'''<!DOCTYPE html><html><head><meta charset="utf-8"><meta http-equiv="refresh" content="60">
<title>Model A diagnostic</title><style>
body{{font:14px -apple-system,system-ui,sans-serif;max-width:1200px;margin:24px auto;padding:0 16px;color:#111}}
h2{{font-size:15px;margin:22px 0 6px}} table{{border-collapse:collapse;font-size:12.5px}}
td,th{{padding:3px 10px 3px 0;text-align:right;border-bottom:1px solid #eee;white-space:nowrap}}
td:first-child,th:first-child{{text-align:left}} .muted{{color:#6b7280}} .alert{{background:#fee2e2;padding:8px}}
pre{{background:#f3f4f6;padding:8px;font-size:12px;overflow-x:auto}}
</style></head><body>
<h1>Model A one-day diagnostic {'— finished' if finished else ''}</h1>
<p class="muted">Updated {time.strftime('%Y-%m-%d %H:%M:%S')} · reloads every minute</p>{alert}{body}
<h2>Stages</h2><pre>{html.escape(chr(10).join(stages[-30:]))}</pre>
</body></html>'''
    temporary = root / 'progress.html.tmp'
    temporary.write_text(page)
    temporary.replace(root / 'progress.html')
    (root / 'summary.md').write_text(markdown(root) + '\n')
    return finished


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--watch', action='store_true')
    args = parser.parse_args()
    args.root.mkdir(parents=True, exist_ok=True)
    while True:
        finished = render(args.root)
        if not args.watch or finished:
            break
        time.sleep(60)


if __name__ == '__main__':
    main()
