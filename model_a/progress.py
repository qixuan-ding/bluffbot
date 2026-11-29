"""Write a self-refreshing HTML progress page for the overnight pilot.

    python -m model_a.progress model_a/runs/overnight            # once
    python -m model_a.progress model_a/runs/overnight --watch    # every 60 s until finished

Open model_a/runs/overnight/progress.html in any browser; it reloads itself every minute.
"""
import argparse
import html
import json
from pathlib import Path
import time

PLAN = [(2, 20), (6, 20)]  # (players, iterations) in run order


def read_jsonl(path):
    if not path.exists():
        return []
    rows = []
    for line in path.read_text().splitlines():
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            pass  # a line being written right now
    return rows


def spark(values, width=320, height=70, color='#2563eb'):
    points = [(i, v) for i, v in enumerate(values) if v is not None]
    if len(points) < 2:
        return '<span class="muted">not enough data yet</span>'
    lo = min(v for _, v in points)
    hi = max(v for _, v in points)
    span = (hi - lo) or 1
    n = max(len(values) - 1, 1)
    xy = ' '.join(f'{6 + i / n * (width - 12):.1f},{height - 8 - (v - lo) / span * (height - 16):.1f}' for i, v in points)
    return (f'<svg width="{width}" height="{height}"><polyline fill="none" stroke="{color}" stroke-width="2" '
            f'points="{xy}"/><text x="4" y="12" class="axis">{hi:.3g}</text>'
            f'<text x="4" y="{height - 1}" class="axis">{lo:.3g}</text></svg>')


def section(root, count, total):
    run = root / f'players_{count}'
    metrics = read_jsonl(run / 'metrics.jsonl')
    done = max((m['iteration'] for m in metrics), default=0)
    seconds = [m['seconds'] for m in metrics]
    per_iteration = sum(seconds) / len(seconds) if seconds else None
    remaining = (total - done) * per_iteration if per_iteration else None
    lbr = []
    for path in sorted(run.glob('lbr_*.json')):
        try:
            report = json.loads(path.read_text())
            lbr.append((int(path.stem.split('_')[1]), report['lbr_bb_per_100'], report.get('ci95_half_width')))
        except (json.JSONDecodeError, KeyError, ValueError):
            pass
    pct = 100 * done / total
    status = 'finished' if done >= total else ('running' if metrics else 'waiting')
    rows = ''.join(f'<tr><td>{i}</td><td>{v:,.0f}</td><td>±{(h or 0):,.0f}</td></tr>' for i, v, h in lbr)
    last = metrics[-1] if metrics else {}
    return f'''
<section>
  <h2>{count} players <span class="badge {status}">{status}</span></h2>
  <div class="bar"><div style="width:{pct:.1f}%"></div></div>
  <p><b>{done} / {total}</b> iterations
     {f" · {per_iteration / 60:.1f} min per iteration" if per_iteration else ""}
     {f" · about {remaining / 3600:.1f} h left for this table size" if remaining and done < total else ""}</p>
  <div class="grid">
    <div><h3>Average-policy loss</h3>{spark([m.get('policy_loss') for m in metrics])}</div>
    <div><h3>Nodes per iteration</h3>{spark([m.get('nodes') for m in metrics], color='#059669')}</div>
    <div><h3>Exploitability (LBR, bb/100; lower is better)</h3>{spark([v for _, v, _ in lbr], color='#dc2626')}
      <table><tr><th>Iteration</th><th>LBR bb/100</th><th>95% CI</th></tr>{rows or '<tr><td colspan=3 class="muted">first check pending</td></tr>'}</table></div>
  </div>
  <p class="muted">Samples seen per seat: {html.escape(str(last.get('advantage_seen', '-')))}
     · averaging samples: {last.get('average_seen', '-')}</p>
</section>'''


def render(root, plan=PLAN, title='Model A overnight pilot'):
    log = root / 'log.txt'
    tail = log.read_text().splitlines()[-8:] if log.exists() else []
    finished = any(line.startswith('finished') for line in tail)
    failed = [line for line in (log.read_text().splitlines() if log.exists() else []) if 'FAILED' in line or 'Traceback' in line]
    body = ''.join(section(root, count, total) for count, total in plan)
    alert = f'<p class="alert">{html.escape("; ".join(failed))}</p>' if failed else ''
    page = f'''<!DOCTYPE html><html><head><meta charset="utf-8"><meta http-equiv="refresh" content="60">
<title>{html.escape(title)}</title><style>
body{{font:15px -apple-system,system-ui,sans-serif;max-width:1000px;margin:24px auto;padding:0 16px;color:#111}}
h1{{margin-bottom:4px}} h2{{margin:0 0 8px}} h3{{font-size:13px;margin:0 0 4px;color:#444}}
section{{border:1px solid #e5e7eb;border-radius:10px;padding:16px;margin:16px 0}}
.bar{{height:14px;background:#e5e7eb;border-radius:7px;overflow:hidden}} .bar div{{height:100%;background:#2563eb}}
.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:16px;margin-top:8px}}
.badge{{font-size:12px;padding:2px 8px;border-radius:10px;background:#e5e7eb}} .running{{background:#dbeafe}} .finished{{background:#d1fae5}}
.muted{{color:#6b7280;font-size:13px}} .axis{{font-size:10px;fill:#9ca3af}} .alert{{background:#fee2e2;padding:8px;border-radius:6px}}
table{{border-collapse:collapse;font-size:13px;margin-top:6px}} td,th{{padding:2px 10px 2px 0;text-align:right}}
pre{{background:#f3f4f6;padding:8px;border-radius:6px;font-size:12px;overflow-x:auto}}
</style></head><body>
<h1>{html.escape(title)} {'— finished' if finished else ''}</h1>
<p class="muted">Updated {time.strftime('%Y-%m-%d %H:%M:%S')} · reloads every minute</p>{alert}{body}
<h3>Latest log lines</h3><pre>{html.escape(chr(10).join(line[:200] for line in tail))}</pre>
</body></html>'''
    temporary = root / 'progress.html.tmp'
    temporary.write_text(page)
    temporary.replace(root / 'progress.html')
    return finished


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--watch', action='store_true')
    parser.add_argument('--plan', nargs='+', help='players:iterations, e.g. 2:100')
    parser.add_argument('--title', default='Model A overnight pilot')
    args = parser.parse_args()
    args.root.mkdir(parents=True, exist_ok=True)
    while True:
        plan = [tuple(int(x) for x in p.split(':')) for p in args.plan] if args.plan else PLAN
        finished = render(args.root, plan, args.title)
        if not args.watch or finished:
            break
        time.sleep(60)


if __name__ == '__main__':
    main()
