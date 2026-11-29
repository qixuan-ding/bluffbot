"""Step 3 benchmark suite for one checkpoint: scripted bots, LBR, and Slumbot (heads-up).

    python -m model_a.benchmark runs/model_a/players_2/iteration_00010.pt --output runs/model_a/bench_2.json
    python -m model_a.benchmark CKPT --output OUT --slumbot-hands 500   # heads-up only, needs internet
"""
import argparse
import json
from pathlib import Path
from .evaluate import OPPONENTS, evaluate
from .lbr import lbr_match
from .train import Trainer


def run(trainer, sessions=20, hands_per_seat=10, lbr_hands_per_seat=50, lbr_samples=100, slumbot_hands=0):
    report = {'count': trainer.config.count, 'stacks_bb': getattr(trainer.config, 'stacks_bb', 100),
              'iteration': trainer.iteration, 'scripted': {}}
    for opponent in OPPONENTS:
        report['scripted'][opponent] = evaluate(trainer, sessions, hands_per_seat, opponent=opponent)
    if lbr_hands_per_seat:
        report['lbr'] = lbr_match(trainer.policy, trainer.config.count, lbr_hands_per_seat, samples=lbr_samples,
                                  stacks_bb=getattr(trainer.config, 'stacks_bb', 100))
    if slumbot_hands:
        if trainer.config.count != 2:
            raise ValueError('Slumbot is heads-up only')
        from .slumbot import play
        if getattr(trainer.config, 'stacks_bb', 100) != 200:
            print('Warning: Slumbot plays 200 BB; this policy was trained at a different depth.')
        result = play(trainer.policy, slumbot_hands)
        result.pop('token', None)
        report['slumbot'] = result
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('--sessions', type=int, default=20)
    parser.add_argument('--hands-per-seat', type=int, default=10)
    parser.add_argument('--lbr-hands-per-seat', type=int, default=50)
    parser.add_argument('--lbr-samples', type=int, default=100)
    parser.add_argument('--slumbot-hands', type=int, default=0)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    report = run(Trainer.load(args.checkpoint), args.sessions, args.hands_per_seat,
                 args.lbr_hands_per_seat, args.lbr_samples, args.slumbot_hands)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({k: v for k, v in report.items() if k != 'scripted'}, indent=2))
    for name, result in report['scripted'].items():
        print(f"{name:>10}: {result['bb_per_100']:9.1f} bb/100  95% {result['session_bootstrap_95_interval']}")


if __name__ == '__main__':
    main()
