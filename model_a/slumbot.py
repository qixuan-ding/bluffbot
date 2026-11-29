"""Heads-up benchmark client for Slumbot's public API (https://slumbot.com).

Slumbot plays 200 BB heads-up: blinds 50/100, stacks 20,000. Its action string
separates streets with '/', and uses k (check), c (call), f (fold) and bN, where
N is the bettor's total bet on the current street. client_pos 0 means we are the
big blind (our engine's player 0); 1 means small blind/button (player 1).

Our engine counts 2 chips per BB, so Slumbot amounts are divided by 50 and
clamped to the legal range. Opponent hole cards in our engine are placeholders:
only our cards, the board, bets and pot reach our observation, and results come
from Slumbot's reported winnings, never from our engine's showdown.

Model A's main line trains at 100 BB. Slumbot hands are 200 BB deep, so benchmark
the separate configs/players_2_200bb.json policy here, not the 100 BB one.
Untested against the live server from the build machine (no network access there);
run `python -m model_a.slumbot --check` on your Mac first.
"""
import argparse
import json
from pathlib import Path
import time
import urllib.request
import numpy as np
from pokerkit import Card
from .game import PokerGame, options
from .network import policy_probabilities

HOST = 'https://slumbot.com'
SLUMBOT_BB = 100
CHIPS_PER_BB = 2
SCALE = SLUMBOT_BB // CHIPS_PER_BB


def post(path, payload, timeout=30):
    request = urllib.request.Request(HOST + path, json.dumps(payload).encode(),
                                     {'Content-Type': 'application/json'})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        data = json.loads(response.read())
    if 'error_msg' in data:
        raise RuntimeError(f"Slumbot error: {data['error_msg']}")
    return data


def parse_actions(action):
    """'b200c/kb300c/' -> [[('b',200),('c',None)], [('k',None),('b',300),('c',None)], []]."""
    streets = []
    for text in action.split('/'):
        actions, i = [], 0
        while i < len(text):
            kind = text[i]
            if kind in 'kcf':
                actions.append((kind, None))
                i += 1
            elif kind == 'b':
                j = i + 1
                while j < len(text) and text[j].isdigit():
                    j += 1
                actions.append(('b', int(text[i + 1:j])))
                i = j
            else:
                raise ValueError(f'Unknown Slumbot action {kind!r} in {action!r}')
        streets.append(actions)
    return streets


class Mirror:
    """Our engine following one Slumbot hand."""
    def __init__(self, hole_cards, client_pos, seed=0, stacks_bb=200):
        self.player = int(client_pos)
        self.rng = np.random.default_rng(seed)
        self.game = PokerGame(2, int(self.rng.integers(2**63)), (stacks_bb * CHIPS_PER_BB,) * 2)
        state = self.game.state
        ours = list(Card.parse(''.join(hole_cards)))
        old = state.hole_cards[self.player] + state.hole_cards[1 - self.player]
        pool = [c for c in list(state.deck_cards) + old if c not in ours]
        opponent = [pool.pop(int(self.rng.integers(len(pool)))) for _ in range(2)]
        state.hole_cards[self.player][:] = ours
        state.hole_cards[1 - self.player][:] = opponent
        state.deck_cards.clear()
        state.deck_cards.extend(pool)
        self.applied = 0

    def _prime(self, board):
        """Put the burn and known upcoming board cards at the front of the deck."""
        state = self.game.state
        dealt = sum(len(g) for g in state.board_cards)
        upcoming = list(Card.parse(''.join(board[dealt:]))) if len(board) > dealt else []
        if not upcoming:
            return
        opponent = state.hole_cards[1 - self.player]
        deck = [c for c in state.deck_cards if c not in upcoming]
        for k, card in enumerate(opponent):
            if card in upcoming:  # placeholder clashes with the real board: swap it
                opponent[k] = deck.pop()
        state.deck_cards.clear()
        state.deck_cards.extend(self._order(upcoming, dealt, deck))

    @staticmethod
    def _order(upcoming, dealt, deck):
        order, remaining = [], list(upcoming)
        streets = [3, 1, 1]
        position = {0: 0, 3: 1, 4: 2}[dealt]
        for size in streets[position:]:
            if not remaining:
                break
            order.append(deck.pop(0))
            order.extend(remaining[:size])
            remaining = remaining[size:]
        return order + deck

    def apply(self, action, board):
        """Apply Slumbot actions not yet mirrored."""
        flat = [a for street in parse_actions(action) for a in street]
        for kind, amount in flat[self.applied:]:
            self._prime(board)
            state = self.game.state
            mask, amounts = options(state)
            if kind == 'f':
                state.fold()
            elif kind in 'kc':
                state.check_or_call()
            else:
                target = int(round(amount / SCALE))
                low = state.min_completion_betting_or_raising_to_amount
                high = state.max_completion_betting_or_raising_to_amount
                state.complete_bet_or_raise_to(int(min(max(target, low), high)))
            self.game.advance()
            self.applied += 1
        self._prime(board)

    def to_slumbot(self, action):
        state = self.game.state
        mask, amounts = options(state)
        if action == 0:
            return 'f'
        if action == 1:
            return 'k' if not state.checking_or_calling_amount else 'c'
        return f'b{amounts[action] * SCALE}'


def play(policy, hands=100, token=None, seed=0, stacks_bb=200, pause=0.0):
    rng = np.random.default_rng(seed)
    winnings = []
    for hand in range(hands):
        response = post('/api/new_hand', {'token': token} if token else {})
        token = response.get('token', token)
        mirror = Mirror(response['hole_cards'], response['client_pos'], int(rng.integers(2**63)), stacks_bb)
        while 'winnings' not in response:
            mirror.apply(response['action'], response.get('board', []))
            game = mirror.game
            if game.terminal or game.actor != mirror.player:
                raise RuntimeError(f'Lost sync with Slumbot: {response}')
            obs = game.observation()
            action = int(rng.choice(len(obs.mask), p=policy_probabilities(policy, obs)))
            incr = mirror.to_slumbot(action)
            response = post('/api/act', {'token': token, 'incr': incr})
            token = response.get('token', token)
        winnings.append(response['winnings'] / SLUMBOT_BB)
        if pause:
            time.sleep(pause)
    values = np.asarray(winnings)
    return {'opponent': 'slumbot', 'hands': len(values), 'bb_per_100': float(values.mean() * 100),
            'ci95_half_width': float(1.96 * values.std(ddof=1) / np.sqrt(len(values)) * 100) if len(values) > 1 else None,
            'stacks_bb': stacks_bb, 'token': token}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path, nargs='?')
    parser.add_argument('--hands', type=int, default=100)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--check', action='store_true', help='Only start one hand to test connectivity')
    args = parser.parse_args()
    if args.check:
        print(json.dumps(post('/api/new_hand', {}), indent=2))
        return
    from .train import Trainer
    trainer = Trainer.load(args.checkpoint)
    if trainer.config.count != 2:
        raise SystemExit('Slumbot is heads-up only; use a 2-player checkpoint')
    if getattr(trainer.config, 'stacks_bb', 100) != 200:
        print('Warning: Slumbot plays 200 BB; use the players_2_200bb policy for meaningful results.')
    report = play(trainer.policy, args.hands)
    report.pop('token', None)
    report['iteration'] = trainer.iteration
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
