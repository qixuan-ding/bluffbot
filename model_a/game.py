"""Branchable PokerKit adapter; no opponent auto-play and no history truncation."""
from copy import deepcopy
from dataclasses import dataclass
from fractions import Fraction

import numpy as np
from pokerkit import Automation, Deck, NoLimitTexasHoldem
from .history import CARD_INDEX, HISTORY_WIDTH, public_records
from .settlement import push_chips_evenly

NUM_ACTIONS = 9
STATIC_WIDTH = 52 * 2 + 9 * 11 + 9 + 8 + 9 * 10
CANDIDATE_WIDTH = 8

# Action indices: 0 fold, 1 check/call, 2 min-raise, 3 1/3 pot, 4 1/2 pot,
# 5 3/4 pot, 6 pot, 7 3/2 pot, 8 all-in. Network outputs keep all nine slots.
PREFLOP_RAISES = (2, 3, 4, 5, 6, 7, 8)
# Flop, turn and river use a smaller menu: 1/2 pot, pot, all-in. The menu is
# fixed for each information set (street is public), as averaging requires.
POSTFLOP_RAISES = (4, 6, 8)


@dataclass
class Observation:
    static: np.ndarray
    history: np.ndarray
    candidates: np.ndarray
    mask: np.ndarray


def options(state):
    mask = np.zeros(NUM_ACTIONS, dtype=bool)
    amounts = [None] * NUM_ACTIONS
    if not state.status or state.actor_index is None:
        return mask, tuple(amounts)
    mask[0], mask[1] = state.can_fold(), state.can_check_or_call()
    minimum = state.min_completion_betting_or_raising_to_amount
    maximum = state.max_completion_betting_or_raising_to_amount
    if minimum is None or maximum is None:
        return mask, tuple(amounts)
    call = state.checking_or_calling_amount or 0
    base = state.bets[state.actor_index] + call
    pot = state.total_pot_amount + call
    fractions = (Fraction(1, 3), Fraction(1, 2), Fraction(3, 4), Fraction(1), Fraction(3, 2))
    desired = [minimum] + [base + (pot * f.numerator * 2 + f.denominator) // (2 * f.denominator)
                           for f in fractions] + [maximum]
    allowed = PREFLOP_RAISES if not any(state.board_cards) else POSTFLOP_RAISES
    seen = set()
    for action, value in enumerate(desired, 2):
        if action not in allowed:
            continue
        amount = int(max(minimum, min(maximum, value)))
        if amount not in seen and state.can_complete_bet_or_raise_to(amount):
            mask[action], amounts[action] = True, amount
            seen.add(amount)
    return mask, tuple(amounts)


class PokerGame:
    """Canonical engine roles: button=N-1; same layout as the existing simulator."""
    def __init__(self, count=2, seed=0, stacks=None):
        if not isinstance(count, int) or not 2 <= count <= 9:
            raise ValueError('count must be 2–9')
        if stacks is not None and (len(stacks) != count or any(type(s) is not int or s < 1 for s in stacks)):
            raise ValueError('stacks must contain positive integer chips for each player')
        manual = {Automation.HOLE_DEALING, Automation.BOARD_DEALING, Automation.CARD_BURNING,
                  Automation.CHIPS_PUSHING, Automation.CHIPS_PULLING}
        self.state = NoLimitTexasHoldem.create_state(
            tuple(a for a in Automation if a not in manual), False, 0, (1, 2), 2,
            tuple(stacks) if stacks is not None else (200,) * count, count)
        deck = list(Deck.STANDARD)
        rng = np.random.default_rng(seed)
        self.state.deck_cards.clear()
        self.state.deck_cards.extend(deck[int(i)] for i in rng.permutation(52))
        self.advance()

    @property
    def count(self):
        return self.state.player_count

    @property
    def actor(self):
        return self.state.actor_index

    @property
    def terminal(self):
        return not self.state.status

    def clone(self):
        return deepcopy(self)

    def advance(self):
        s = self.state
        while s.status:
            if s.can_burn_card():
                s.burn_card()
            elif s.can_deal_hole():
                s.deal_hole()
            elif s.can_deal_board():
                s.deal_board()
            elif s.can_push_chips():
                push_chips_evenly(s)
            elif s.can_pull_chips():
                s.pull_chips()
            elif s.actor_index is not None:
                return
            else:
                raise RuntimeError('Unhandled PokerKit transition')
        if sum(s.stacks) != sum(s.starting_stacks):
            raise RuntimeError('Chip conservation failed')

    def step(self, action):
        mask, amounts = options(self.state)
        if type(action) not in (int, np.int64, np.int32) or not 0 <= action < NUM_ACTIONS or not mask[action]:
            raise ValueError('Illegal or duplicate action')
        if action == 0:
            self.state.fold()
        elif action == 1:
            self.state.check_or_call()
        else:
            self.state.complete_bet_or_raise_to(amounts[action])
        self.advance()

    def utility(self, player):
        if not self.terminal:
            raise ValueError('Utility requested before terminal')
        return (self.state.stacks[player] - self.state.starting_stacks[player]) / 2

    def observation(self):
        if self.terminal:
            raise ValueError('No decision at terminal')
        s, actor = self.state, self.actor
        mask, amounts = options(s)
        records, folded, committed = public_records(s)
        own, board = np.zeros(52), np.zeros(52)
        for card in s.hole_cards[actor]:
            own[CARD_INDEX[card]] = 1
        for group in s.board_cards:
            for card in group:
                board[CARD_INDEX[card]] = 1
        seats, occupied = np.zeros((9, 11)), np.zeros(9)
        button = self.count - 1
        for player in range(self.count):
            slot = (player - actor) % self.count
            occupied[slot] = 1
            # Ask the engine about each player's raise rights without mutating it.
            rights = not (s.consecutive_short_all_in_amounts
                          and sum(s.consecutive_short_all_in_amounts) < s.completion_betting_or_raising_amount
                          and player in s.acted_player_indices)
            seats[slot] = (s.stacks[player] / 2, s.bets[player] / 2, committed[player] / 2,
                           not folded[player], folded[player], not folded[player] and s.stacks[player] == 0,
                           player == button, player == (button if self.count == 2 else 0),
                           player == (0 if self.count == 2 else 1), float(rights), (player - button) % self.count / 9)
        pots = np.zeros((9, 10))
        for row, pot in zip(pots, s.pots):
            row[0] = pot.amount / 2
            for player in pot.player_indices:
                row[1 + (player - actor) % self.count] = 1
        call = s.checking_or_calling_amount or 0
        table = [len(np.flatnonzero(board)) / 5, s.total_pot_amount / 2, call / 2,
                 (s.min_completion_betting_or_raising_to_amount or 0) / 2,
                 (s.max_completion_betting_or_raising_to_amount or 0) / 2,
                 self.count / 9, np.count_nonzero(~folded) / 9,
                 sum(not folded[i] and s.stacks[i] > 0 for i in range(self.count)) / 9]
        history = np.zeros((max(1, len(records)), HISTORY_WIDTH), dtype=np.float32)
        for row, (player, street, kind, added, raise_to) in zip(history, records):
            row[0] = 1
            row[1 + (player - actor) % self.count] = 1
            row[10 + street] = 1
            row[14 + kind] = 1
            row[-2:] = added / 2, raise_to / 2
        candidates = np.zeros((NUM_ACTIONS, CANDIDATE_WIDTH), dtype=np.float32)
        for action in np.flatnonzero(mask):
            total = amounts[action]
            added = (total - s.bets[actor]) if total is not None else (call if action == 1 else 0)
            candidates[action] = (action == 0, action == 1 and call == 0, action == 1 and call > 0,
                                  action >= 2, (total or 0) / 2, added / 2,
                                  added / max(1, s.total_pot_amount + call), added == s.stacks[actor])
        static = np.concatenate((own, board, seats.ravel(), occupied, table, pots.ravel())).astype(np.float32)
        return Observation(static, history, candidates, mask)
