"""Integer-chip settlement for one-board, high-only Hold'em."""

from dataclasses import replace


def push_chips_evenly(state):
    """Let PokerKit resolve eligibility, then distribute tied-pot leftovers.

    PokerKit 0.7.7 gives the whole remainder to the first tied winner. For a
    three-way tie with two leftover chips, this wrapper gives one to each of
    the first two eligible seats instead. Canonical seat 0 is clockwise after
    the button. CHIPS_PULLING must be manual so credits can be corrected before
    the pending payout enters stacks and payoffs. Pot totals stay unchanged.
    """
    pots = tuple(state.pots)
    hands = tuple(state.get_up_hands(0, 0))
    operation = state.push_chips()
    if operation.hand_type_index is None:
        return operation
    eligible = [i for i in pots[operation.pot_index].player_indices if hands[i] is not None]
    best = max(hands[i] for i in eligible)
    winners = [i for i in eligible if hands[i] == best]
    quotient, remainder = divmod(sum(operation.amounts), len(winners))
    amounts = [0] * state.player_count
    for order, i in enumerate(winners):
        amounts[i] = quotient + int(order < remainder)
    if tuple(amounts) != operation.amounts:
        for i, amount in enumerate(amounts):
            state.bets[i] += amount - operation.amounts[i]
        corrected = replace(operation, amounts=tuple(amounts))
        assert state.operations[-1] is operation
        state.operations[-1] = corrected
        return corrected
    return operation
