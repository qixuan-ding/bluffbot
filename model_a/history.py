"""Public action history and card indexing for the Deep CFR encoder."""

import numpy as np
from pokerkit import (
    BetCollection,
    BlindOrStraddlePosting,
    BoardDealing,
    CheckingOrCalling,
    CompletionBettingOrRaisingTo,
    Deck,
    Folding,
)


MAX_SEATS = 9
CARD_INDEX = {card: index for index, card in enumerate(Deck.STANDARD)}

# History row:
# present flag | actor one-hot (9) | street one-hot (4) |
# kind one-hot (5) | chips added in BB | raise-to total in BB
HISTORY_KINDS = ("blind", "fold", "check", "call", "raise")
HISTORY_WIDTH = 1 + MAX_SEATS + 4 + len(HISTORY_KINDS) + 2


def public_records(state):
    """Read public operations; never inspect private dealing records."""
    player_count = state.player_count
    street_bets = [0] * player_count
    collected = np.zeros(player_count, dtype=np.float32)
    folded = np.zeros(player_count, dtype=bool)
    records = []
    street = 0
    board_count = 0

    for operation in state.operations:
        if isinstance(operation, BoardDealing):
            board_count += len(operation.cards)
            street = 1 if board_count == 3 else 2 if board_count == 4 else 3
            continue

        if isinstance(operation, BetCollection):
            collected += np.asarray(operation.bets, dtype=np.float32)
            street_bets = [0] * player_count
            continue

        if isinstance(operation, BlindOrStraddlePosting):
            player = operation.player_index
            added = operation.amount
            street_bets[player] += added
            kind = 0
            raise_to = 0

        elif isinstance(operation, Folding):
            player = operation.player_index
            folded[player] = True
            kind, added, raise_to = 1, 0, 0

        elif isinstance(operation, CheckingOrCalling):
            player = operation.player_index
            added = operation.amount
            street_bets[player] += added
            kind = 2 if added == 0 else 3
            raise_to = 0

        elif isinstance(operation, CompletionBettingOrRaisingTo):
            player = operation.player_index
            raise_to = operation.amount
            added = raise_to - street_bets[player]
            street_bets[player] = raise_to
            kind = 4

        else:
            continue

        records.append((player, street, kind, added, raise_to))

    # Collected contributions plus outstanding bets; exclude refunded excess.
    committed = collected + np.asarray(state.bets, dtype=np.float32)

    return records, folded, committed
