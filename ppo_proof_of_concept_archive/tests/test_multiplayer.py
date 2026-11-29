"""Multiplayer gate: positions, settlement, all-ins, reopening, and privacy.

Run this module before starting a new 2–9 player training experiment. Known-card
settlements check actual winners and amounts rather than just chip conservation.
"""

from collections import Counter

import numpy as np
import pytest
from pokerkit import Card, CheckingOrCalling, ChipsPushing, Deck

from ppo_poc.actions import Action, action_options
from ppo_poc.env import PokerEnv
from ppo_poc.observations import CARD_INDEX, encode_observation


class FixedDeckPokerEnv(PokerEnv):
    def __init__(self, cards, **kwargs):
        super().__init__(**kwargs)
        self.card_order = list(Card.parse(cards))
        assert len(self.card_order) == len(set(self.card_order))

    def _advance(self):
        if self.decisions == 0 and not any(self.state.hole_cards):
            remainder = [card for card in Deck.STANDARD if card not in self.card_order]
            self.state.deck_cards.clear()
            self.state.deck_cards.extend(self.card_order + remainder)
        super()._advance()


class AllInOpponent:
    def choose_action(self, observation, mask, rng):
        raises = np.flatnonzero(mask[Action.MIN_RAISE:]) + Action.MIN_RAISE
        return int(raises[-1]) if raises.size else Action.CHECK_CALL


class FoldOpponent:
    def choose_action(self, observation, mask, rng):
        return Action.FOLD if mask[Action.FOLD] else Action.CHECK_CALL


class CallOpponent:
    def choose_action(self, observation, mask, rng):
        return Action.CHECK_CALL


class SeatOpponents:
    """Install explicit test opponents in non-learner engine-seat order."""

    def __init__(self, bots):
        self.bots = iter(bots)

    def sample(self, rng):
        return next(self.bots)


def finish(env, choose=lambda mask: Action.CHECK_CALL):
    for _ in range(300):
        result = env.step(int(choose(env.action_masks())))
        observation, reward, done, truncated, info = result
        assert not truncated
        assert env.observation_space.contains(observation)
        assert sum(env.state.stacks) + env.state.total_pot_amount == sum(env.state.starting_stacks)
        if done:
            assert sum(info["final_stacks"]) == sum(env.state.starting_stacks)
            assert env.state.total_pot_amount == 0
            assert reward == (env.state.stacks[env.learner_index]
                              - env.state.starting_stacks[env.learner_index]) / 2
            assert not env.action_masks().any()
            return result
        assert reward == 0
        assert env.state.actor_index == env.learner_index
    pytest.fail("Multiplayer hand did not settle.")


@pytest.mark.parametrize("count", range(2, 10))
def test_every_position_rotates_and_blinds_are_encoded(count):
    env = PokerEnv(player_count=count)
    positions = []
    for hand in range(2 * count):
        observation, info = env.reset(seed=42 if hand == 0 else None)
        learner = env.learner_index
        positions.append(learner)
        assert info["learner_is_button"] == (learner == count - 1)
        assert info["player_count"] == count
        assert len(env.opponents) == count - 1
        assert learner not in env.opponents
        assert observation["seat_mask"].sum() == count
        assert observation["table"][5] == pytest.approx(count / 9)
        for engine_index in range(count):
            slot = (engine_index - learner) % count
            flags = observation["seats"][slot, 6:]
            assert flags.tolist() == [
                float(engine_index == count - 1),
                float(engine_index == (count - 1 if count == 2 else 0)),
                float(engine_index == (0 if count == 2 else 1)),
            ]
        finish(env)
    assert positions == list(reversed(range(count))) * 2


@pytest.mark.parametrize("count", range(2, 10))
def test_exact_preflop_and_postflop_action_order(count):
    env = PokerEnv(player_count=count)
    env.reset(seed=42)
    finish(env)
    actors = [op.player_index for op in env.state.operations if isinstance(op, CheckingOrCalling)]
    expected = ([1, 0] + [0, 1] * 3 if count == 2
                else list(range(2, count)) + [0, 1] + list(range(count)) * 3)
    assert actors == expected


@pytest.mark.parametrize("count", range(2, 10))
@pytest.mark.parametrize("opponent", ["random", "tight", "aggressive", "mixture"])
def test_random_legal_hands_with_every_table_size(count, opponent):
    env = PokerEnv(player_count=count, opponent=opponent)
    rng = np.random.default_rng(27)
    for hand in range(40):
        env.reset(seed=7 if hand == 0 else None)
        selected = dict(env.opponents)
        finish(env, lambda mask: rng.choice(np.flatnonzero(mask)))
        assert env.opponents == selected


@pytest.mark.parametrize("count", range(3, 10))
def test_all_other_private_cards_and_future_deck_are_hidden(count):
    env = PokerEnv(player_count=count)
    before, _ = env.reset(seed=27)
    learner = env.learner_index
    for player in range(count):
        if player == learner:
            continue
        original = list(env.state.hole_cards[player])
        replacement = [env.state.deck_cards.popleft() for _ in range(2)]
        env.state.hole_cards[player][:] = replacement
        env.state.deck_cards.extend(original)
    env.state.deck_cards.reverse()
    after = env._observation()
    for key in before:
        np.testing.assert_array_equal(before[key], after[key])
        assert after[key].dtype == np.float32
    expected = np.zeros(52, dtype=np.float32)
    for card in env.state.hole_cards[learner]:
        expected[CARD_INDEX[card]] = 1
    np.testing.assert_array_equal(expected, after["own_cards"])


@pytest.mark.parametrize("count", range(2, 10))
def test_blind_win_before_first_decision_is_counted_once(count):
    env = PokerEnv(player_count=count, opponent=FoldOpponent())
    env.reset(seed=1, options={"learner_index": 0 if count == 2 else 1})
    assert not env.state.status
    assert env._info()["awaiting_terminal_acknowledgement"]
    result = env.step(Action.CHECK_CALL)
    assert result[1:4] == (0.5, True, False)
    assert result[4]["learner_decisions"] == 0
    assert not result[4]["learner_acted"]
    with pytest.raises(RuntimeError, match="reset"):
        env.step(Action.CHECK_CALL)


@pytest.mark.parametrize("learner", range(3))
def test_side_pot_winners_and_unmatched_return(learner):
    # Seat 0's aces win the 150-chip main pot; seat 1's kings win the
    # 100-chip side pot. Seat 2 receives its unmatched 100 chips back.
    env = FixedDeckPokerEnv(
        "Ac Kc Qc Ad Kd Qd 2h 3c 4d 8h 5s 9s 6s Jh",
        player_count=3, starting_stacks=(50, 100, 200), opponent=AllInOpponent(),
    )
    env.reset(seed=42, options={"learner_index": learner})
    result = finish(env, lambda mask: np.flatnonzero(mask)[-1])
    assert result[4]["final_stacks"] == (150, 100, 100)
    assert result[1] == (100, 0, -100)[learner] / 2
    pushes = [op for op in env.state.operations if isinstance(op, ChipsPushing)]
    assert [sum(op.amounts) for op in pushes] == [150, 100]


@pytest.mark.parametrize("learner", range(4))
def test_three_pots_have_different_eligible_winners(learner):
    env = FixedDeckPokerEnv(
        "Ac Kc Qc Jc Ad Kd Qd Jd 2h 3c 4d 8h 5s 9s 6s Th",
        player_count=4, starting_stacks=(20, 50, 100, 200), opponent=AllInOpponent(),
    )
    env.reset(seed=42, options={"learner_index": learner})
    result = finish(env, lambda mask: np.flatnonzero(mask)[-1])
    assert result[4]["final_stacks"] == (80, 90, 100, 100)
    pushes = [op for op in env.state.operations if isinstance(op, ChipsPushing)]
    assert [sum(op.amounts) for op in pushes] == [80, 90, 100]


def test_folded_strongest_hand_cannot_win_its_contributions():
    class CallThenFold:
        def __init__(self):
            self.calls = 0

        def choose_action(self, observation, mask, rng):
            self.calls += 1
            return Action.CHECK_CALL if self.calls == 1 else Action.FOLD

    class RaiseThenCall:
        def __init__(self):
            self.calls = 0

        def choose_action(self, observation, mask, rng):
            self.calls += 1
            return Action.MIN_RAISE if self.calls == 1 else Action.CHECK_CALL

    env = FixedDeckPokerEnv(
        "Ac Kc Qc Ad Kd Qd 2h 3c 4d 8h 5s 9s 6s Jh", player_count=3,
        opponent_sampler=SeatOpponents([CallThenFold(), RaiseThenCall()]),
    )
    env.reset(seed=42)
    env.step(Action.POT)
    result = finish(env)
    # Button's pot raise is 7; BB's minimum re-raise is 12. SB folds 7,
    # leaving a 31-chip pot won by BB's kings despite the folded aces.
    assert result[4]["final_stacks"] == (193, 219, 188)
    assert result[0]["seats"][1, 4] == 1  # Folded engine seat 0, relative to learner 2.


def test_learner_fold_finishes_other_players_hand():
    env = PokerEnv(player_count=3)
    env.reset(seed=42)
    result = env.step(Action.FOLD)
    assert result[2]
    assert not env.state.status
    assert sum(len(cards) for cards in env.state.board_cards) == 5
    assert result[1] == 0  # Button folded before committing chips.
    assert sum(result[4]["final_stacks"]) == 600


def test_blind_forced_all_in_can_finish_before_any_learner_decision():
    env = FixedDeckPokerEnv(
        "Ac Kc Qc Ad Kd Qd 2h 3c 4d 8h 5s 9s 6s Jh", player_count=3,
        starting_stacks=(1, 200, 200), opponent=AllInOpponent(),
    )
    env.reset(seed=42, options={"learner_index": 0})
    result = env.step(Action.CHECK_CALL)
    assert result[4]["final_stacks"] == (3, 398, 0)
    assert result[1] == 1
    assert result[4]["learner_decisions"] == 0


def test_one_odd_chip_goes_to_first_eligible_seat_after_button():
    env = FixedDeckPokerEnv(
        "2c 3c 4c 2d 3d 4d 5c As Ks Qs 5d Js 5h Ts", player_count=3,
        opponent_sampler=SeatOpponents([FoldOpponent(), CallOpponent()]),
    )
    env.reset(seed=42)
    result = finish(env)
    assert result[4]["final_stacks"] == (199, 201, 200)


@pytest.mark.parametrize("count", range(4, 10))
def test_two_odd_chips_go_to_two_eligible_winners_not_one(count):
    ranks = "23456789T"[:count]
    holes = " ".join([r + "c" for r in ranks] + [r + "d" for r in ranks])
    bots = [CallOpponent() if i in (0, count - 1) else FoldOpponent()
            for i in range(count) if i != 2]
    env = FixedDeckPokerEnv(
        holes + " Jc As Ks Qs Jd Js Jh Ts", player_count=count,
        opponent_sampler=SeatOpponents(bots),
    )
    env.reset(seed=42, options={"learner_index": 2})
    env.step(Action.MIN_RAISE)
    result = finish(env)
    expected = [200] * count
    expected[0], expected[1], expected[2] = 201, 198, 201
    assert result[4]["final_stacks"] == tuple(expected)
    assert list(env.state.payoffs) == [value - 200 for value in expected]
    pushes = [op for op in env.state.operations if isinstance(op, ChipsPushing)]
    expected_push = [0] * count
    expected_push[0], expected_push[2], expected_push[-1] = 5, 5, 4
    assert pushes[-1].amounts == tuple(expected_push)


@pytest.mark.parametrize("count", range(3, 10))
@pytest.mark.parametrize("learner", [0, 2])
def test_unequal_stack_side_pots_at_every_multiplayer_size(count, learner):
    ranks = "AKQJT9876"[:count]
    holes = " ".join([r + "c" for r in ranks] + [r + "d" for r in ranks])
    stacks = tuple(20 * (i + 1) for i in range(count - 1)) + (200,)
    # A paired low board keeps pocket-pair strengths strictly descending.
    env = FixedDeckPokerEnv(
        holes + " 5c 2h 2s 3h 5d 3s 5s 4h", player_count=count,
        starting_stacks=stacks, opponent=AllInOpponent(),
    )
    env.reset(seed=24, options={"learner_index": learner})
    result = finish(env, lambda mask: np.flatnonzero(mask)[-1])
    expected = tuple(20 * (count - i) for i in range(count - 1)) + (200 - 20 * (count - 1),)
    assert result[4]["final_stacks"] == expected
    pushes = [op for op in env.state.operations if isinstance(op, ChipsPushing)]
    assert [sum(op.amounts) for op in pushes] == [20 * n for n in reversed(range(2, count + 1))]


@pytest.mark.parametrize("count", range(4, 10))
@pytest.mark.parametrize("last_short_raise, reopens", [(17, False), (18, True)])
def test_cumulative_short_all_ins_reopen_only_after_a_full_increment(
    count, last_short_raise, reopens, make_betting_state
):
    state = make_betting_state((14, last_short_raise) + (200,) * (count - 2))
    state.complete_bet_or_raise_to(10)  # Seat 2: full raise increment of 8.
    state.check_or_call()             # Seat 3: already acted too.
    for _ in range(count - 4):
        state.fold()
    state.complete_bet_or_raise_to(14)
    state.complete_bet_or_raise_to(last_short_raise)
    assert state.actor_index == 2
    mask, amounts = action_options(state, 2)
    assert bool(mask[Action.MIN_RAISE]) == reopens
    if reopens:
        assert amounts[Action.MIN_RAISE] == 26
    state.check_or_call()
    assert state.actor_index == 3  # Folded and all-in seats were skipped.
    mask, _ = action_options(state, 3)
    assert bool(mask[Action.MIN_RAISE]) == reopens


@pytest.mark.parametrize("count", range(3, 10))
def test_unacted_big_blind_keeps_raising_rights_after_short_all_in(count, make_betting_state):
    stacks = (200, 200, 3) + (200,) * (count - 3)
    state = make_betting_state(stacks)
    state.complete_bet_or_raise_to(3)  # UTG is short of a full raise to 4.
    for _ in range(count - 2):
        state.check_or_call()
    assert state.actor_index == 1
    mask, amounts = action_options(state, 1)
    assert mask[Action.MIN_RAISE]
    assert amounts[Action.MIN_RAISE] == 5


def test_table_sizes_are_fixed_within_sessions_and_balanced_between_sessions():
    def trace():
        env = PokerEnv(player_counts=range(2, 10), session_hands=3)
        counts, seats = [], {n: [] for n in range(2, 10)}
        for hand in range(72):
            env.reset(seed=4 if hand == 0 else None)
            counts.append(env.player_count)
            seats[env.player_count].append(env.learner_index)
            finish(env)
        return counts, seats

    counts, seats = trace()
    assert (counts, seats) == trace()
    for start in range(0, 72, 3):
        assert len(set(counts[start:start+3])) == 1
    for start in range(0, 72, 24):
        assert Counter(counts[start:start+24]) == Counter({n: 3 for n in range(2, 10)})
    for count, indices in seats.items():
        assert indices[:count] == list(reversed(range(count)))


@pytest.mark.parametrize("counts", [[], [1], [10], [2, 2]])
def test_invalid_table_sizes_are_rejected(counts):
    with pytest.raises(ValueError, match="player counts"):
        PokerEnv(player_counts=counts)
