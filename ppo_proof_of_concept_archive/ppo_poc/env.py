import gymnasium as gym
import numpy as np
from pokerkit import Automation, Deck, NoLimitTexasHoldem

from .actions import Action, NUM_ACTIONS, action_options
from .observations import encode_observation, observation_space
from .opponents import OPPONENT_NAMES, make_opponent
from .settlement import push_chips_evenly


def validate_player_counts(player_counts):
    counts = tuple(player_counts)
    if not counts or len(set(counts)) != len(counts) or not all(
        isinstance(n, int) and 2 <= n <= 9 for n in counts
    ):
        raise ValueError("Choose distinct integer player counts from 2 through 9.")
    return counts


class PokerEnv(gym.Env):
    """One 2–9 player hand per episode, with one learning seat.

    If the opponent folds before the learner acts, reset exposes a forced
    CHECK_CALL acknowledgement. Its step returns the terminal reward without
    executing a poker action; info['learner_acted'] is False for that step.
    """

    STARTING_STACK = 200
    BIG_BLIND = 2

    CARD_IDS = {
        card: i + 1
        for i, card in enumerate(Deck.STANDARD)
    }

    def __init__(self, opponent="check_call", *, opponent_sampler=None,
                 player_count=2, player_counts=None, session_hands=90,
                 starting_stacks=None):
        # Calls initialization from the HeadsUp Env
        # Enumeraters actions and creates observation space, actions.py and observations.py
        super().__init__()

        counts = validate_player_counts((player_count,) if player_counts is None else player_counts)
        if not isinstance(session_hands, int) or session_hands < 1:
            raise ValueError("session_hands must be a positive integer.")
        self.player_counts = counts
        self.player_count = counts[0]
        self.session_hands = session_hands
        self._starting_stacks = None if starting_stacks is None else tuple(starting_stacks)
        if self._starting_stacks is not None and (
            len(counts) != 1 or len(self._starting_stacks) != counts[0]
            or not all(isinstance(x, int) and x > 0 for x in self._starting_stacks)
        ):
            raise ValueError("Custom stacks need one positive integer per fixed-table seat.")
        self._table_rng = None
        self._table_schedule = []
        self._session_remaining = 0
        self._position_counts = {n: 0 for n in counts}
        self.opponents = {}

        self.action_space = gym.spaces.Discrete(NUM_ACTIONS)

        self.observation_space = observation_space()

        self.state = None
        self.hand_count = 0
        self.learner_index = 1
        self.decisions = 0
        self._opponent_pool = (
            tuple(make_opponent(name) for name in OPPONENT_NAMES)
            if isinstance(opponent, str) and opponent == "mixture"
            else (make_opponent(opponent) if isinstance(opponent, str) else opponent,)
        )
        if not all(
            callable(getattr(bot, "choose_action", None))
            for bot in self._opponent_pool
        ):
            raise TypeError("An opponent must provide choose_action(observation, mask, rng).")
        self.opponent = self._opponent_pool[0]
        # A self-play population may grow between hands; the sampled bot is fixed
        # for the whole hand, even when a new checkpoint is added mid-hand.
        if opponent_sampler is not None and not callable(getattr(opponent_sampler, "sample", None)):
            raise TypeError("opponent_sampler must provide sample(rng).")
        self._opponent_sampler = opponent_sampler
        self._opponent_rng = None
        self._pending_terminal = False

    def reset(self, *, seed=None, options=None):
        # Starts a fresh hand and stops at the first decision
        super().reset(seed=seed)

        # Keep opponent draws separate so action choices do not change future decks.
        if seed is not None or self._opponent_rng is None:
            self._opponent_rng = np.random.default_rng(
                np.random.SeedSequence([self.np_random_seed, 1])
            )
            self._table_rng = np.random.default_rng(
                np.random.SeedSequence([self.np_random_seed, 2])
            )
            self._table_schedule = []
            self._session_remaining = 0
            self._position_counts = {n: 0 for n in self.player_counts}
        self._pending_terminal = False

        if seed is not None:
            self.hand_count = 0

        # index 0 = big blind, 1 = button / small blind
        # Multiplayer uses canonical SB=0, BB=1, button=last. Rotating the
        # learner through this layout rotates the button relative to the learner.
        if self._session_remaining == 0:
            if not self._table_schedule:
                self._table_schedule = list(self._table_rng.permutation(self.player_counts))
            self.player_count = int(self._table_schedule.pop())
            self._session_remaining = self.session_hands
        self._session_remaining -= 1
        self.learner_index = self.player_count - 1 - (
            self._position_counts[self.player_count] % self.player_count
        )
        if options and "learner_index" in options:
            index = options["learner_index"]
            if not isinstance(index, int) or not 0 <= index < self.player_count:
                raise ValueError("learner_index must identify an occupied seat.")
            self.learner_index = index
        self._position_counts[self.player_count] += 1
        self.hand_count += 1
        self.decisions = 0
        self.opponents = {}
        for i in range(self.player_count):
            if i == self.learner_index:
                continue
            if self._opponent_sampler is None:
                bot = self._opponent_pool[int(self._opponent_rng.integers(len(self._opponent_pool)))]
            else:
                bot = self._opponent_sampler.sample(self._opponent_rng)
            self.opponents[i] = bot
        # Keep the original singular attribute for heads-up callers.
        self.opponent = next(iter(self.opponents.values()))

        # Blinds, bet collection, showdown handling, and payouts are automated
        # Dealing cards (and burning) are not
        # Payout pushes/pulls now run below to split multiway odd chips evenly.
        automations = tuple(
            automation
            for automation in Automation
            if automation not in (
                Automation.HOLE_DEALING,
                Automation.BOARD_DEALING,
                Automation.CARD_BURNING,
                Automation.CHIPS_PUSHING,
                Automation.CHIPS_PULLING,
            )
        )

        # Creating the game state
        self.state = NoLimitTexasHoldem.create_state(
            automations,
            False,  # Ante trimming; irrelevant with no antes.
            0,      # No antes.
            (1, 2), # Heads-up mapping: BB=0, SB=1.
            # For 3–9 players, the same input maps to SB=0 and BB=1.
            self.BIG_BLIND,
            self._starting_stacks or (self.STARTING_STACK,) * self.player_count,
            self.player_count,      # Two players for the compatibility wrapper.
        )

        # Shuffling, then replacing PokerKit's generated deck with shuffled
        deck = list(Deck.STANDARD)
        order = self.np_random.permutation(len(deck))

        self.state.deck_cards.clear()
        self.state.deck_cards.extend(
            deck[int(i)] for i in order
        )

        self._advance()

        # Gym reset cannot return a terminal reward. Expose one forced
        # acknowledgement transition for a hand ended before any learner action.
        # It settles the episode without executing or counting a poker decision.
        self._pending_terminal = not self.state.status

        return self._observation(), self._info()

    def action_masks(self):
        # Determines which actions are currently legal
        mask, _ = action_options(self.state, self.learner_index)
        if self._pending_terminal:
            mask[Action.CHECK_CALL] = True
        return mask

    def step(self, action):
        # The agent executes an action, then returns an observation
        # RETURNS: reward function (0 until the end),
        #          if program terminated, if program truncated (false after successful step),
        #          info, which contains inspection and logging

        if self.state is None or (not self.state.status and not self._pending_terminal):
            raise RuntimeError(
                "Call reset() before starting a new hand."
            )

        if not self.action_space.contains(action):
            raise ValueError(f"Unknown action: {action}")

        action = int(action)
        mask = self.action_masks()
        _, amounts = action_options(self.state, self.learner_index)

        if not mask[action]:
            raise ValueError(f"Illegal or duplicate action: {action}")

        if self._pending_terminal:
            self._pending_terminal = False
            return self._step_result(learner_acted=False)

        if action == Action.FOLD:
            self.state.fold()

        elif action == Action.CHECK_CALL:
            self.state.check_or_call()

        elif action == Action.MIN_RAISE:
            # No amount means the minimum legal bet/raise.
            # The shared action mapping now supplies that minimum explicitly.
            self.state.complete_bet_or_raise_to(amounts[action])

        else:
            self.state.complete_bet_or_raise_to(amounts[action])

        self.decisions += 1
        self._advance()

        return self._step_result(learner_acted=True)

    def _step_result(self, learner_acted):

        terminated = not self.state.status
        reward = 0.0

        if terminated:
            expected_total = sum(self.state.starting_stacks)

            if sum(self.state.stacks) != expected_total:
                raise RuntimeError(
                    "Chips were not conserved."
                )

            reward = (
                self.state.stacks[self.learner_index]
                - self.state.starting_stacks[self.learner_index]
            ) / self.BIG_BLIND

        info = self._info()
        info["learner_acted"] = learner_acted
        return (
            self._observation(),
            reward,
            terminated,
            False,  # No time-limit truncation.
            info,
        )

    def _advance(self):
        # Burn card or deal card until next learning step

        state = self.state

        while state.status:
            if state.can_burn_card():
                state.burn_card()

            elif state.can_deal_hole():
                state.deal_hole()

            elif state.can_deal_board():
                state.deal_board()

            elif state.can_push_chips():
                push_chips_evenly(state)

            elif state.can_pull_chips():
                state.pull_chips()

            elif state.actor_index == self.learner_index:
                return

            elif state.actor_index is not None:
                # Temporary opponent: always check or call.
                # The default still checks/calls; configured bots use the same menu.
                actor = state.actor_index
                mask, amounts = action_options(state, actor)
                observation = encode_observation(state, actor, self.BIG_BLIND)
                action = self.opponents[actor].choose_action(
                    observation, mask.copy(), self._opponent_rng
                )
                if not self.action_space.contains(action) or not mask[int(action)]:
                    raise ValueError(
                        f"Opponent selected an illegal or duplicate action: {action}"
                    )
                action = int(action)
                if action == Action.FOLD:
                    state.fold()
                elif action == Action.CHECK_CALL:
                    state.check_or_call()
                else:
                    state.complete_bet_or_raise_to(amounts[action])

            else:
                raise RuntimeError(
                    "Unhandled PokerKit operation."
                )

    def _observation(self):

        observation = encode_observation(
            self.state, self.learner_index, self.BIG_BLIND
        )
        observation["legal_actions"][:] = self.action_masks()
        return observation

    def _info(self):
        # Misc training info

        _, amounts = action_options(self.state, self.learner_index)
        info = {
            "learner_index": self.learner_index,
            "learner_is_button": self.learner_index == self.state.player_count - 1,
            "player_count": self.state.player_count,
            "position_from_button": (self.learner_index + 1) % self.state.player_count,
            "learner_decisions": self.decisions,
            "action_raise_to": amounts,
            "opponent": (getattr(self.opponent, "name", type(self.opponent).__name__)
                         if self.state.player_count == 2 else "multiway_table"),
            "opponent_checkpoint": getattr(self.opponent, "checkpoint", None),
            "opponents": tuple(getattr(bot, "name", type(bot).__name__)
                               for bot in self.opponents.values()),
            "opponent_checkpoints": tuple(getattr(bot, "checkpoint", None)
                                          for bot in self.opponents.values()),
            "awaiting_terminal_acknowledgement": self._pending_terminal,
        }

        if not self.state.status:
            info["final_stacks"] = tuple(
                self.state.stacks
            )

            info["profit_bb"] = (
                self.state.stacks[self.learner_index]
                - self.state.starting_stacks[self.learner_index]
            ) / self.BIG_BLIND

        return info


class HeadsUpEnv(PokerEnv):
    """Backward-compatible two-player environment; use PokerEnv for 2–9."""

    def __init__(self, opponent="check_call", *, opponent_sampler=None):
        super().__init__(opponent, opponent_sampler=opponent_sampler, player_count=2)
