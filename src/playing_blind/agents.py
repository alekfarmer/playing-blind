import random
from playing_blind.cards import *
import numpy as np
from playing_blind import report  # AI-GENERATED (Claude): print formatting helpers
import copy


class Agent:
    def __init__(self, name) -> None:
        self.player_num = -1
        self.name = name

    def set_player_num(self, player_num):
        self.player_num = player_num

    def choose_action(self, state, training):
        raise NotImplementedError("choose_action not implemented")

    def end_hand(self, state, trainging):
        pass


class RandomAgent(Agent):
    def __init__(self, name, seed=None) -> None:
        super().__init__(name)
        self.seeded_random = random.Random(seed)

    def choose_action(self, state, training):
        assert state.current_player() == self.player_num
        legal_actions = state.legal_actions()
        return self.seeded_random.choice(legal_actions)


class ConservativeAgent(Agent):
    def choose_action(self, state, training):
        assert state.current_player() == self.player_num
        legal_actions = sorted(state.legal_actions())

        # If leading, play your lowest card
        curr_trick = state.current_trick
        if curr_trick == []:
            return legal_actions[0]

        lead_suit = state.leading_suit
        assert lead_suit is not None

        leading_suit_cards = get_cards_of_suit(legal_actions, lead_suit)
        if leading_suit_cards:
            # If you have the suit, play your highest that will lose
            lead_suit_played_cards = get_cards_of_suit(curr_trick, lead_suit)
            for action in reversed(leading_suit_cards):
                if action < max(lead_suit_played_cards):
                    return action
            # Else, play your lowest
            return leading_suit_cards[0]

        # Else, get rid of the Q of spades
        if Q_SPADES in legal_actions:
            return Q_SPADES

        # Else, get rid of your highest hearts
        hearts = get_cards_of_suit(legal_actions, HEARTS)
        if hearts:
            return hearts[-1]

        # else get rid of your highest card
        return legal_actions[-1]


class FeatureExtractor:
    # AI-GENERATED (Claude)
    def __init__(self, names):
        self.names = names  # e.g. ["bias", "wins", "points", ...]

    # AI-GENERATED (Claude)
    def __len__(self):
        return len(self.names)

    # AI-GENERATED (Claude)
    def __call__(self, state, action):
        all_feats = self.compute(state, action)  # dict: name -> value
        return np.array([all_feats[n] for n in self.names])

    def compute(self, state, action):
        features = {}
        features["bias"] = 1
        current_trick = state.current_trick + [action]
        remaining_cards = get_not_played_cards(
            state.cards_played, get_suit_of_card(action)
        )
        cards_played = state.cards_played + current_trick

        wins_trick = int(will_card_win_trick(current_trick, action))
        features["win_trick"] = wins_trick
        features["points"] = wins_trick * get_points_in_trick(current_trick) / 26
        features["win_likelihood"] = len(current_trick) / 4 * wins_trick
        features["playing_q_spades"] = int(action == Q_SPADES and not wins_trick)
        features["dumping_points"] = int(is_suit(action, HEARTS) and not wins_trick)
        features["high_spade"] = int(
            is_suit(action, SPADES)
            and action > Q_SPADES
            and Q_SPADES not in state.cards_played
        )
        features["card_rank"] = (action // NUM_SUITS) / 12
        features["card_rank_1"] = wins_trick * (action // NUM_SUITS) / 12
        features["card_rank_2"] = (1 - wins_trick) * (action // NUM_SUITS) / 12
        features["card_rank_3"] = (
            int(state.current_trick == []) * (action // NUM_SUITS) / 12
        )
        features["split_points"] = state.split_points
        features["split_points_2"] = int((sum(state.has_points) < 2)) * wins_trick
        features["split_points_3"] = (
            int(
                (sum(state.has_points) == 1)
                and state.has_points[state.pyspiel_state.current_player()] == 0
                and get_points_in_trick(current_trick) > 0
            )
            * wins_trick
            * max(state.scores)
            / 26
        )

        features["win_likelihood_2"] = (
            wins_trick
            * (
                (
                    12
                    - len(
                        cards_that_can_beat_card(
                            action, state.cards_played, state.legal_actions()
                        )
                    )
                )
                / 12
            )
            * (len(current_trick) / 4)
        )

        features["trick_points_liklihod"] = (
            wins_trick * (len(remaining_cards) / 12) * features["card_rank"]
        )
        hand = copy.copy(state.players_hands[state.pyspiel_state.current_player()])
        hand.remove(action)
        features["high_cards_left"] = sum(c >= JC for c in hand) / 13
        features["hearts_left"] = len(get_cards_of_suit(hand, HEARTS)) / 13
        features["spades_risk"] = int(
            Q_SPADES in hand
            or (Q_SPADES not in cards_played and (K_SPADES in hand or A_SPADES in hand))
        )
        num_players_without_suit = 0
        for i, suits in enumerate(state.player_has_suit):
            if i != state.pyspiel_state.current_player():
                num_players_without_suit += int(not suits[get_suit_of_card(action)])
        num_players_without_suit = num_players_without_suit / 3
        features["leading_lone_suit"] = (
            int(len(current_trick) == 1)
            * num_players_without_suit
            * features["card_rank"]
        )
        features["cards_left_in_suit"] = 1 / (
            len(get_cards_of_suit(hand, get_suit_of_card(action))) + 1
        )

        features["flush_q_spades"] = int(
            (Q_SPADES not in hand and K_SPADES not in hand and A_SPADES not in hand)
            and Q_SPADES not in cards_played
            and is_suit(action, SPADES)
            and action < Q_SPADES
            and len(current_trick) == 1
        )
        features["last_in_trick"] = (
            int(len(current_trick) == 4 and get_points_in_trick(current_trick) == 0)
            * features["card_rank"]
            * wins_trick
        )
        return features


class FunctionApproximationQLearningAgent(Agent):
    def __init__(
        self,
        name,
        feature_names,
        seed=None,
        discount: float = 1,
        exploration_prob: float = 0.2,
    ) -> None:
        super().__init__(name)
        self.seeded_random = random.Random(seed)
        self.feature_extractor = FeatureExtractor(feature_names)
        self.w = np.zeros(len(self.feature_extractor))
        self.exploration_prob = exploration_prob
        self.discount = discount
        self.last_feature_vector = None
        self.last_points = 0
        self.step_size = 0.01

    # AI-GENERATED (Claude): print each feature name next to its learned weight
    def print_weights(self):
        report.print_weights(self.feature_extractor.names, self.w)

    def max_a_over_q(self, state):
        q_values = []
        features = []
        for a in state.legal_actions():
            feature = self.feature_extractor(state, a)
            q_value = feature @ self.w
            q_values.append(q_value)
            features.append(feature)
        best_a_index = np.argmax(q_values)
        action = state.legal_actions()[best_a_index]
        feature = features[best_a_index]
        q_value = q_values[best_a_index]
        return (action, feature, q_value)

    def end_hand(self, state, training):
        reward = -(state.scores[self.player_num] - self.last_points) / 26
        target = reward
        if training and self.last_feature_vector is not None:
            past_q_value = self.w @ self.last_feature_vector
            self.w += (
                self.step_size * (target - past_q_value) * self.last_feature_vector
            )
        self.last_points = 0
        self.last_feature_vector = None

    def choose_action(self, state, training) -> int:
        reward = -(state.scores[self.player_num] - self.last_points) / 26
        exploration_prob = self.exploration_prob

        action, feature, q_value = self.max_a_over_q(state)
        if training and self.seeded_random.random() < exploration_prob:
            action = self.seeded_random.choice(state.legal_actions())
            feature = self.feature_extractor(state, action)
        target = reward + self.discount * q_value

        if training and self.last_feature_vector is not None:
            past_q_value = self.w @ self.last_feature_vector
            self.w += (
                self.step_size * (target - past_q_value) * self.last_feature_vector
            )

        self.last_feature_vector = feature
        self.last_points = state.scores[self.player_num]
        return action
