from playing_blind.agents import (
    Agent,
    RandomAgent,
    ConservativeAgent,
    FunctionApproximationQLearningAgent,
)
import pyspiel
import random
from collections import defaultdict
import numpy as np
from copy import copy
from playing_blind.cards import *
import sys
from playing_blind import report  # AI-GENERATED (Claude): print formatting helpers
from playing_blind import plots

DEBUGGING = False
NUM_PLAYERS = 4

MAX_SCORE = 26

NUM_EVAL = 1000
NUM_TRAINING = 15000
NUM_SEEDS = 5
CHECKPOINT = 1000
NUM_CHECKPOINT_EVAL = 300
# AI-GENERATED (Claude): print learned weights after each training run
PRINT_WEIGHTS = True


class State:
    def __init__(self, game) -> None:
        self.pyspiel_state = game.new_initial_state()
        self.cards_played = []
        self.scores = [0, 0, 0, 0]
        self.has_points = [0, 0, 0, 0]
        self.split_points = False
        self.leading_suit = None
        self.current_trick = []
        self.players_hands = [[], [], [], []]
        self.player_has_suit = [
            [True] * NUM_SUITS,
            [True] * NUM_SUITS,
            [True] * NUM_SUITS,
            [True] * NUM_SUITS,
        ]

    def current_player(self):
        return self.pyspiel_state.current_player()

    def legal_actions(self):
        return self.pyspiel_state.legal_actions()

    def take_action(self, action):
        player_num = self.pyspiel_state.current_player()
        self.pyspiel_state.apply_action(action)
        self.parse_trick(action, player_num)

    def parse_trick(self, action, player_num):
        def get_trick_winner(trick):
            lead_suit = get_suit_of_card(trick[0])
            leading_suit_cards = get_cards_of_suit(trick, lead_suit)
            winner_index = trick.index(np.max(leading_suit_cards))
            return (winner_index + player_num + 1) % NUM_PLAYERS

        self.players_hands[player_num].remove(action)
        self.current_trick.append(action)

        if len(self.current_trick) < NUM_PLAYERS:
            if len(self.current_trick) == 1:
                self.leading_suit = action % NUM_SUITS
            elif action % NUM_SUITS != self.leading_suit:
                self.player_has_suit[player_num][action % NUM_SUITS] = False
            return
        if action % NUM_SUITS != self.leading_suit:
            self.player_has_suit[player_num][action % NUM_SUITS] = False
        trick_cards = copy(self.current_trick)
        self.current_trick = []
        self.cards_played.extend(trick_cards)
        winner = get_trick_winner(trick_cards)
        points = get_points_in_trick(trick_cards)
        self.scores[winner] += points
        if points > 0:
            self.has_points[winner] = 1
        self.split_points = sum(self.has_points) >= 2
        # Check for shooting the moon
        if len(self.cards_played) == 52 and MAX_SCORE in self.scores:
            self.scores = [MAX_SCORE if s == 0 else 0 for s in self.scores]


class Hearts:

    def __init__(self, agents: list[Agent], seed=None, starting_index=None) -> None:
        self.seeded_random = random.Random(seed)
        self.agents: list[Agent] = [Agent("") for _ in range(NUM_PLAYERS)]
        if starting_index is None:
            player_order = self.seeded_random.sample(range(NUM_PLAYERS), NUM_PLAYERS)
        else:
            player_order = [(i + starting_index) % 4 for i in range(NUM_PLAYERS)]

        for player_num, agent in zip(player_order, agents):
            agent.set_player_num(player_num)
            self.agents[player_num] = agent

        game = pyspiel.load_game("hearts", {"pass_cards": False})
        self.state = State(game)
        self.deal_hand()

    def deal_hand(self):
        dealing = False
        cards_dealt = 0
        while self.state.pyspiel_state.is_chance_node():
            # AI-GENERATED (Claude): filter chance outcomes to legal actions and sample one
            legal = set(self.state.pyspiel_state.legal_actions())
            outcomes = [
                (a, p)
                for a, p in self.state.pyspiel_state.chance_outcomes()
                if a in legal
            ]
            actions, probs = zip(*outcomes)
            action = self.seeded_random.choices(actions, weights=probs)[0]
            self.state.pyspiel_state.apply_action(action)
            if dealing:
                self.state.players_hands[cards_dealt].append(action)
                cards_dealt += 1
                cards_dealt %= NUM_PLAYERS
            else:
                # Skip the first one for pass direction
                dealing = True
        if DEBUGGING:
            print(self.state)

    def play_hand(self, training):
        while not self.state.pyspiel_state.is_terminal():
            player_num = self.state.pyspiel_state.current_player()
            agent = self.agents[player_num]
            action = agent.choose_action(self.state, training)
            if DEBUGGING:
                print(
                    f"{self.state.pyspiel_state.action_to_string(player_num, action)}"
                )
            self.state.take_action(action)
        for a in self.agents:
            a.end_hand(self.state, training)
        if DEBUGGING:
            print(self.state)
            print("---------Hand Over---------")
        score_dict = {}
        best_score = 0
        winners = []
        pyspiel_scores = self.state.pyspiel_state.returns()
        for pyspiel_score, state_score in zip(pyspiel_scores, self.state.scores):
            try:
                assert (MAX_SCORE - pyspiel_score) == state_score
            except AssertionError:
                print(f"pyspiel: {MAX_SCORE - pyspiel_score} != {state_score}")
                raise

        for player_num, score in enumerate(pyspiel_scores):
            agent = self.agents[player_num]
            if DEBUGGING:
                print(f"{agent.name}: {score}")
            score_dict[agent.name] = MAX_SCORE - score
            if score > best_score:
                winners = [agent.name]
                best_score = score
            elif score == best_score:
                winners.append(agent.name)

        if DEBUGGING:
            print("---------------------------")
        return score_dict, winners

    def play_game(self, training):
        score = {}
        while True:
            score, _ = self.play_hand(training)
            if max(score.keys()) >= 100:
                break


def play_all_seats(agents, seed, training):
    mean_scores = {}
    mean_wins = {}
    for a in agents:
        mean_scores[a.name] = 0
        mean_wins[a.name] = 0

    for i in range(NUM_PLAYERS):
        game = Hearts(agents, seed=seed, starting_index=i)
        scores, winners = game.play_hand(training)
        for a in agents:
            mean_scores[a.name] += scores[a.name] / NUM_PLAYERS
        for winner in winners:
            mean_wins[winner] += 1 / (NUM_PLAYERS * len(winners))

    return mean_scores, mean_wins


def summary(agents, total_wins, total_score):
    for a in agents:
        win_mean = np.mean(total_wins[a.name])
        std = np.std(total_wins[a.name], ddof=1)
        win_ci = 1.96 * std / np.sqrt(len(total_score[a.name]))

        score_mean = np.mean(total_score[a.name])
        std = np.std(total_score[a.name], ddof=1)
        score_ci = 1.96 * std / np.sqrt(len(total_score[a.name]))
        # AI-GENERATED (Claude): formatted output line
        report.print_summary_row(a.name, win_mean, win_ci, score_mean, score_ci)


def play_hands(agents, num_hands, seed=0, training=False, conservative=False):
    while len(agents) < NUM_PLAYERS:
        if conservative:
            agent = ConservativeAgent(f"ConservativeAgent{len(agents)}")
        else:
            agent = RandomAgent(f"RandomAgent{len(agents)}", len(agents) + seed)
        agents.append(agent)

    total_wins = defaultdict(list)
    total_score = defaultdict(list)
    for i in range(num_hands):
        base = 1_000_000 if training else 0
        scores, wins = play_all_seats(agents, base + seed + i, training)
        for a in agents:
            total_wins[a.name].append(wins[a.name])
            total_score[a.name].append(scores[a.name])
    return agents, total_wins, total_score


def baseline():
    feature_scores = []
    feature_wins = []
    ConservativeAgent1 = ConservativeAgent("ConservativeAgent1")
    agents = [ConservativeAgent1]
    agents, wins, scores = play_hands(agents, NUM_EVAL)
    report.print_header("Eval: Conservative")  # AI-GENERATED (Claude): section header
    summary(agents, wins, scores)
    feature_scores.append(scores)
    feature_wins.append(wins)
    return feature_wins, feature_scores, "conservative"


def q_learning(name, features, conservative=False):
    feature_scores = []
    feature_wins = []
    seed_weights = []  # AI-GENERATED (Claude): learned weights per seed, for display
    seed_curves = []
    for i in range(NUM_SEEDS):
        QLearningAgent = FunctionApproximationQLearningAgent("QLearner", features, i)
        agents = [QLearningAgent]
        curve = []
        for j in range(NUM_TRAINING // CHECKPOINT):
            agents, _, _ = play_hands(
                agents,
                CHECKPOINT,
                seed=10_000 * i + j * CHECKPOINT,
                training=True,
                conservative=conservative,
            )
            _, _, scores = play_hands(agents[0:1], NUM_CHECKPOINT_EVAL)
            curve.append(np.mean(list(scores.values())[0]))
        seed_curves.append(curve)

        # report.print_header(f"Train: {name}, seed {i}")  # AI-GENERATED (Claude): header
        # summary(agents, wins, scores)
        seed_weights.append(agents[0].w.copy())  # AI-GENERATED (Claude): for display
        agents, wins, scores = play_hands(agents[0:1], NUM_EVAL)
        report.print_header(f"Eval: {name}, seed {i}")  # AI-GENERATED (Claude): header
        summary(agents, wins, scores)
        feature_scores.append(scores)
        feature_wins.append(wins)
    if PRINT_WEIGHTS:  # AI-GENERATED (Claude): one weight table for all seeds
        report.print_weight_table(name, features, seed_weights)
    return feature_wins, feature_scores, name, seed_curves


def compare_results(results):
    per_deal_stats = {}
    per_seed_header_printed = False  # AI-GENERATED (Claude): output formatting
    curves = {}
    for r in results:
        scores_between_seeds = []
        wins_between_seeds = []
        name = r[2]
        try:
            curves[name] = r[3]
        except IndexError:
            pass
        for agent_wins, agent_scores in zip(r[0], r[1]):
            scores_between_seeds.append(list(agent_scores.values())[0])
            wins_between_seeds.append(list(agent_wins.values())[0])
        stat = (
            np.mean(np.array(scores_between_seeds), axis=0),
            np.mean(np.array(wins_between_seeds), axis=0),
        )
        per_deal_stats[name] = stat
        if not per_seed_header_printed:  # AI-GENERATED (Claude): header, printed once
            report.print_header("Per-seed eval means")
            per_seed_header_printed = True
        # AI-GENERATED (Claude): formatted output line
        report.print_seed_row(
            name,
            np.mean(np.array(scores_between_seeds), axis=1),
            np.mean(np.array(wins_between_seeds), axis=1),
        )

    plots.plot_learning_curves(
        curves=curves,
        checkpoint_size=CHECKPOINT,
        baseline=per_deal_stats["conservative"][0].mean(),
    )
    reference = "testing"
    report.print_header(f"Paired difference vs reference")  # AI-GENERATED (Claude)
    for name, stat in per_deal_stats.items():
        if name == reference:
            continue
        d = stat[0] - per_deal_stats[reference][0]
        score_diff, score_ci = d.mean(), 1.96 * d.std(ddof=1) / np.sqrt(len(d))
        d = stat[1] - per_deal_stats[reference][1]
        win_diff, win_ci = d.mean(), 1.96 * d.std(ddof=1) / np.sqrt(len(d))
        # AI-GENERATED (Claude): formatted output line
        report.print_comparison_row(
            name, reference, score_diff, score_ci, win_diff, win_ci
        )


starter_names = [
    "bias",
    "win_trick",
    "points",
    "win_likelihood",
    "playing_q_spades",
    "dumping_points",
    "high_spade",
    "card_rank",
]

starter_names_1 = [
    "bias",
    "win_trick",
    "points",
    "win_likelihood_2",
    "playing_q_spades",
    "dumping_points",
    "high_spade",
    "card_rank",
    "card_rank_1",
    "card_rank_2",
    "card_rank_3",
    "split_points",
    "trick_points_liklihod",
    "high_cards_left",
    "hearts_left",
    "spades_risk",
]

split_rank = starter_names + ["card_rank_1", "card_rank_2", "card_rank_3"]
split_rank.remove("card_rank")

high_cards = split_rank + ["high_cards_left"]
hearts = split_rank + ["hearts_left"]
spades = split_rank + ["spades_risk"]
all_three = split_rank + ["hearts_left", "spades_risk", "high_cards_left"]

if __name__ == "__main__":
    results = []
    results.append(baseline())
    # results.append(q_learning("starter", starter_names))
    results.append(q_learning("testing", starter_names_1))
    # temp = starter_names_1.copy()
    # temp.remove("win_likelihood_2")
    # temp.append("win_likelihood")
    # results.append(q_learning("win_likelihood", temp))
    # temp = starter_names_1.copy()
    # temp.append("last_in_trick")
    # results.append(q_learning("+last_in_trick", temp))
    temp = starter_names_1.copy()
    temp.append("leading_lone_suit")
    results.append(q_learning("+leading_lone_suit", temp))
    # temp = starter_names_1.copy()
    # temp.append("cards_left_in_suit")
    # results.append(q_learning("+cards_left_in_suit", temp))
    # temp = starter_names_1.copy()
    # temp.append("flush_q_spades")
    # results.append(q_learning("+flush_q_spades", temp))

    # temp = starter_names_1.copy()
    # temp.remove("split_points")
    # results.append(q_learning("-split_points", temp))
    # temp.append("split_points_2")
    # results.append(q_learning("split_points_2", temp))
    # temp.remove("split_points_2")
    # temp.append("split_points_3")
    # results.append(q_learning("split_points_3", temp))
    # results.append(q_learning("split_points_3_cons", temp, conservative=True))

    # temp = starter_names_1.copy()
    # temp.remove("trick_points_liklihod")
    # results.append(q_learning("-trick_points_liklihod", temp))
    # temp = starter_names_1.copy()
    # temp.remove("card_rank")
    # results.append(q_learning("-card_rank", temp))

    # results.append(q_learning("split_rank", split_rank))
    # results.append(q_learning("high_cards", high_cards))
    # results.append(q_learning("hearts", hearts))
    # results.append(q_learning("spades", spades))
    # results.append(q_learning("all_three", all_three))
    compare_results(results)
