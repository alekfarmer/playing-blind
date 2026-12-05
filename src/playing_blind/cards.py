CLUBS = 0
DIAMONDS = 1
HEARTS = 2
SPADES = 3
NUM_SUITS = 4
NUM_CARDS = 52

Q_SPADES = 43
K_SPADES = 47
A_SPADES = 51
JC = 36
all_cards = range(0, NUM_CARDS)


def is_suit(card, suit):
    return (card % NUM_SUITS) == suit


def get_cards_of_suit(cards, suit):
    return [c for c in cards if is_suit(c, suit)]


def get_suit_of_card(card):
    return card % NUM_SUITS


def get_points_in_trick(trick):
    points = len(get_cards_of_suit(trick, HEARTS))
    if Q_SPADES in trick:
        points += 13
    return points


def will_card_win_trick(trick, card):
    if trick == []:
        return True
    leading_suit = get_suit_of_card(trick[0])
    if get_suit_of_card(card) != leading_suit:
        return False

    potential_winners = get_cards_of_suit(trick, leading_suit)
    if card < max(potential_winners):
        return False
    return True


def get_not_played_cards(cards_played, suit, player_hand=[]):
    played_cards_of_suit = get_cards_of_suit(cards_played, suit)
    player_cards_of_suit = get_cards_of_suit(player_hand, suit)
    all_cards_of_suit = get_cards_of_suit(all_cards, suit)
    remaining_cards = list(
        set(all_cards_of_suit) - set(played_cards_of_suit) - set(player_cards_of_suit)
    )
    return remaining_cards


def cards_that_can_beat_card(card, cards_played, player_hand):
    suit = get_suit_of_card(card)
    cards_not_played = get_not_played_cards(cards_played, suit, player_hand)
    return [c for c in cards_not_played if c > card]
