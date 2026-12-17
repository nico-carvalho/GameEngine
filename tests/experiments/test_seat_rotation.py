def test_multiplayer_tournament_rotates_all_competitors_through_seats():
    from agents.random_agent import RandomAgent
    from experiments.tournament import Tournament
    from games.kingdomino.game import KingdominoGame

    tournament = Tournament(
        KingdominoGame(num_players=3, seed=1),
        {label: RandomAgent(seed=i) for i, label in enumerate("ABCD")},
        verbose=False,
    )
    matchups = tournament._generate_matchups(list("ABCD"), 3)

    assert len(matchups) == 24
    assert {tuple(matchup) for matchup in matchups} == set(
        __import__("itertools").permutations("ABCD", 3)
    )
