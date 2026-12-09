"""Six-point teasers: the rule, the grading, the backtest pairing, and the live board."""
import numpy as np
import pandas as pd
import pytest

from src import odds, teasers
from tests.synthetic import prepare

NOW = pd.Timestamp("2026-11-27 12:00", tz="UTC")   # a Friday


# ── The rule ──────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("spread, expected", [
    (1.5, True), (2.5, True), (-7.5, True), (-8.5, True),
    (1.0, False), (3.0, False), (-3.0, False), (-7.0, False), (-9.0, False), (7.5, False),
])
def test_only_spreads_that_cross_3_and_7_qualify(spread, expected):
    assert teasers.crosses_key_numbers(spread) is expected


def test_high_totals_and_missing_totals_are_excluded():
    assert teasers.qualifies(2.5, 48.5)
    assert not teasers.qualifies(2.5, 49.0)
    assert not teasers.qualifies(2.5, np.nan)


def test_grading_a_teased_leg():
    assert teasers.grade_leg(-7, 2.5 + 6) == "win"     # +2.5 dog loses by 7, teased to +8.5
    assert teasers.grade_leg(-9, 8.5) == "loss"
    assert teasers.grade_leg(-8, 8.0) == "push"
    assert teasers.grade_leg(2, -8.5 + 6) == "loss"    # -8.5 fav wins by 2, teased to -2.5


def test_ticket_pricing():
    assert teasers.break_even_leg_rate(2, -120) == pytest.approx(0.7385, abs=1e-4)
    assert teasers.break_even_leg_rate(3, 160) == pytest.approx(0.7273, abs=1e-4)
    assert teasers.ticket_ev(teasers.break_even_leg_rate(2, -130), 2, -130) == pytest.approx(0, abs=1e-12)
    assert teasers.ticket_ev(0.77, 2, -120) == pytest.approx(0.77**2 * (1 + 1 / 1.2) - 1)


# ── History ───────────────────────────────────────────────────────────────────

def _finished(rows):
    return prepare(pd.DataFrame([{
        "game_id": gid, "season": 2020, "week": week, "gameday": day, "gametime": "13:00",
        "home_team": "BUF", "away_team": "MIA", "home_score": hs, "away_score": as_,
        "location": "Home", "roof": "outdoors", "stadium": "", "wind": 5.0,
        "total_line": total, "spread_line": spread, "under_odds": -110.0, "over_odds": -110.0,
    } for gid, week, day, hs, as_, spread, total in rows]))


def test_historical_legs_take_the_right_side_of_each_game():
    games = _finished([
        ("a", 1, "2020-09-13", 20, 17, 2.5, 44.0),    # home -2.5, away +2.5 dog qualifies
        ("b", 1, "2020-09-13", 31, 20, 8.0, 44.0),    # home -8 favourite qualifies
        ("c", 1, "2020-09-13", 24, 21, 4.0, 44.0),    # neither side
        ("d", 1, "2020-09-13", 20, 17, 2.5, 52.0),    # total too high
    ])
    legs = teasers.historical_legs(games).set_index("game_id")
    assert list(legs.index) == ["a", "b"]
    assert legs.loc["a", "team"] == "MIA" and legs.loc["a", "spread"] == 2.5
    assert legs.loc["a", "result"] == "win"          # lost by 3 with +8.5
    assert legs.loc["b", "team"] == "BUF" and legs.loc["b", "result"] == "win"   # won by 11 at -2


def test_legs_are_paired_within_a_week_and_odd_legs_are_left_over():
    legs = pd.DataFrame({
        "season": [2020] * 5, "week": [1, 1, 1, 2, 2],
        "kickoff": pd.to_datetime(["2020-09-13 17:00", "2020-09-13 18:00", "2020-09-13 20:00",
                                   "2020-09-20 17:00", "2020-09-20 18:00"]),
        "result": ["win", "win", "win", "win", "push"],
    })
    tickets = teasers.pair_into_tickets(legs)
    assert list(tickets["result"]) == ["win", "push"]


# ── This week ─────────────────────────────────────────────────────────────────

def _upcoming():
    return prepare(pd.DataFrame([{
        "game_id": gid, "season": 2026, "week": 13, "gameday": day, "gametime": "13:00",
        "home_team": home, "away_team": away, "home_score": np.nan, "away_score": np.nan,
        "location": "Home", "roof": "outdoors", "stadium": "", "wind": np.nan,
        "total_line": total, "spread_line": spread, "under_odds": -110.0, "over_odds": -110.0,
    } for gid, day, home, away, spread, total in [
        ("2026_13_MIA_BUF", "2026-11-29", "BUF", "MIA", 3.0, 44.5),
        ("2026_13_NE_NYJ", "2026-11-29", "NYJ", "NE", 2.5, 51.5),
        ("2026_14_GB_CHI", "2026-12-04", "CHI", "GB", 8.0, 40.5),
    ]]))


def _spreads(lines):
    payload = [{"home_team": "Buffalo Bills", "away_team": "Miami Dolphins",
                "commence_time": "2026-11-29T18:00:00Z",
                "bookmakers": [{"key": book, "markets": [{"key": "spreads", "outcomes": [
                    {"name": "Buffalo Bills", "point": -line, "price": -110},
                    {"name": "Miami Dolphins", "point": line, "price": -110}]}]}
                    for book, line in lines.items()]}]
    return odds.parse_spreads(payload)


def test_spreads_are_parsed_per_team():
    spreads = _spreads({"draftkings": 2.5})
    assert set(spreads["team"]) == {"BUF", "MIA"}
    assert spreads.set_index("team").loc["MIA", "spread"] == 2.5


def test_a_qualifying_line_at_your_book_makes_a_leg():
    board = teasers.build_board(_upcoming(), _spreads({"draftkings": 2.5}),
                                pd.DataFrame(columns=odds.OFFER_COLUMNS), NOW).set_index("team")
    assert board.loc["MIA", "status"] == "LEG"
    assert board.loc["MIA", "teased_spread"] == 8.5 and board.loc["MIA", "book"] == "draftkings"


def test_a_line_through_3_at_your_book_is_not_a_leg():
    board = teasers.build_board(_upcoming(), _spreads({"draftkings": 3.0}),
                                pd.DataFrame(columns=odds.OFFER_COLUMNS), NOW)
    assert "MIA" not in set(board["team"])


def test_schedule_lines_fill_in_for_games_missing_from_the_feed():
    board = teasers.build_board(_upcoming(), _spreads({"draftkings": 3.0}),
                                pd.DataFrame(columns=odds.OFFER_COLUMNS), NOW).set_index("team")
    assert board.loc["NE", "status"].startswith("skip")        # +2.5 but total 51.5
    assert board.loc["CHI", "status"].startswith("watch")      # -8, a week out


def test_each_leg_is_logged_once_and_graded():
    board = teasers.build_board(_upcoming(), _spreads({"draftkings": 2.5}),
                                pd.DataFrame(columns=odds.OFFER_COLUMNS), NOW)
    log = teasers.log_new_legs(teasers.load_log("absent.csv"), board, NOW)
    log = teasers.log_new_legs(log, board, NOW + pd.Timedelta(hours=6))
    assert list(log["team"]) == ["MIA"]

    final = _upcoming().assign(is_final=True, home_score=27.0, away_score=20.0)
    graded = teasers.grade_log(log, final)
    assert graded["result"].iloc[0] == "win"                   # lost by 7 at +8.5
    assert "1-0-0" in teasers.describe_log(graded)
