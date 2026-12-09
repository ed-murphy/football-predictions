"""Six-point teasers through the key numbers ("Wong teasers").

A teaser moves the spread of every team on the ticket by 6 points in your
favour, and in exchange all of them must cover. Most NFL games are decided by
3 or 7 points, so a 6-point move that carries a team *through both* — a 1.5 to
2.5 point underdog becoming +7.5 to +8.5, or a 7.5 to 8.5 point favourite
becoming -1.5 to -2.5 — is worth far more than a move across empty numbers.
Books price every teaser as if all points were equal, which is the edge.

The rule was published by Stanford Wong in 2001, so every season since 2002 is
an out-of-sample test of it. One refinement is added, because it holds in both
1999-2013 and 2014-2026: only games with a total under 49. In high-scoring
games margins are more spread out and 3 and 7 matter less.

Nothing here is fitted. The rule is fixed; the only number estimated from data
is the historical leg win rate, used to price a ticket.
"""
from __future__ import annotations

import logging
import os

import numpy as np
import pandas as pd

from config import (
    BET_WINDOW_DAYS, MY_BOOKS, SLATE_DAYS, TEASER_DOG_RANGE, TEASER_FAV_RANGE, TEASER_MAX_TOTAL,
    TEASER_POINTS, TEASER_PRICE, TEASERS_PATH,
)
from src.model import payout
from src.odds import attach_game_ids, market_lines, spreads_from_schedule
from src.schedule import EASTERN, upcoming_games

logger = logging.getLogger(__name__)

FIRST_OUT_OF_SAMPLE_SEASON = 2002   # the rule was published in 2001

LEG_COLUMNS = [
    "game_id", "flagged_at", "kickoff_et", "team", "opponent", "book", "spread",
    "teased_spread", "market_total", "result",
]


# ── The rule ──────────────────────────────────────────────────────────────────

def crosses_key_numbers(spread: float) -> bool:
    """True when a 6-point tease of this spread passes through both 3 and 7."""
    low, high = TEASER_DOG_RANGE
    fav_low, fav_high = TEASER_FAV_RANGE
    return bool(low <= spread <= high or fav_low <= spread <= fav_high)


def qualifies(spread: float, total: float) -> bool:
    """The full rule: crosses 3 and 7, in a game with a total under 49."""
    return crosses_key_numbers(spread) and pd.notna(total) and total <= TEASER_MAX_TOTAL


def ticket_ev(leg_win_rate: float, legs: int = 2, american_odds: float = TEASER_PRICE) -> float:
    """Expected profit per unit on a teaser whose legs each win at `leg_win_rate`."""
    return leg_win_rate**legs * (1.0 + payout(american_odds)) - 1.0


def break_even_leg_rate(legs: int = 2, american_odds: float = TEASER_PRICE) -> float:
    return (1.0 / (1.0 + payout(american_odds))) ** (1.0 / legs)


# ── History ───────────────────────────────────────────────────────────────────

def historical_legs(games: pd.DataFrame) -> pd.DataFrame:
    """Every qualifying leg in completed games, judged at the closing spread.

    `result` is win, loss or push for the teased spread.
    """
    done = games[games["is_final"] & games["spread_line"].notna() & games["total_line"].notna()]
    rows = []
    for game in done.itertuples(index=False):
        home_margin = game.home_score - game.away_score
        # nflverse: positive spread_line means the home team is favoured.
        for team, opponent, spread, margin in (
            (game.home_team, game.away_team, -game.spread_line, home_margin),
            (game.away_team, game.home_team, game.spread_line, -home_margin),
        ):
            if not qualifies(spread, game.total_line):
                continue
            rows.append({
                "game_id": game.game_id, "season": game.season, "week": game.week,
                "kickoff": game.kickoff, "team": team, "opponent": opponent,
                "spread": spread, "total": game.total_line,
                "result": grade_leg(margin, spread + TEASER_POINTS),
            })
    return pd.DataFrame(rows)


def grade_leg(team_margin: float, teased_spread: float) -> str:
    cover = team_margin + teased_spread
    return "win" if cover > 0 else "push" if cover == 0 else "loss"


def leg_win_rate(legs: pd.DataFrame) -> float:
    decided = legs[legs["result"] != "push"]
    return float((decided["result"] == "win").mean()) if len(decided) else np.nan


def pair_into_tickets(legs: pd.DataFrame) -> pd.DataFrame:
    """Turn each week's legs into 2-team tickets, paired in kickoff order.

    A leftover odd leg is not bet. A ticket with a pushed leg is graded as a push
    (stake returned): books differ here, and pushes are rare (under 1% of legs).
    """
    rows = []
    for (season, week), group in legs.sort_values("kickoff").groupby(["season", "week"]):
        results = list(group["result"])
        for first, second in zip(results[0::2], results[1::2]):
            pair = {first, second}
            outcome = "push" if "push" in pair else "win" if pair == {"win"} else "loss"
            rows.append({"season": season, "week": week, "result": outcome})
    return pd.DataFrame(rows, columns=["season", "week", "result"])


def backtest(games: pd.DataFrame, american_odds: float = TEASER_PRICE) -> pd.DataFrame:
    """Leg and ticket record for each season since the rule was published."""
    legs = historical_legs(games)
    legs = legs[legs["season"] >= FIRST_OUT_OF_SAMPLE_SEASON]
    tickets = pair_into_tickets(legs)
    win_profit = payout(american_odds)

    rows = []
    for season, season_legs in legs.groupby("season"):
        t = tickets[tickets["season"] == season]
        wins, losses = int((t["result"] == "win").sum()), int((t["result"] == "loss").sum())
        rows.append({
            "season": season,
            "legs": int((season_legs["result"] != "push").sum()),
            "leg_win_rate": leg_win_rate(season_legs),
            "tickets": len(t), "ticket_wins": wins, "ticket_losses": losses,
            "units": wins * win_profit - losses,
        })
    return pd.DataFrame(rows)


def report(games: pd.DataFrame) -> pd.DataFrame:
    """Log the teaser backtest and return the by-season table."""
    seasons = backtest(games)
    legs = historical_legs(games)
    recent = legs[legs["season"] >= 2014]
    rate, recent_rate = leg_win_rate(legs[legs["season"] >= FIRST_OUT_OF_SAMPLE_SEASON]), leg_win_rate(recent)
    n_legs, n_tickets = int(seasons["legs"].sum()), int(seasons["tickets"].sum())
    se = np.sqrt(rate * (1 - rate) / n_legs)

    logger.info("\n6-POINT TEASERS through 3 and 7, totals under 49, %d-%d (the rule was "
                "published in 2001, so all of this is out of sample).",
                FIRST_OUT_OF_SAMPLE_SEASON, int(seasons["season"].max()))
    logger.info("By season (2-team tickets at %d, legs paired in kickoff order each week):\n%s",
                TEASER_PRICE, seasons.round(3).to_string(index=False))
    logger.info(
        "Legs: %d, win rate %.1f%% +/- %.1f%% (since 2014: %.1f%%). Break-even per leg: "
        "%.1f%% at -120, %.1f%% at -130, %.1f%% for a 3-team at +160.",
        n_legs, rate * 100, se * 100, recent_rate * 100, break_even_leg_rate(2, -120) * 100,
        break_even_leg_rate(2, -130) * 100, break_even_leg_rate(3, 160) * 100)
    logger.info(
        "Tickets: %d, %+.1f units at %d (%+.1f%% per ticket). Expected value per 2-team "
        "ticket at the long-run leg rate: %+.1f%% at -120, %+.1f%% at -130. "
        "Winning seasons: %d of %d.",
        n_tickets, seasons["units"].sum(), TEASER_PRICE, seasons["units"].sum() / n_tickets * 100,
        ticket_ev(rate, 2, -120) * 100, ticket_ev(rate, 2, -130) * 100,
        int((seasons["units"] > 0).sum()), len(seasons))
    return seasons


# ── This week ─────────────────────────────────────────────────────────────────

def build_board(games: pd.DataFrame, spreads: pd.DataFrame, totals: pd.DataFrame,
                now: pd.Timestamp) -> pd.DataFrame:
    """Every team on the upcoming slate whose spread, at a book you use, qualifies.

    Teams in the right spread range whose game total is 49 or more are listed
    too, marked as skipped, so it is clear why they are left out.
    """
    upcoming = upcoming_games(games, now, SLATE_DAYS)
    columns = ["game_id", "kickoff_et", "days_out", "team", "opponent", "book", "spread",
               "teased_spread", "market_total", "status"]
    if upcoming.empty:
        return pd.DataFrame(columns=columns)

    live = attach_game_ids(spreads, upcoming)
    uncovered = upcoming[~upcoming["game_id"].isin(live["game_id"])]
    offers = pd.concat([f for f in (live, attach_game_ids(spreads_from_schedule(uncovered), upcoming))
                        if not f.empty] or [live], ignore_index=True)
    usable = {b.lower() for b in MY_BOOKS} | {"nflverse"}
    if MY_BOOKS:
        offers = offers[offers["book"].isin(usable)]

    market_total = market_lines(attach_game_ids(totals, upcoming)) if not totals.empty else pd.Series(dtype=float)
    upcoming = upcoming.set_index("game_id")

    rows = []
    for (game_id, team), group in offers.groupby(["game_id", "team"]):
        in_range = group[group["spread"].map(crosses_key_numbers)]
        if in_range.empty:
            continue
        best = in_range.sort_values(["spread", "price"], ascending=False).iloc[0]
        game = upcoming.loc[game_id]
        total = market_total.get(game_id, game["total_line"])
        days_out = int(np.ceil((game["kickoff"] - now).total_seconds() / 86400))
        if pd.isna(total) or total > TEASER_MAX_TOTAL:
            status = "skip: total 49 or more"
        elif days_out > BET_WINDOW_DAYS:
            status = f"watch: {days_out} days out, line may move"
        else:
            status = "LEG"
        rows.append({
            "game_id": game_id,
            "kickoff_et": game["kickoff"].tz_convert(EASTERN).strftime("%a %Y-%m-%d %H:%M"),
            "kickoff": game["kickoff"], "days_out": days_out, "team": team,
            "opponent": game["away_team"] if team == game["home_team"] else game["home_team"],
            "book": best["book"], "spread": best["spread"],
            "teased_spread": best["spread"] + TEASER_POINTS, "market_total": total,
            "status": status,
        })
    board = pd.DataFrame(rows, columns=["kickoff", *columns])
    return board.sort_values(["kickoff", "team"]).drop(columns="kickoff").reset_index(drop=True)


# ── The leg log ───────────────────────────────────────────────────────────────

def load_log(path: str = TEASERS_PATH) -> pd.DataFrame:
    if not os.path.exists(path):
        return pd.DataFrame(columns=LEG_COLUMNS)
    log = pd.read_csv(path).reindex(columns=LEG_COLUMNS)
    log["result"] = log["result"].fillna("pending")
    return log


def log_new_legs(log: pd.DataFrame, board: pd.DataFrame, now: pd.Timestamp) -> pd.DataFrame:
    """Record each leg once, the first time it qualifies inside the bet window."""
    fresh = board[(board["status"] == "LEG")
                  & ~(board["game_id"] + board["team"]).isin(log["game_id"] + log["team"])]
    if fresh.empty:
        return log
    new = fresh.assign(flagged_at=now.strftime("%Y-%m-%d %H:%M UTC"), result="pending")
    new = new.reindex(columns=LEG_COLUMNS)
    return pd.concat([f for f in (log, new) if not f.empty], ignore_index=True)


def grade_log(log: pd.DataFrame, games: pd.DataFrame) -> pd.DataFrame:
    log = log.copy()
    finals = games[games["is_final"]].set_index("game_id")
    for index, leg in log[log["result"] == "pending"].iterrows():
        if leg["game_id"] not in finals.index:
            continue
        game = finals.loc[leg["game_id"]]
        margin = game["home_score"] - game["away_score"]
        if leg["team"] != game["home_team"]:
            margin = -margin
        log.loc[index, "result"] = grade_leg(margin, float(leg["teased_spread"]))
    return log


def save_log(log: pd.DataFrame, path: str = TEASERS_PATH) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    log.to_csv(path, index=False)


def describe_log(log: pd.DataFrame) -> str:
    settled = log[log["result"].isin(["win", "loss", "push"])]
    pending = int((log["result"] == "pending").sum())
    if settled.empty:
        return f"Teaser legs: none settled yet ({pending} pending)."
    wins, losses = int((settled["result"] == "win").sum()), int((settled["result"] == "loss").sum())
    return (f"Teaser legs: {wins}-{losses}-{len(settled) - wins - losses} "
            f"({wins / max(wins + losses, 1):.1%}; break-even {break_even_leg_rate():.1%} "
            f"at {TEASER_PRICE}), {pending} pending.")
