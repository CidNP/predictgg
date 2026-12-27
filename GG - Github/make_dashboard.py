import json
import os
import difflib
import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.metrics import log_loss


ALIASES = {
    "Manchester City": "Man City",
    "Manchester Utd": "Man United",
    "Manchester United": "Man United",
    "Man Utd": "Man United",
    "Newcastle Utd": "Newcastle",
    "Newcastle United": "Newcastle",
    "Nott'ham Forest": "Nott'm Forest",
    "Nottingham Forest": "Nott'm Forest",
    "Tottenham Hotspur": "Tottenham",
    "Spurs": "Tottenham",
    "Sheffield Utd": "Sheffield United",
    "Luton Town": "Luton",
    "Brighton & Hove Albion": "Brighton",
    "West Ham United": "West Ham",
    "Wolverhampton Wanderers": "Wolves",
    "Leicester City": "Leicester",
    "Ipswich Town": "Ipswich",
    "AFC Bournemouth": "Bournemouth",
    "FC Barcelona": "Barcelona",
    "Atletico Madrid": "Ath Madrid",
    "Atlético Madrid": "Ath Madrid",
    "Athletic Club": "Ath Bilbao",
    "Real Betis": "Betis",
    "Celta Vigo": "Celta",
    "RCD Espanyol": "Espanol",
    "Espanyol": "Espanol",
    "Rayo Vallecano": "Vallecano",
    "Deportivo Alaves": "Alaves",
    "Alavés": "Alaves",
    "Cadiz CF": "Cadiz",
    "Cádiz": "Cadiz",
    "UD Las Palmas": "Las Palmas",
    "Real Valladolid": "Valladolid",
    "RCD Mallorca": "Mallorca",
    "Girona FC": "Girona",
    "CA Osasuna": "Osasuna",
    "Getafe CF": "Getafe",
    "Sevilla FC": "Sevilla",
    "Valencia CF": "Valencia",
    "Villarreal CF": "Villarreal",
    "Real Sociedad": "Sociedad",
    "CD Leganes": "Leganes",
    "Leganés": "Leganes",
}


def safe_read_csv(path):
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except pd.errors.EmptyDataError:
        return pd.DataFrame()


def safe_read_json(path):
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        return {}
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def normalize_team_name(name):
    if pd.isna(name):
        return ""
    s = str(name).strip()
    return ALIASES.get(s, s)


def brier_multiclass(y_true, probs):
    onehot = np.eye(3)[y_true]
    return float(np.mean(np.sum((probs - onehot) ** 2, axis=1)))


def rps_multiclass(y_true, probs):
    onehot = np.eye(3)[y_true]
    cum_p = np.cumsum(probs, axis=1)[:, :2]
    cum_o = np.cumsum(onehot, axis=1)[:, :2]
    return float(np.mean(np.sum((cum_p - cum_o) ** 2, axis=1) / 2.0))


def murphy_binary_decomp(y, p, bins=10):
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    base = y.mean()
    uncertainty = base * (1 - base)
    edges = np.linspace(0, 1, bins + 1)
    bin_idx = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
    reliability = 0.0
    resolution = 0.0
    for b in range(bins):
        mask = bin_idx == b
        n_b = mask.sum()
        if n_b == 0:
            continue
        p_bar = p[mask].mean()
        y_bar = y[mask].mean()
        reliability += (n_b / len(y)) * (p_bar - y_bar) ** 2
        resolution += (n_b / len(y)) * (y_bar - base) ** 2
    bs = np.mean((p - y) ** 2)
    return {
        "brier": float(bs),
        "reliability": float(reliability),
        "resolution": float(resolution),
        "uncertainty": float(uncertainty),
    }


def compute_subgroups(sub_pred):
    groups = {
        "all_matches": pd.Series(True, index=sub_pred.index),
        "quiet_game": sub_pred["quiet_game"],
        "stable_lineup_game": sub_pred["stable_lineup_game"],
        "short_rest_game": sub_pred["short_rest_game"],
        "top_attack_both_available": sub_pred["top_attack_both_available"],
    }

    rows = []
    for name, mask in groups.items():
        sub = sub_pred[mask]
        n = len(sub)
        if n == 0:
            continue
        won = float((sub["called_side"] == sub["FTR"]).mean())
        claimed = float(sub[["p_H_player", "p_D_player", "p_A_player"]].max(axis=1).mean())
        gap = won - claimed
        p = max(min(claimed, 0.99), 0.01)
        needed = float(2.80 * np.sqrt(p * (1 - p) / n))
        callable_flag = (abs(gap) >= needed) and (n >= 30)
        rows.append({
            "group": name,
            "n": int(n),
            "won_rate": won,
            "claimed_rate": claimed,
            "gap": float(gap),
            "needed_floor": needed,
            "status": "CALLABLE" if callable_flag else "TOO SMALL TO CALL",
            "brier": float(sub["brier_player"].mean()),
        })

    out = pd.DataFrame(rows)
    if out.empty:
        return []

    z = out["gap"] / (out["needed_floor"] / 2.80 + 1e-9)
    pvals = 2 * (1 - norm.cdf(np.abs(z)))
    out["p_value_raw"] = pvals

    m = len(pvals)
    if m > 0:
        sorted_idx = np.argsort(pvals)
        sorted_p = pvals[sorted_idx]
        adj = sorted_p * m / np.arange(1, m + 1)
        adj = np.minimum.accumulate(adj[::-1])[::-1]
        adj = np.clip(adj, 0, 1)
        bh = np.empty_like(pvals)
        bh[sorted_idx] = adj
        out["p_value_bh"] = bh
    else:
        out["p_value_bh"] = pvals

    out["significant_bh_0_05"] = out["p_value_bh"] < 0.05
    out["confidence_x_gap"] = np.abs(out["gap"]) / (out["needed_floor"] + 1e-9)
    out = out.sort_values("confidence_x_gap", ascending=False)
    return out.to_dict(orient="records")


def pretty_season(season_str):
    s = str(season_str)
    if len(s) == 4 and s.isdigit():
        return f"20{s[:2]}/20{s[2:]}"
    return s


def build_live_rows(live_df, league_filter=None):
    if live_df is None or live_df.empty:
        return []
    required = {
        "League", "HomeTeam", "AwayTeam", "HomeScore", "AwayScore",
        "Clock", "p_H_live", "p_D_live", "p_A_live", "Called", "CalledProb"
    }
    if not required.issubset(set(live_df.columns)):
        return []

    df = live_df.copy()
    if league_filter:
        df = df[df["League"] == league_filter]
    if df.empty:
        return []

    rows = []
    for _, r in df.iterrows():
        rows.append({
            "League": str(r["League"]),
            "HomeTeam": str(r["HomeTeam"]),
            "AwayTeam": str(r["AwayTeam"]),
            "Clock": str(r["Clock"]),
            "HomeScore": int(float(r["HomeScore"])),
            "AwayScore": int(float(r["AwayScore"])),
            "p_H_pre": round(float(r.get("p_H_pre", 0)) * 100, 1),
            "p_D_pre": round(float(r.get("p_D_pre", 0)) * 100, 1),
            "p_A_pre": round(float(r.get("p_A_pre", 0)) * 100, 1),
            "p_H_live": round(float(r["p_H_live"]) * 100, 1),
            "p_D_live": round(float(r["p_D_live"]) * 100, 1),
            "p_A_live": round(float(r["p_A_live"]) * 100, 1),
            "Called": str(r["Called"]),
            "CalledProb": round(float(r["CalledProb"]) * 100, 1),
            "LineupStatus": str(r.get("LineupStatus", "Not available")),
            "HomeLineup": str(r.get("HomeLineup", "")),
            "AwayLineup": str(r.get("AwayLineup", "")),
            "HomeAttackAvailAdj": round(float(r.get("HomeAttackAvailAdj", 0)), 2),
            "AwayAttackAvailAdj": round(float(r.get("AwayAttackAvailAdj", 0)), 2),
            "HomeEuroDays": int(float(r.get("HomeEuroDays", 30))),
            "AwayEuroDays": int(float(r.get("AwayEuroDays", 30))),
            "HomeEuroLast7": int(float(r.get("HomeEuroLast7", 0))),
            "AwayEuroLast7": int(float(r.get("AwayEuroLast7", 0))),
        })
    return rows


def build_upcoming_rows(upcoming_df, league_filter=None):
    if upcoming_df is None or upcoming_df.empty:
        return []
    required = {
        "Date", "League", "HomeTeam", "AwayTeam",
        "p_H", "p_D", "p_A", "Called", "CalledProb"
    }
    if not required.issubset(set(upcoming_df.columns)):
        return []

    u = upcoming_df.copy()
    if league_filter:
        u = u[u["League"] == league_filter]
    if u.empty:
        return []

    u = u.sort_values(["Date", "League", "HomeTeam"]).head(100)
    rows = []
    for _, r in u.iterrows():
        rows.append({
            "Date": str(r["Date"])[:10],
            "League": str(r["League"]),
            "HomeTeam": str(r["HomeTeam"]),
            "AwayTeam": str(r["AwayTeam"]),
            "p_H": round(float(r["p_H"]) * 100, 1),
            "p_D": round(float(r["p_D"]) * 100, 1),
            "p_A": round(float(r["p_A"]) * 100, 1),
            "Called": str(r["Called"]),
            "CalledProb": round(float(r["CalledProb"]) * 100, 1),
            "HomeElo": int(float(r.get("HomeElo", 1500))),
            "AwayElo": int(float(r.get("AwayElo", 1500))),
            "HomeRest": int(float(r.get("HomeRest", 7))),
            "AwayRest": int(float(r.get("AwayRest", 7))),
            "HomeStability": round(float(r.get("HomeStability", 0.8)), 2),
            "AwayStability": round(float(r.get("AwayStability", 0.8)), 2),
            "HomeEuroDays": int(float(r.get("HomeEuroDays", 30))),
            "AwayEuroDays": int(float(r.get("AwayEuroDays", 30))),
            "HomeEuroLast7": int(float(r.get("HomeEuroLast7", 0))),
            "AwayEuroLast7": int(float(r.get("AwayEuroLast7", 0))),
        })
    return rows


def build_section_data(pred_df, tables_df, upcoming_df, live_df, league_filter=None, season_filter=None):
    df = pred_df.copy()
    if league_filter:
        df = df[df["league"] == league_filter].copy()
    if season_filter:
        df = df[df["season"].astype(str) == str(season_filter)].copy()

    upcoming_rows = build_upcoming_rows(upcoming_df, league_filter=league_filter)
    live_rows = build_live_rows(live_df, league_filter=league_filter)

    if df.empty:
        return {
            "n": 0, "accuracy": 0, "brier_player": 0, "brier_base": 0,
            "rps": 0, "log_loss": 0, "reliability": 0, "resolution": 0,
            "uncertainty": 0, "brier_murphy": 0, "bias": 0,
            "subgroups": [], "tables": [], "upcoming": upcoming_rows,
            "live": live_rows, "logs": []
        }

    y_all = df["outcome_idx"].values
    p_player = df[["p_H_player", "p_D_player", "p_A_player"]].values
    p_base = df[["p_H_base", "p_D_base", "p_A_base"]].values

    acc = float(np.mean(p_player.argmax(axis=1) == y_all))
    brier_player = brier_multiclass(y_all, p_player)
    brier_base = brier_multiclass(y_all, p_base)
    rps = rps_multiclass(y_all, p_player)
    ll = float(log_loss(y_all, np.clip(p_player, 1e-6, 1 - 1e-6), labels=[0, 1, 2]))
    murphy = murphy_binary_decomp((y_all == 0).astype(int), p_player[:, 0])
    bias = float(df["p_H_player"].mean() - (df["FTR"] == "H").mean())

    table_rows = []
    if tables_df is not None and not tables_df.empty:
        t = tables_df.copy()
        if league_filter:
            t = t[t["league"] == league_filter]
        if season_filter:
            t = t[t["season"].astype(str) == str(season_filter)]
        if not t.empty:
            t = t.sort_values(["league", "season", "projected_rank"]).groupby(
                ["league", "season"]
            ).head(20)
            for _, r in t.iterrows():
                lg = str(r["league"])
                sn = str(r["season"])
                tm = str(r["team"])
                table_rows.append({
                    "league": lg,
                    "season": pretty_season(sn),
                    "season_raw": sn,
                    "team": tm,
                    "team_key": f"{lg}|{sn}|{tm}",
                    "projected_rank": int(r["projected_rank"]),
                    "projected_pts_mean": round(float(r["projected_pts_mean"]), 1),
                    "projected_pts_p10": round(float(r.get("projected_pts_p10", 0)), 1),
                    "projected_pts_p90": round(float(r.get("projected_pts_p90", 0)), 1),
                    "actual_rank": int(r["actual_rank"]),
                    "actual_pts": int(r["actual_pts"]),
                })

    recent = df.sort_values("Date", ascending=False).head(150)
    logs = []
    for _, r in recent.iterrows():
        called_side, called_prob = max(
            [("H", r["p_H_player"]), ("D", r["p_D_player"]), ("A", r["p_A_player"])],
            key=lambda x: x[1]
        )
        hit = "✓" if called_side == r["FTR"] else "✗"
        logs.append({
            "date": str(r["Date"])[:10],
            "league": str(r["league"]),
            "season": pretty_season(r["season"]),
            "match": f"{r['HomeTeam']} vs {r['AwayTeam']}",
            "called": f"{called_side} ({called_prob*100:.1f}%)",
            "actual": str(r["FTR"]),
            "hit": hit,
            "brier": round(float(r["brier_player"]), 3),
        })

    return {
        "n": int(len(df)),
        "accuracy": acc,
        "brier_player": brier_player,
        "brier_base": brier_base,
        "rps": rps,
        "log_loss": ll,
        "reliability": murphy["reliability"],
        "resolution": murphy["resolution"],
        "uncertainty": murphy["uncertainty"],
        "brier_murphy": murphy["brier"],
        "bias": bias,
        "subgroups": compute_subgroups(df),
        "tables": table_rows,
        "upcoming": upcoming_rows,
        "live": live_rows,
        "logs": logs,
    }


def build_team_profiles(pred_df, features_df, tables_df, players_df, season_players_map):
    profiles = {}
    if features_df is not None and not features_df.empty:
        f = features_df.copy()
        f["season"] = f["season"].astype(str)
        f["league"] = f["league"].astype(str)
        f["date_key"] = f["Date"].astype(str).str[:10]
        f["HomeTeam"] = f["HomeTeam"].astype(str)
        f["AwayTeam"] = f["AwayTeam"].astype(str)

        p = pred_df.copy()
        p["season"] = p["season"].astype(str)
        p["league"] = p["league"].astype(str)
        p["date_key"] = p["Date"].astype(str).str[:10]
        p["HomeTeam"] = p["HomeTeam"].astype(str)
        p["AwayTeam"] = p["AwayTeam"].astype(str)

        keep_cols = [
            "league", "season", "date_key", "HomeTeam", "AwayTeam",
            "home_elo", "away_elo", "home_rest", "away_rest",
            "home_form5", "away_form5", "home_ppg", "away_ppg",
            "home_gd", "away_gd",
            "home_lineup_stability", "away_lineup_stability",
            "home_attack_availability", "away_attack_availability",
            "home_top_scorer_share", "away_top_scorer_share",
            "home_top_assist_share", "away_top_assist_share",
            "home_minutes_cv", "away_minutes_cv",
            "home_euro_days", "away_euro_days",
            "home_euro_last7", "away_euro_last7",
        ]
        avail = [c for c in keep_cols if c in f.columns]
        merged = p.merge(f[avail], on=["league", "season", "date_key", "HomeTeam", "AwayTeam"], how="left")
    else:
        merged = pred_df.copy()

    proj_map = {}
    if tables_df is not None and not tables_df.empty:
        for _, r in tables_df.iterrows():
            key = f"{str(r['league'])}|{str(r['season'])}|{str(r['team'])}"
            proj_map[key] = {
                "projected_rank": int(r["projected_rank"]),
                "projected_pts_mean": round(float(r["projected_pts_mean"]), 1),
                "projected_pts_p10": round(float(r.get("projected_pts_p10", 0)), 1),
                "projected_pts_p90": round(float(r.get("projected_pts_p90", 0)), 1),
                "actual_rank": int(r["actual_rank"]),
                "actual_pts": int(r["actual_pts"]),
            }

    fpl_by_team = {}
    if players_df is not None and not players_df.empty:
        for _, r in players_df.iterrows():
            t_norm = normalize_team_name(r["team"])
            fpl_by_team.setdefault(t_norm, []).append({
                "player": str(r.get("player", "")),
                "minutes": int(pd.to_numeric(r.get("minutes", 0), errors="coerce") or 0),
                "games": int(pd.to_numeric(r.get("games", 0), errors="coerce") or 0),
                "goals": int(pd.to_numeric(r.get("goals", 0), errors="coerce") or 0),
                "assists": int(pd.to_numeric(r.get("assists", 0), errors="coerce") or 0),
                "availability": round(float(pd.to_numeric(r.get("availability", 1.0), errors="coerce") or 0), 2),
                "goal_share": round(float(pd.to_numeric(r.get("goal_share", 0), errors="coerce") or 0), 3),
                "assist_share": round(float(pd.to_numeric(r.get("assist_share", 0), errors="coerce") or 0), 3),
            })
        for plist in fpl_by_team.values():
            plist.sort(key=lambda x: (x["goals"] * 3 + x["assists"] * 2 + x["minutes"] / 200.0), reverse=True)

    epl_seasons = sorted(merged[merged["league"] == "EPL"]["season"].unique().tolist()) if "league" in merged else []
    current_epl_season = "2627" if "2627" in epl_seasons else (epl_seasons[-1] if epl_seasons else "")

    for (lg, sn), g in merged.groupby(["league", "season"]):
        lg = str(lg)
        sn = str(sn)
        teams = sorted(set(g["HomeTeam"]).union(set(g["AwayTeam"])))
        for team in teams:
            team = str(team)
            home_g = g[g["HomeTeam"] == team]
            away_g = g[g["AwayTeam"] == team]
            all_g = g[(g["HomeTeam"] == team) | (g["AwayTeam"] == team)].copy()
            if all_g.empty:
                continue

            n_matches = len(all_g)
            wins = int((all_g["FTR"].isin(["H", "A"]) & (
                ((all_g["HomeTeam"] == team) & (all_g["FTR"] == "H")) |
                ((all_g["AwayTeam"] == team) & (all_g["FTR"] == "A"))
            )).sum())
            draws = int((all_g["FTR"] == "D").sum())
            losses = n_matches - wins - draws
            actual_pts = wins * 3 + draws

            def col_mean(df1, c1, df2, c2):
                s = pd.concat([
                    df1[c1] if c1 in df1 else pd.Series(dtype=float),
                    df2[c2] if c2 in df2 else pd.Series(dtype=float),
                ]).dropna()
                return float(s.mean()) if len(s) else None

            def col_pct(df1, c1, df2, c2, cond):
                s = pd.concat([
                    df1[c1] if c1 in df1 else pd.Series(dtype=float),
                    df2[c2] if c2 in df2 else pd.Series(dtype=float),
                ]).dropna()
                return round(float(cond(s).mean() * 100), 1) if len(s) else None

            h_prob = home_g["p_H_player"].mean() if len(home_g) else np.nan
            a_prob = away_g["p_A_player"].mean() if len(away_g) else np.nan
            avg_team_win_prob = np.nanmean([h_prob, a_prob])

            key = f"{lg}|{sn}|{team}"
            proj = proj_map.get(key, {})

            matched_players = season_players_map.get(key, [])
            player_source = "Season-specific (Understat/FPL)"

            if not matched_players and lg == "EPL" and sn == str(current_epl_season):
                team_norm = normalize_team_name(team)
                matched_players = fpl_by_team.get(team_norm, [])
                if not matched_players:
                    cand = difflib.get_close_matches(team_norm, list(fpl_by_team.keys()), n=1, cutoff=0.6)
                    if cand:
                        matched_players = fpl_by_team[cand[0]]
                player_source = "FPL-Current"

            if matched_players:
                player_note = f"Season-specific player stats ({player_source}) for {lg} {pretty_season(sn)}."
            else:
                player_note = (
                    f"Individual player lists for {lg} {pretty_season(sn)} were not available from live sources; "
                    "team stability and attack availability are derived from that season's match statistics."
                )

            profiles[key] = {
                "league": lg,
                "season": sn,
                "season_pretty": pretty_season(sn),
                "team": team,
                "n_matches": n_matches,
                "wins": wins,
                "draws": draws,
                "losses": losses,
                "actual_pts": actual_pts,
                "projected_rank": proj.get("projected_rank"),
                "projected_pts_mean": proj.get("projected_pts_mean"),
                "projected_pts_p10": proj.get("projected_pts_p10"),
                "projected_pts_p90": proj.get("projected_pts_p90"),
                "actual_rank": proj.get("actual_rank"),
                "avg_elo": round(col_mean(home_g, "home_elo", away_g, "away_elo") or 0, 1),
                "avg_ppg": round(col_mean(home_g, "home_ppg", away_g, "away_ppg") or 0, 2),
                "avg_gd": round(col_mean(home_g, "home_gd", away_g, "away_gd") or 0, 2),
                "avg_rest": round(col_mean(home_g, "home_rest", away_g, "away_rest") or 7, 1),
                "short_rest_pct": col_pct(home_g, "home_rest", away_g, "away_rest", lambda s: s <= 4),
                "avg_lineup_stability": round(col_mean(home_g, "home_lineup_stability", away_g, "away_lineup_stability") or 0.75, 3),
                "avg_attack_availability": round(col_mean(home_g, "home_attack_availability", away_g, "away_attack_availability") or 0.70, 3),
                "avg_top_scorer_share": round(col_mean(home_g, "home_top_scorer_share", away_g, "away_top_scorer_share") or 0.30, 3),
                "avg_top_assist_share": round(col_mean(home_g, "home_top_assist_share", away_g, "away_top_assist_share") or 0.20, 3),
                "avg_minutes_cv": round(col_mean(home_g, "home_minutes_cv", away_g, "away_minutes_cv") or 0.22, 3),
                "avg_euro_days": round(col_mean(home_g, "home_euro_days", away_g, "away_euro_days") or 30, 1),
                "avg_euro_last7": round(col_mean(home_g, "home_euro_last7", away_g, "away_euro_last7") or 0, 2),
                "avg_win_prob": round(float(avg_team_win_prob), 3) if not np.isnan(avg_team_win_prob) else None,
                "team_brier": round(float(all_g["brier_player"].mean()), 4) if "brier_player" in all_g else None,
                "players": matched_players[:8],
                "player_note": player_note,
                "player_source": player_source,
            }
    return profiles


def build_dashboard():
    pred = safe_read_csv("outputs/backtest_predictions.csv")
    if pred.empty:
        raise RuntimeError("outputs/backtest_predictions.csv is empty. Run model.py first.")

    pred["season"] = pred["season"].astype(str)
    pred["league"] = pred["league"].astype(str)

    features_df = safe_read_csv("data/features.csv")
    players_df = safe_read_csv("data/fpl_players_current.csv")
    upcoming_df = safe_read_csv("outputs/upcoming_predictions.csv")
    live_df = safe_read_csv("outputs/live_predictions.csv")
    tables = safe_read_csv("outputs/table_projections.csv")
    season_players_map = safe_read_json("data/season_players.json")

    if not tables.empty:
        tables["season"] = tables["season"].astype(str)
        tables["league"] = tables["league"].astype(str)

    team_profiles = build_team_profiles(pred, features_df, tables, players_df, season_players_map)

    all_seasons = sorted(pred["season"].unique().tolist())
    seasons_by_league = {
        "All": all_seasons,
        "EPL": sorted(pred[pred["league"] == "EPL"]["season"].unique().tolist()),
        "LaLiga": sorted(pred[pred["league"] == "LaLiga"]["season"].unique().tolist()),
    }
    season_labels = {s: pretty_season(s) for s in all_seasons}

    dash_data = {}
    for lg in [None, "EPL", "LaLiga"]:
        lg_key = lg if lg else "All"
        for sn in [None] + seasons_by_league[lg_key]:
            sn_key = sn if sn else "All"
            key = f"{lg_key}|{sn_key}"
            dash_data[key] = build_section_data(
                pred, tables, upcoming_df, live_df,
                league_filter=lg, season_filter=sn
            )

    data_json = json.dumps(dash_data).replace("</", "<\\/")
    profiles_json = json.dumps(team_profiles).replace("</", "<\\/")
    seasons_json = json.dumps(seasons_by_league)
    labels_json = json.dumps(season_labels)

    html = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Sharpz Football Performance</title>
<style>
  body { background:#0b0d10; color:#e6e8eb; font-family:system-ui,-apple-system,sans-serif; margin:40px auto; max-width:1180px; padding:0 20px; }
  .header-row { display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:12px; }
  h1 { font-size:32px; margin:0; }
  .subtitle { color:#8b97a5; margin:6px 0 24px; }
  .filter-box { background:#14181d; border:1px solid #232a32; border-radius:10px; padding:10px 14px; display:flex; align-items:center; gap:14px; flex-wrap:wrap; }
  select, input[type="text"] { background:#0b0d10; color:#e6e8eb; border:1px solid #3a4654; border-radius:8px; padding:8px 12px; font-size:14px; }
  select { cursor:pointer; font-size:15px; }
  .filter-group { display:flex; align-items:center; gap:8px; }
  .filter-label { color:#9fb3c8; font-weight:600; font-size:14px; }

  h2 {
    margin: 28px 0 8px;
    font-size: 20px;
    color: #9fb3c8;
    position: sticky;
    top: 0;
    background: #0b0d10;
    z-index: 30;
    padding: 12px 0 8px;
    border-bottom: 1px solid #1b2229;
  }

  .grid { display:grid; grid-template-columns:repeat(4,1fr); gap:16px; margin:20px 0; }
  .card { background:#14181d; border:1px solid #232a32; border-radius:10px; padding:16px; }
  .label { font-size:12px; color:#8b97a5; text-transform:uppercase; letter-spacing:.06em; }
  .value { font-size:26px; font-weight:700; margin-top:6px; }

  .table-wrap {
    max-height: 480px;
    overflow-y: auto;
    border-radius: 10px;
    border: 1px solid #232a32;
    margin-top: 10px;
    background: #14181d;
    position: relative;
  }
  table { width: 100%; border-collapse: separate; border-spacing: 0; background: #14181d; }
  th, td { padding: 9px 12px; text-align: left; font-size: 14px; }
  td { border-bottom: 1px solid #232a32; }
  thead th {
    position: sticky;
    top: 0;
    z-index: 10;
    background: #1a2027;
    color: #cbd5e1;
    font-weight: 600;
    border-bottom: 1px solid #2b3540;
    box-shadow: 0 1px 0 #2b3540;
  }
  tr.muted td { color:#6c7783; }
  .banner { background:#1f1710; border:1px solid #7a4b12; color:#f4c27a; padding:14px 16px; border-radius:10px; margin-top:28px; }
  .ok { color:#6ee7b7; }
  .muted-badge { color:#9ca3af; }

  .team-link { color: #7dd3fc; text-decoration: none; font-weight: 600; cursor: pointer; }
  .team-link:hover { text-decoration: underline; color: #bae6fd; }

  .live-title {
    color: #ff6b6b !important;
    border-bottom-color: #4a1a1a !important;
    display: flex;
    align-items: center;
    gap: 10px;
  }
  .live-dot {
    width: 10px;
    height: 10px;
    border-radius: 50%;
    background: #ff3b3b;
    display: inline-block;
    box-shadow: 0 0 8px #ff3b3b;
    animation: pulse 1.2s infinite;
  }
  @keyframes pulse {
    0% { opacity: 1; transform: scale(1); }
    50% { opacity: 0.4; transform: scale(1.25); }
    100% { opacity: 1; transform: scale(1); }
  }
  .live-wrap { border-color: #5a2020 !important; }

  .modal-backdrop {
    display: none;
    position: fixed;
    inset: 0;
    background: rgba(0,0,0,0.75);
    z-index: 100;
    align-items: center;
    justify-content: center;
    padding: 20px;
  }
  .modal-backdrop.open { display: flex; }
  .modal {
    background: #11161c;
    border: 1px solid #2b3540;
    border-radius: 14px;
    max-width: 920px;
    width: 100%;
    max-height: 88vh;
    overflow-y: auto;
    padding: 24px;
    box-shadow: 0 20px 50px rgba(0,0,0,0.6);
  }
  .modal-header {
    display: flex;
    justify-content: space-between;
    align-items: flex-start;
    border-bottom: 1px solid #232a32;
    padding-bottom: 14px;
    margin-bottom: 18px;
  }
  .modal-title { font-size: 24px; font-weight: 700; margin: 0; }
  .modal-sub { color: #8b97a5; font-size: 14px; margin-top: 4px; }
  .close-btn {
    background: #1e2630;
    color: #e6e8eb;
    border: 1px solid #3a4654;
    border-radius: 8px;
    padding: 6px 12px;
    cursor: pointer;
    font-size: 14px;
  }
  .close-btn:hover { background: #2b3644; }
  .modal-grid { display:grid; grid-template-columns:repeat(4,1fr); gap:12px; margin:14px 0; }
  .mini-card { background:#161c23; border:1px solid #232a32; border-radius:10px; padding:12px; }
  .mini-label { font-size:11px; color:#8b97a5; text-transform:uppercase; }
  .mini-val { font-size:20px; font-weight:700; margin-top:4px; }
  .note-box { background:#161f29; border:1px solid #2a3a4a; color:#b7c9da; padding:10px 12px; border-radius:8px; font-size:13px; margin:12px 0; }
  .how-box { background:#14181d; border:1px solid #232a32; border-radius:10px; padding:14px; font-size:13.5px; color:#c9d3dd; line-height:1.55; }
</style>
</head>
<body>

<div class="header-row">
  <div>
    <h1>Sharpz Football Performance</h1>
    <div class="subtitle">EPL &amp; La Liga — Ranking + Player Stability + European Fatigue Model (walk-forward, out-of-sample). Click any team name or search for full breakdown.</div>
  </div>
  <div class="filter-box">
    <div class="filter-group">
      <label class="filter-label" for="leagueSelect">League:</label>
      <select id="leagueSelect">
        <option value="All">All (EPL + La Liga)</option>
        <option value="EPL">EPL</option>
        <option value="LaLiga">La Liga</option>
      </select>
    </div>
    <div class="filter-group">
      <label class="filter-label" for="seasonSelect">Season:</label>
      <select id="seasonSelect">
        <option value="All">All Seasons</option>
      </select>
    </div>
    <div class="filter-group">
      <label class="filter-label" for="teamSearch">Team:</label>
      <input id="teamSearch" type="text" list="allTeamsList" placeholder="Search team (e.g. Chelsea)..." style="width:190px;" autocomplete="off">
      <datalist id="allTeamsList"></datalist>
      <button id="clearTeamBtn" class="close-btn" style="padding:6px 10px;font-size:12px;" onclick="clearTeamFilter()">Clear</button>
    </div>
    <div class="filter-group" style="margin-left:auto;">
      <a href="index.html" style="color:#7dd3fc;text-decoration:none;font-size:14px;font-weight:600;">← Tonight's Board</a>
    </div>
  </div>
</div>

<div class="grid">
  <div class="card"><div class="label">Matches (OOS)</div><div class="value" id="kpi-n">–</div></div>
  <div class="card"><div class="label">Accuracy</div><div class="value" id="kpi-acc">–</div></div>
  <div class="card"><div class="label">Brier (Player)</div><div class="value" id="kpi-brier-player">–</div></div>
  <div class="card"><div class="label">Brier (Baseline)</div><div class="value" id="kpi-brier-base">–</div></div>
</div>

<div class="grid">
  <div class="card"><div class="label">RPS</div><div class="value" id="kpi-rps">–</div></div>
  <div class="card"><div class="label">Log Loss</div><div class="value" id="kpi-ll">–</div></div>
  <div class="card"><div class="label">Reliability</div><div class="value" id="kpi-rel">–</div></div>
  <div class="card"><div class="label">Resolution</div><div class="value" id="kpi-res">–</div></div>
</div>

<h2>Murphy Decomposition (Home Win)</h2>
<p id="murphy-text" style="color:#c9d3dd;font-size:15px;"></p>

<div id="teamFocusBar" style="display:none; background:#14181d; border:1px solid #2a3a4a; border-radius:10px; padding:12px 16px; margin-top:20px; align-items:center; justify-content:space-between; gap:12px; flex-wrap:wrap;">
  <div>
    <strong id="teamFocusBarTitle" style="color:#7dd3fc;font-size:16px;"></strong>
    <span id="teamFocusBarStats" style="color:#8b97a5;font-size:13px;margin-left:10px;"></span>
  </div>
  <button class="close-btn" onclick="openFilteredTeamModal()" style="border-color:#3a5a78;color:#bae6fd;">Open Full Team Breakdown</button>
</div>

<div id="live-section">
  <h2 class="live-title"><span class="live-dot"></span> LIVE NOW — Dynamic Live Predictions &amp; Lineups</h2>
  <div class="table-wrap live-wrap">
    <table>
      <thead>
        <tr>
          <th>League</th><th>Match</th><th>Score</th><th>Clock</th>
          <th>Pre-Match (H / D / A)</th><th>Live Adjusted (H / D / A)</th>
          <th>Live Call</th><th>Lineup Status</th><th>Lineups (H / A)</th><th>Avail Adj (H/A)</th>
        </tr>
      </thead>
      <tbody id="live-body"></tbody>
    </table>
  </div>
</div>

<h2>Upcoming Fixtures &amp; Model Predictions</h2>
<div class="table-wrap">
<table>
<thead>
<tr><th>Date</th><th>League</th><th>Fixture</th><th>Home %</th><th>Draw %</th><th>Away %</th><th>Called</th><th>Elo (H/A)</th><th>Rest (H/A)</th><th>Stability (H/A)</th><th>Euro Load (H/A)</th></tr>
</thead>
<tbody id="upcoming-body"></tbody>
</table>
</div>

<h2>Where It Is Sharpest / Too Small To Call</h2>
<div class="table-wrap">
<table>
<thead>
<tr><th>Group</th><th>N</th><th>Won Rate</th><th>Claimed</th><th>Gap</th><th>NEEDED</th><th>Status</th></tr>
</thead>
<tbody id="subgroup-body"></tbody>
</table>
</div>

<h2>Projected vs Actual Table (Top 20 per Season) — Click a Team</h2>
<div class="table-wrap">
<table>
<thead>
<tr><th>League/Season</th><th>Proj Rank</th><th>Team</th><th>Proj Pts</th><th>Actual Rank</th><th>Actual Pts</th></tr>
</thead>
<tbody id="tables-body"></tbody>
</table>
</div>

<h2>Recent Prediction Audit Log</h2>
<div class="table-wrap">
<table>
<thead>
<tr><th>Date</th><th>League</th><th>Season</th><th>Match</th><th>Called</th><th>Actual</th><th>Hit</th><th>Brier</th></tr>
</thead>
<tbody id="logs-body"></tbody>
</table>
</div>

<div class="banner">
  Most of what we test will not survive a proper null. A clean negative is worth more than a result you cannot defend.
</div>

<div class="modal-backdrop" id="teamModalBackdrop" onclick="if(event.target===this) closeTeamModal()">
  <div class="modal">
    <div class="modal-header">
      <div>
        <h3 class="modal-title" id="modal-title">Team</h3>
        <div class="modal-sub" id="modal-sub"></div>
      </div>
      <button class="close-btn" onclick="closeTeamModal()">Close ✕</button>
    </div>
    <div id="modal-content"></div>
  </div>
</div>

<script>
const DASH_DATA = __DATA_JSON__;
const TEAM_PROFILES = __PROFILES_JSON__;
const SEASONS_BY_LEAGUE = __SEASONS_JSON__;
const SEASON_LABELS = __LABELS_JSON__;

const leagueSelect = document.getElementById("leagueSelect");
const seasonSelect = document.getElementById("seasonSelect");
const teamSearchInput = document.getElementById("teamSearch");

let currentTeamQuery = "";
let matchedTeamKeys = [];

function fmt(v, dec=2, suffix="") {
  if (v === null || v === undefined || Number.isNaN(Number(v))) return "–";
  return Number(v).toFixed(dec) + suffix;
}

function escapeHtml(s) {
  return String(s ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

(function populateTeamList() {
  const names = new Set();
  Object.values(TEAM_PROFILES).forEach(p => { if (p && p.team) names.add(p.team); });
  const dl = document.getElementById("allTeamsList");
  if (dl) {
    dl.innerHTML = Array.from(names).sort().map(t => '<option value="' + escapeHtml(t) + '"></option>').join('');
  }
})();

function clearTeamFilter() {
  currentTeamQuery = "";
  if (teamSearchInput) teamSearchInput.value = "";
  applyFilter();
}

function findMatchingProfiles(q) {
  const s = q.trim().toLowerCase();
  if (!s) return [];
  const lg = leagueSelect.value;
  const sn = seasonSelect.value;
  const matches = [];
  Object.keys(TEAM_PROFILES).forEach(k => {
    const p = TEAM_PROFILES[k];
    if (!p) return;
    const tname = String(p.team || "").toLowerCase();
    if (tname.includes(s) || s.includes(tname)) {
      if (lg !== "All" && p.league !== lg) return;
      if (sn !== "All" && String(p.season) !== String(sn)) return;
      matches.push({ key: k, p });
    }
  });
  matches.sort((a, b) => String(b.p.season).localeCompare(String(a.p.season)));
  return matches;
}

function openFilteredTeamModal() {
  if (matchedTeamKeys.length > 0) {
    openTeamModal(matchedTeamKeys[0]);
  }
}

function openTeamModal(key) {
  const p = TEAM_PROFILES[key];
  if (!p) return;

  document.getElementById("modal-title").textContent = p.team;
  document.getElementById("modal-sub").textContent =
    p.league + " · Season " + p.season_pretty + " · " + p.n_matches + " backtested matches";

  const playersHtml = (p.players && p.players.length > 0)
    ? `
      <h4 style="margin:18px 0 8px;color:#9fb3c8;">Squad / Top Attacking Players</h4>
      <table>
        <thead>
          <tr><th>Player</th><th>Min</th><th>Goals</th><th>Assists</th><th>Goal Share</th><th>Assist Share</th><th>Availability</th></tr>
        </thead>
        <tbody>
          ${p.players.map(pl => `
            <tr>
              <td><strong>${escapeHtml(pl.player)}</strong></td>
              <td>${pl.minutes}</td>
              <td>${pl.goals}</td>
              <td>${pl.assists}</td>
              <td>${(pl.goal_share * 100).toFixed(1)}%</td>
              <td>${(pl.assist_share * 100).toFixed(1)}%</td>
              <td>${(pl.availability * 100).toFixed(0)}%</td>
            </tr>
          `).join("")}
        </tbody>
      </table>
    `
    : `<div class="note-box"><strong>Player list not available for this selection.</strong> ${escapeHtml(p.player_note)}</div>`;

  const modalHtml = `
    <div class="modal-grid">
      <div class="mini-card"><div class="mini-label">Projected Rank</div><div class="mini-val">${p.projected_rank ?? "–"}</div></div>
      <div class="mini-card"><div class="mini-label">Projected Pts (P10–P90)</div><div class="mini-val">${fmt(p.projected_pts_mean, 1)} <span style="font-size:13px;color:#8b97a5;">(${fmt(p.projected_pts_p10,0)}–${fmt(p.projected_pts_p90,0)})</span></div></div>
      <div class="mini-card"><div class="mini-label">Actual Rank / Pts</div><div class="mini-val">${p.actual_rank ?? "–"} / ${p.actual_pts}</div></div>
      <div class="mini-card"><div class="mini-label">Record (W-D-L)</div><div class="mini-val">${p.wins}–${p.draws}–${p.losses}</div></div>
    </div>
    <h4 style="margin:18px 0 8px;color:#9fb3c8;">Team Ranking, Player-Stability &amp; European Fatigue Inputs (Averages)</h4>
    <table>
      <thead><tr><th>Feature</th><th>Value</th><th>How It Is Used in the Model</th></tr></thead>
      <tbody>
        <tr><td>Elo Rating (avg)</td><td>${fmt(p.avg_elo, 1)}</td><td>Strength rating updated after every match; home side gets +60 Elo advantage</td></tr>
        <tr><td>Points Per Game (avg)</td><td>${fmt(p.avg_ppg, 2)}</td><td>Current-season ranking proxy</td></tr>
        <tr><td>Goal Difference / game</td><td>${fmt(p.avg_gd, 2)}</td><td>Attack minus defense strength per match</td></tr>
        <tr><td>Rest Days (avg)</td><td>${fmt(p.avg_rest, 1)} days</td><td>Fatigue feature; ${fmt(p.short_rest_pct, 1)}% of matches had ≤4 days rest</td></tr>
        <tr><td>European Days Since Last Match (avg)</td><td>${fmt(p.avg_euro_days, 1)}</td><td>UEFA CL/EL/ECL midweek rest; lower = more congested</td></tr>
        <tr><td>European Matches Last 7 Days (avg)</td><td>${fmt(p.avg_euro_last7, 2)}</td><td>Midweek load / rotation risk</td></tr>
        <tr><td>Lineup Stability</td><td>${fmt(p.avg_lineup_stability, 3)}</td><td>1 − CV of top-5 players' minutes; higher = more predictable XI</td></tr>
        <tr><td>Attack Availability</td><td>${fmt(p.avg_attack_availability, 3)}</td><td>Goal-share weighted availability of key attackers</td></tr>
        <tr><td>Top Scorer Share</td><td>${fmt(p.avg_top_scorer_share, 3)}</td><td>Share of team goals from top scorer</td></tr>
        <tr><td>Top Assist Share</td><td>${fmt(p.avg_top_assist_share, 3)}</td><td>Share of team assists from top provider</td></tr>
        <tr><td>Minutes CV (top 5)</td><td>${fmt(p.avg_minutes_cv, 3)}</td><td>Rotation volatility</td></tr>
        <tr><td>Avg Team Win Prob</td><td>${fmt(p.avg_win_prob, 3)}</td><td>Mean calibrated probability assigned to this team to win</td></tr>
        <tr><td>Team Brier Score</td><td>${fmt(p.team_brier, 4)}</td><td>Multi-class Brier across this team's out-of-sample matches</td></tr>
      </tbody>
    </table>
    ${playersHtml}
    <h4 style="margin:18px 0 8px;color:#9fb3c8;">How the Projection Was Calculated</h4>
    <div class="how-box">
      <ol style="margin:0;padding-left:18px;">
        <li><strong>Pre-match feature build (no leakage):</strong> Before each match week, we compute Elo ratings, current-season PPG and Goal Difference, rolling 5-match form, rest days, European fatigue (days since UCL/UEL/UECL, games in last 7/14 days, midweek flag), and season-specific player-stability features.</li>
        <li><strong>Walk-forward probability model:</strong> HistGradientBoostingClassifier is fit only on matches strictly before the target week and predicts Win / Draw / Away probabilities (<code>p_H</code>, <code>p_D</code>, <code>p_A</code>).</li>
        <li><strong>Monte Carlo table simulation:</strong> Remaining fixtures are simulated 2,000 times by sampling Win/Draw/Loss outcomes from those calibrated probabilities, awarding 3/1/0 points per match.</li>
        <li><strong>Projected points &amp; rank:</strong> The team's mean simulated points (with P10–P90 interval) determine its projected league rank, compared directly against actual final rank and points.</li>
      </ol>
    </div>
  `;
  document.getElementById("modal-content").innerHTML = modalHtml;
  document.getElementById("teamModalBackdrop").classList.add("open");
}

function closeTeamModal() {
  document.getElementById("teamModalBackdrop").classList.remove("open");
}

function populateSeasons(leagueKey) {
  const current = seasonSelect.value;
  seasonSelect.innerHTML = '<option value="All">All Seasons</option>';
  const list = SEASONS_BY_LEAGUE[leagueKey] || [];
  for (const s of list) {
    const opt = document.createElement("option");
    opt.value = s;
    opt.textContent = SEASON_LABELS[s] || s;
    seasonSelect.appendChild(opt);
  }
  if (Array.from(seasonSelect.options).some(o => o.value === current)) {
    seasonSelect.value = current;
  } else {
    seasonSelect.value = "All";
  }
}

function applyFilter() {
  const lg = leagueSelect.value;
  const sn = seasonSelect.value;
  const key = lg + "|" + sn;
  const d = DASH_DATA[key] || DASH_DATA["All|All"];
  currentTeamQuery = (teamSearchInput ? teamSearchInput.value : "").trim().toLowerCase();

  document.getElementById("kpi-n").textContent = d.n;
  document.getElementById("kpi-acc").textContent = (d.accuracy * 100).toFixed(1) + "%";
  document.getElementById("kpi-brier-player").textContent = d.brier_player.toFixed(4);
  document.getElementById("kpi-brier-base").textContent = d.brier_base.toFixed(4);
  document.getElementById("kpi-rps").textContent = d.rps.toFixed(4);
  document.getElementById("kpi-ll").textContent = d.log_loss.toFixed(4);
  document.getElementById("kpi-rel").textContent = d.reliability.toFixed(4);
  document.getElementById("kpi-res").textContent = d.resolution.toFixed(4);

  document.getElementById("murphy-text").textContent =
    "BS = Reliability − Resolution + Uncertainty → " +
    d.brier_murphy.toFixed(4) + " = " +
    d.reliability.toFixed(4) + " − " +
    d.resolution.toFixed(4) + " + " +
    d.uncertainty.toFixed(4) + "; bias " +
    (d.bias >= 0 ? "+" : "") + d.bias.toFixed(3);

  // Team focus bar
  const bar = document.getElementById("teamFocusBar");
  const barTitle = document.getElementById("teamFocusBarTitle");
  const barStats = document.getElementById("teamFocusBarStats");
  const matchedProfiles = findMatchingProfiles(currentTeamQuery);
  matchedTeamKeys = matchedProfiles.map(m => m.key);

  if (currentTeamQuery && matchedProfiles.length > 0) {
    const mp = matchedProfiles[0].p;
    bar.style.display = "flex";
    barTitle.textContent = mp.team + " · " + mp.league + " " + mp.season_pretty;
    barStats.textContent =
      "Proj #" + (mp.projected_rank ?? "–") + " (" + fmt(mp.projected_pts_mean, 1) + " pts) · " +
      "Actual #" + (mp.actual_rank ?? "–") + " (" + mp.actual_pts + " pts) · " +
      "W-D-L " + mp.wins + "–" + mp.draws + "–" + mp.losses + " · " +
      "Brier " + fmt(mp.team_brier, 3);
  } else if (currentTeamQuery) {
    bar.style.display = "flex";
    barTitle.textContent = 'No exact match for "' + currentTeamQuery + '" in this league/season filter';
    barStats.textContent = "Try 'All' league/season or check spelling.";
  } else {
    bar.style.display = "none";
  }

  const matchTeam = (text) => {
    if (!currentTeamQuery) return true;
    return String(text || "").toLowerCase().includes(currentTeamQuery);
  };

  // LIVE NOW SECTION
  const liveBody = document.getElementById("live-body");
  liveBody.innerHTML = "";
  const liveRows = (d.live || []).filter(r => matchTeam(r.HomeTeam) || matchTeam(r.AwayTeam));
  if (liveRows.length > 0) {
    for (const r of liveRows) {
      const tr = document.createElement("tr");
      const lh = r.HomeLineup ? r.HomeLineup : "—";
      const la = r.AwayLineup ? r.AwayLineup : "—";
      tr.innerHTML =
        "<td>" + escapeHtml(r.League) + "</td>" +
        "<td><strong>" + escapeHtml(r.HomeTeam) + "</strong> vs <strong>" + escapeHtml(r.AwayTeam) + "</strong></td>" +
        "<td style='font-size:18px;font-weight:700;color:#ff6b6b;'>" + r.HomeScore + " – " + r.AwayScore + "</td>" +
        "<td style='color:#ffb347;font-weight:600;'>" + escapeHtml(r.Clock) + "</td>" +
        "<td>" + r.p_H_pre.toFixed(1) + "% / " + r.p_D_pre.toFixed(1) + "% / " + r.p_A_pre.toFixed(1) + "%</td>" +
        "<td><strong>" + r.p_H_live.toFixed(1) + "% / " + r.p_D_live.toFixed(1) + "% / " + r.p_A_live.toFixed(1) + "%</strong></td>" +
        "<td><strong>" + escapeHtml(r.Called) + "</strong> (" + r.CalledProb.toFixed(1) + "%)</td>" +
        "<td>" + escapeHtml(r.LineupStatus || "Not available") + "</td>" +
        '<td title="' + escapeHtml(lh) + '"><strong>H:</strong> ' + escapeHtml(lh.slice(0, 50)) + (lh.length > 50 ? '…' : '') +
        '<br><span title="' + escapeHtml(la) + '"><strong>A:</strong> ' + escapeHtml(la.slice(0, 50)) + (la.length > 50 ? '…' : '') + '</span></td>' +
        "<td>" + (r.HomeAttackAvailAdj || 0).toFixed(2) + " / " + (r.AwayAttackAvailAdj || 0).toFixed(2) + "</td>";
      liveBody.appendChild(tr);
    }
  } else {
    liveBody.innerHTML = '<tr><td colspan="10" style="color:#8b97a5;">No live EPL / La Liga match matching filter right now. Run <code>python fetch_live.py</code> while an EPL/La Liga match is in progress. (Cup/Championship teams like Hull City are not in the EPL/La Liga dataset and are skipped.)</td></tr>';
  }

  // UPCOMING FIXTURES
  const upBody = document.getElementById("upcoming-body");
  upBody.innerHTML = "";
  const upRows = (d.upcoming || []).filter(r => matchTeam(r.HomeTeam) || matchTeam(r.AwayTeam));
  if (upRows.length === 0) {
    upBody.innerHTML = '<tr><td colspan="11">No upcoming fixtures matching filter right now.</td></tr>';
  } else {
    for (const r of upRows) {
      const tr = document.createElement("tr");
      tr.innerHTML =
        "<td>" + escapeHtml(r.Date) + "</td>" +
        "<td>" + escapeHtml(r.League) + "</td>" +
        "<td><strong>" + escapeHtml(r.HomeTeam) + "</strong> vs <strong>" + escapeHtml(r.AwayTeam) + "</strong></td>" +
        "<td>" + r.p_H.toFixed(1) + "%</td>" +
        "<td>" + r.p_D.toFixed(1) + "%</td>" +
        "<td>" + r.p_A.toFixed(1) + "%</td>" +
        "<td><strong>" + escapeHtml(r.Called) + "</strong> (" + r.CalledProb.toFixed(1) + "%)</td>" +
        "<td>" + r.HomeElo + " / " + r.AwayElo + "</td>" +
        "<td>" + r.HomeRest + "d / " + r.AwayRest + "d</td>" +
        "<td>" + r.HomeStability.toFixed(2) + " / " + r.AwayStability.toFixed(2) + "</td>" +
        "<td>" + r.HomeEuroDays + "d (" + r.HomeEuroLast7 + ") / " + r.AwayEuroDays + "d (" + r.AwayEuroLast7 + ")</td>";
      upBody.appendChild(tr);
    }
  }

  // SUBGROUPS
  const sgBody = document.getElementById("subgroup-body");
  sgBody.innerHTML = "";
  if (!d.subgroups || d.subgroups.length === 0) {
    sgBody.innerHTML = '<tr><td colspan="7">No subgroup rows</td></tr>';
  } else {
    for (const r of d.subgroups) {
      const tr = document.createElement("tr");
      if (r.status !== "CALLABLE") tr.className = "muted";
      tr.innerHTML =
        "<td>" + escapeHtml(r.group) + "</td>" +
        "<td>" + r.n + "</td>" +
        "<td>" + (r.won_rate * 100).toFixed(1) + "%</td>" +
        "<td>" + (r.claimed_rate * 100).toFixed(1) + "%</td>" +
        "<td>" + (r.gap >= 0 ? "+" : "") + (r.gap * 100).toFixed(1) + " pts</td>" +
        "<td>±" + (r.needed_floor * 100).toFixed(1) + " pts</td>" +
        '<td class="' + (r.status === "CALLABLE" ? "ok" : "muted-badge") + '">' + escapeHtml(r.status) + "</td>";
      sgBody.appendChild(tr);
    }
  }

  // PROJECTED TABLE
  const tbBody = document.getElementById("tables-body");
  tbBody.innerHTML = "";
  const tableRows = (d.tables || []).filter(r => matchTeam(r.team));
  if (tableRows.length === 0) {
    tbBody.innerHTML = '<tr><td colspan="6">No table projections available for this filter.</td></tr>';
  } else {
    for (const r of tableRows) {
      const tr = document.createElement("tr");
      tr.innerHTML =
        "<td>" + escapeHtml(r.league) + " " + escapeHtml(r.season) + "</td>" +
        "<td>" + r.projected_rank + "</td>" +
        '<td><a class="team-link" href="#" data-team-key="' + escapeHtml(r.team_key) + '" onclick="openTeamModal(this.dataset.teamKey); return false;">' + escapeHtml(r.team) + '</a></td>' +
        "<td>" + r.projected_pts_mean + "</td>" +
        "<td>" + r.actual_rank + "</td>" +
        "<td>" + r.actual_pts + "</td>";
      tbBody.appendChild(tr);
    }
  }

  // LOGS
  const logBody = document.getElementById("logs-body");
  logBody.innerHTML = "";
  const logRows = (d.logs || []).filter(r => matchTeam(r.match));
  if (logRows.length === 0) {
    logBody.innerHTML = '<tr><td colspan="8">No prediction logs for this filter.</td></tr>';
  } else {
    for (const r of logRows) {
      const tr = document.createElement("tr");
      tr.innerHTML =
        "<td>" + escapeHtml(r.date) + "</td>" +
        "<td>" + escapeHtml(r.league) + "</td>" +
        "<td>" + escapeHtml(r.season) + "</td>" +
        "<td>" + escapeHtml(r.match) + "</td>" +
        "<td>" + escapeHtml(r.called) + "</td>" +
        "<td>" + escapeHtml(r.actual) + "</td>" +
        "<td>" + escapeHtml(r.hit) + "</td>" +
        "<td>" + r.brier + "</td>";
      logBody.appendChild(tr);
    }
  }
}

leagueSelect.addEventListener("change", () => {
  populateSeasons(leagueSelect.value);
  applyFilter();
});
seasonSelect.addEventListener("change", applyFilter);
if (teamSearchInput) {
  teamSearchInput.addEventListener("input", applyFilter);
}

populateSeasons("All");
applyFilter();
</script>
</body>
</html>"""

    html = (
        html.replace("__DATA_JSON__", data_json)
            .replace("__PROFILES_JSON__", profiles_json)
            .replace("__SEASONS_JSON__", seasons_json)
            .replace("__LABELS_JSON__", labels_json)
    )

    with open("performance.html", "w", encoding="utf-8") as f:
        f.write(html)
    print("[saved] performance.html with team search + live lineups + European fatigue")


if __name__ == "__main__":
    build_dashboard()