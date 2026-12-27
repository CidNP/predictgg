import os
import difflib
import numpy as np
import pandas as pd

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


def normalize_team(name, known_set):
    if pd.isna(name):
        return ""
    s = str(name).strip()
    if s in known_set:
        return s
    if s in ALIASES and ALIASES[s] in known_set:
        return ALIASES[s]
    cand = difflib.get_close_matches(s, list(known_set), n=1, cutoff=0.55)
    return cand[0] if cand else s


def build_euro_dates(matches_df, euro_csv="data/european_matches.csv"):
    known = set(matches_df["HomeTeam"].astype(str)).union(set(matches_df["AwayTeam"].astype(str)))
    euro_dates = {}
    if os.path.exists(euro_csv):
        e = pd.read_csv(euro_csv)
        if not e.empty and "Date" in e.columns:
            e["Date"] = pd.to_datetime(e["Date"], errors="coerce")
            e = e.dropna(subset=["Date"])
            for _, r in e.iterrows():
                for raw in (r.get("HomeTeam"), r.get("AwayTeam")):
                    t = normalize_team(raw, known)
                    if t in known:
                        euro_dates.setdefault(t, []).append(r["Date"])
    for t in euro_dates:
        euro_dates[t] = sorted(euro_dates[t])
    return euro_dates


def euro_stats_for_team(team, ref_date, euro_dates):
    dates = euro_dates.get(team, [])
    prior = [d for d in dates if d < ref_date]
    if not prior:
        return 30, 0, 0, 0
    last = prior[-1]
    days = max(0, min((ref_date - last).days, 30))
    last7 = sum(1 for d in prior if 0 < (ref_date - d).days <= 7)
    last14 = sum(1 for d in prior if 0 < (ref_date - d).days <= 14)
    midweek = 1 if days <= 4 else 0
    return days, last7, last14, midweek


def compute_elo_and_rolling(df, k=20, home_adv=60):
    df = df.copy()
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df = df.dropna(subset=["Date"]).sort_values(["Date", "league", "HomeTeam"]).reset_index(drop=True)

    euro_dates = build_euro_dates(df)

    elo = {}
    last_date = {}
    last5 = {}
    season_pts = {}
    rows = []

    for _, r in df.iterrows():
        lg = str(r["league"])
        season = str(r["season"])
        h = str(r["HomeTeam"])
        a = str(r["AwayTeam"])
        date = r["Date"]

        for t in (h, a):
            elo.setdefault((lg, t), 1500.0)
            last5.setdefault((lg, t), [])
            season_pts.setdefault((lg, season, t), {"pts": 0, "gf": 0, "ga": 0, "played": 0})

        h_elo = elo[(lg, h)]
        a_elo = elo[(lg, a)]

        h_rest = max(0, min((date - last_date[(lg, h)]).days, 30)) if (lg, h) in last_date else 7
        a_rest = max(0, min((date - last_date[(lg, a)]).days, 30)) if (lg, a) in last_date else 7

        h_roll = last5[(lg, h)][-5:]
        a_roll = last5[(lg, a)][-5:]

        def roll_avg(arr, default=0.0):
            return float(np.mean(arr)) if arr else default

        h_cur = season_pts[(lg, season, h)]
        a_cur = season_pts[(lg, season, a)]
        h_ppg = h_cur["pts"] / max(h_cur["played"], 1)
        a_ppg = a_cur["pts"] / max(a_cur["played"], 1)
        h_gd = (h_cur["gf"] - h_cur["ga"]) / max(h_cur["played"], 1)
        a_gd = (a_cur["gf"] - a_cur["ga"]) / max(a_cur["played"], 1)

        h_euro_days, h_euro_last7, h_euro_last14, h_euro_midweek = euro_stats_for_team(h, date, euro_dates)
        a_euro_days, a_euro_last7, a_euro_last14, a_euro_midweek = euro_stats_for_team(a, date, euro_dates)
        euro_fatigue_diff = h_euro_last7 - a_euro_last7

        rows.append({
            **r.to_dict(),
            "home_elo": h_elo,
            "away_elo": a_elo,
            "elo_diff": (h_elo + home_adv) - a_elo,
            "home_rest": h_rest,
            "away_rest": a_rest,
            "rest_diff": h_rest - a_rest,
            "home_form5": roll_avg(h_roll, 1.0),
            "away_form5": roll_avg(a_roll, 1.0),
            "home_ppg": h_ppg,
            "away_ppg": a_ppg,
            "ppg_diff": h_ppg - a_ppg,
            "home_gd": h_gd,
            "away_gd": a_gd,
            "gd_diff": h_gd - a_gd,
            "home_euro_days": h_euro_days,
            "away_euro_days": a_euro_days,
            "home_euro_last7": h_euro_last7,
            "away_euro_last7": a_euro_last7,
            "home_euro_last14": h_euro_last14,
            "away_euro_last14": a_euro_last14,
            "home_euro_midweek": h_euro_midweek,
            "away_euro_midweek": a_euro_midweek,
            "euro_fatigue_diff": euro_fatigue_diff,
        })

        ftr = r["FTR"]
        h_pts = 3 if ftr == "H" else (1 if ftr == "D" else 0)
        a_pts = 3 if ftr == "A" else (1 if ftr == "D" else 0)

        expected_h = 1 / (1 + 10 ** ((a_elo - (h_elo + home_adv)) / 400))
        actual_h = 1.0 if ftr == "H" else (0.5 if ftr == "D" else 0.0)
        elo[(lg, h)] = h_elo + k * (actual_h - expected_h)
        elo[(lg, a)] = a_elo + k * ((1 - actual_h) - (1 - expected_h))

        last5[(lg, h)].append(h_pts)
        last5[(lg, a)].append(a_pts)
        last_date[(lg, h)] = date
        last_date[(lg, a)] = date

        season_pts[(lg, season, h)]["pts"] += h_pts
        season_pts[(lg, season, h)]["gf"] += r["FTHG"]
        season_pts[(lg, season, h)]["ga"] += r["FTAG"]
        season_pts[(lg, season, h)]["played"] += 1

        season_pts[(lg, season, a)]["pts"] += a_pts
        season_pts[(lg, season, a)]["gf"] += r["FTAG"]
        season_pts[(lg, season, a)]["ga"] += r["FTHG"]
        season_pts[(lg, season, a)]["played"] += 1

    return pd.DataFrame(rows)


def merge_player_features(df, player_csv="data/player_team_features.csv"):
    df = df.copy()
    df["league"] = df["league"].astype(str)
    df["season"] = df["season"].astype(str)
    df["HomeTeam"] = df["HomeTeam"].astype(str)
    df["AwayTeam"] = df["AwayTeam"].astype(str)

    if not os.path.exists(player_csv):
        raise RuntimeError("player_team_features.csv not found. Run fetch_players.py first.")

    p = pd.read_csv(player_csv)
    p["league"] = p["league"].astype(str)
    p["season"] = p["season"].astype(str)
    p["team"] = p["team"].astype(str)

    p_h = p.rename(columns={
        "team": "HomeTeam",
        "lineup_stability": "home_lineup_stability",
        "attack_availability": "home_attack_availability",
        "top_scorer_share": "home_top_scorer_share",
        "top_assist_share": "home_top_assist_share",
        "minutes_cv": "home_minutes_cv",
    })[
        ["league", "season", "HomeTeam", "home_lineup_stability",
         "home_attack_availability", "home_top_scorer_share",
         "home_top_assist_share", "home_minutes_cv"]
    ]

    p_a = p.rename(columns={
        "team": "AwayTeam",
        "lineup_stability": "away_lineup_stability",
        "attack_availability": "away_attack_availability",
        "top_scorer_share": "away_top_scorer_share",
        "top_assist_share": "away_top_assist_share",
        "minutes_cv": "away_minutes_cv",
    })[
        ["league", "season", "AwayTeam", "away_lineup_stability",
         "away_attack_availability", "away_top_scorer_share",
         "away_top_assist_share", "away_minutes_cv"]
    ]

    df = df.merge(p_h, on=["league", "season", "HomeTeam"], how="left")
    df = df.merge(p_a, on=["league", "season", "AwayTeam"], how="left")

    defaults = {
        "home_lineup_stability": 0.75, "away_lineup_stability": 0.75,
        "home_attack_availability": 0.70, "away_attack_availability": 0.70,
        "home_top_scorer_share": 0.30, "away_top_scorer_share": 0.30,
        "home_top_assist_share": 0.20, "away_top_assist_share": 0.20,
        "home_minutes_cv": 0.22, "away_minutes_cv": 0.22,
    }
    for c, v in defaults.items():
        if c not in df.columns:
            df[c] = v
        else:
            df[c] = df[c].fillna(v)

    df["stability_diff"] = df["home_lineup_stability"] - df["away_lineup_stability"]
    df["availability_diff"] = df["home_attack_availability"] - df["away_attack_availability"]

    df["stable_lineup_game"] = (df["home_lineup_stability"] >= 0.78) & (df["away_lineup_stability"] >= 0.78)
    df["short_rest_game"] = (df["home_rest"] <= 4) | (df["away_rest"] <= 4)
    df["top_attack_both_available"] = (
        (df["home_attack_availability"] >= 0.68) & (df["away_attack_availability"] >= 0.68)
    )
    df["quiet_game"] = df["stable_lineup_game"] & df["top_attack_both_available"] & (~df["short_rest_game"])

    df["outcome_idx"] = df["FTR"].map({"H": 0, "D": 1, "A": 2})
    df = df.dropna(subset=["outcome_idx"]).reset_index(drop=True)
    return df


def build_features():
    matches = pd.read_csv("data/matches.csv")
    feat = compute_elo_and_rolling(matches)
    feat = merge_player_features(feat)
    feat.to_csv("data/features.csv", index=False)
    print(f"[saved] data/features.csv ({len(feat)} rows)")


if __name__ == "__main__":
    build_features()