import os
import difflib
import requests
import numpy as np
import pandas as pd
from io import StringIO
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.pipeline import make_pipeline

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                  "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"
}
FIXTURES_URL = "https://www.football-data.co.uk/fixtures.csv"
FPL_BOOT = "https://fantasy.premierleague.com/api/bootstrap-static/"
FPL_FIXTURES = "https://fantasy.premierleague.com/api/fixtures/"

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

FEATURE_COLS = [
    "elo_diff", "home_rest", "away_rest",
    "home_form5", "away_form5", "ppg_diff", "gd_diff",
    "home_euro_days", "away_euro_days",
    "home_euro_last7", "away_euro_last7",
    "home_euro_last14", "away_euro_last14",
    "home_euro_midweek", "away_euro_midweek",
    "euro_fatigue_diff",
    "stability_diff", "availability_diff",
    "home_top_scorer_share", "away_top_scorer_share",
    "home_top_assist_share", "away_top_assist_share",
]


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


def load_known_and_euro():
    matches = pd.read_csv("data/matches.csv")
    known_by_league = {
        lg: set(g["HomeTeam"].astype(str)).union(set(g["AwayTeam"].astype(str)))
        for lg, g in matches.groupby("league")
    }
    known_all = set().union(*known_by_league.values())
    euro_dates = {}
    if os.path.exists("data/european_matches.csv"):
        e = pd.read_csv("data/european_matches.csv")
        if not e.empty and "Date" in e.columns:
            e["Date"] = pd.to_datetime(e["Date"], errors="coerce")
            e = e.dropna(subset=["Date"])
            for _, r in e.iterrows():
                for raw in (r.get("HomeTeam"), r.get("AwayTeam")):
                    t = normalize_team(raw, known_all)
                    if t in known_all:
                        euro_dates.setdefault(t, []).append(r["Date"])
    for t in euro_dates:
        euro_dates[t] = sorted(euro_dates[t])
    return known_by_league, euro_dates


def euro_stats(team, ref_date, euro_dates):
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


def fetch_fpl_epl_fixtures(known_epl):
    try:
        boot = requests.get(FPL_BOOT, headers=HEADERS, timeout=25).json()
        fixes = requests.get(FPL_FIXTURES, headers=HEADERS, timeout=25).json()
        team_map = {t["id"]: t["name"] for t in boot.get("teams", [])}
    except Exception as e:
        print(f"[warn] FPL fetch failed: {e}")
        return pd.DataFrame()
    rows = []
    for fx in fixes:
        if fx.get("finished"):
            continue
        ko = fx.get("kickoff_time")
        if not ko:
            continue
        h = normalize_team(team_map.get(fx.get("team_h")), known_epl)
        a = normalize_team(team_map.get(fx.get("team_a")), known_epl)
        rows.append({
            "Date": pd.to_datetime(ko, utc=True).tz_localize(None),
            "League": "EPL",
            "HomeTeam": h,
            "AwayTeam": a,
        })
    return pd.DataFrame(rows)


def fetch_football_data_fixtures(known_by_league):
    try:
        r = requests.get(FIXTURES_URL, headers=HEADERS, timeout=25)
        r.raise_for_status()
        df = pd.read_csv(StringIO(r.text))
    except Exception as e:
        print(f"[warn] football-data fixtures failed: {e}")
        return pd.DataFrame()
    if df.empty or "Div" not in df.columns:
        return pd.DataFrame()
    div_map = {"E0": "EPL", "SP1": "LaLiga"}
    df["League"] = df["Div"].map(div_map)
    df = df[df["League"].notna()].copy()
    df["Date"] = pd.to_datetime(df["Date"], dayfirst=True, errors="coerce")
    df = df.dropna(subset=["Date", "HomeTeam", "AwayTeam"])
    today = pd.Timestamp.today().normalize()
    df = df[df["Date"] >= today]
    out = df[["Date", "League", "HomeTeam", "AwayTeam"]].copy()
    for i, r in out.iterrows():
        out.at[i, "HomeTeam"] = normalize_team(r["HomeTeam"], known_by_league.get(r["League"], set()))
        out.at[i, "AwayTeam"] = normalize_team(r["AwayTeam"], known_by_league.get(r["League"], set()))
    return out


def latest_team_states(feat_df):
    feat_df = feat_df.copy()
    feat_df["Date"] = pd.to_datetime(feat_df["Date"], errors="coerce")
    feat_df = feat_df.sort_values("Date")
    states = {}
    for lg, g in feat_df.groupby("league"):
        for team in sorted(set(g["HomeTeam"]).union(set(g["AwayTeam"]))):
            h_rows = g[g["HomeTeam"] == team]
            a_rows = g[g["AwayTeam"] == team]
            last_h = h_rows.iloc[-1] if not h_rows.empty else None
            last_a = a_rows.iloc[-1] if not a_rows.empty else None
            if last_h is not None and (last_a is None or last_h["Date"] >= last_a["Date"]):
                states[(lg, team)] = {
                    "elo": float(last_h.get("home_elo", 1500)),
                    "ppg": float(last_h.get("home_ppg", 1.3)),
                    "gd": float(last_h.get("home_gd", 0.0)),
                    "form5": float(last_h.get("home_form5", 1.3)),
                    "stab": float(last_h.get("home_lineup_stability", 0.8)),
                    "avail": float(last_h.get("home_attack_availability", 0.7)),
                    "scorer": float(last_h.get("home_top_scorer_share", 0.35)),
                    "assist": float(last_h.get("home_top_assist_share", 0.25)),
                    "last_date": last_h["Date"],
                }
            elif last_a is not None:
                states[(lg, team)] = {
                    "elo": float(last_a.get("away_elo", 1500)),
                    "ppg": float(last_a.get("away_ppg", 1.3)),
                    "gd": float(last_a.get("away_gd", 0.0)),
                    "form5": float(last_a.get("away_form5", 1.3)),
                    "stab": float(last_a.get("away_lineup_stability", 0.8)),
                    "avail": float(last_a.get("away_attack_availability", 0.7)),
                    "scorer": float(last_a.get("away_top_scorer_share", 0.35)),
                    "assist": float(last_a.get("away_top_assist_share", 0.25)),
                    "last_date": last_a["Date"],
                }
    return states


def make_model():
    return make_pipeline(
        HistGradientBoostingClassifier(
            max_iter=100, max_depth=4, learning_rate=0.05,
            min_samples_leaf=15, random_state=42,
        )
    )


def predict_upcoming():
    os.makedirs("outputs", exist_ok=True)
    feat = pd.read_csv("data/features.csv")
    feat["Date"] = pd.to_datetime(feat["Date"], errors="coerce")
    feat["league"] = feat["league"].astype(str)
    feat["HomeTeam"] = feat["HomeTeam"].astype(str)
    feat["AwayTeam"] = feat["AwayTeam"].astype(str)

    known_by_league, euro_dates = load_known_and_euro()
    fixtures = fetch_fpl_epl_fixtures(known_by_league.get("EPL", set()))
    fd = fetch_football_data_fixtures(known_by_league)
    if not fd.empty:
        fixtures = pd.concat([fixtures, fd], ignore_index=True) if not fixtures.empty else fd

    if fixtures.empty:
        print("[warn] No upcoming fixtures available.")
        return pd.DataFrame()

    fixtures = fixtures.drop_duplicates(subset=["League", "HomeTeam", "AwayTeam", "Date"]).reset_index(drop=True)
    states = latest_team_states(feat)
    out_rows = []

    for lg, fg in fixtures.groupby("League"):
        train = feat[feat["league"] == lg].dropna(subset=["outcome_idx"])
        if len(train) < 50:
            continue
        model = make_model()
        model.fit(train[FEATURE_COLS].values, train["outcome_idx"].values)

        for _, r in fg.iterrows():
            h, a = str(r["HomeTeam"]), str(r["AwayTeam"])
            hs = states.get((lg, h))
            as_ = states.get((lg, a))
            if not hs or not as_:
                continue

            h_rest = max(0, min((r["Date"] - hs["last_date"]).days, 30)) if pd.notna(hs["last_date"]) else 7
            a_rest = max(0, min((r["Date"] - as_["last_date"]).days, 30)) if pd.notna(as_["last_date"]) else 7
            h_e = euro_stats(h, r["Date"], euro_dates)
            a_e = euro_stats(a, r["Date"], euro_dates)

            row = {
                "elo_diff": (hs["elo"] + 60) - as_["elo"],
                "home_rest": h_rest, "away_rest": a_rest,
                "home_form5": hs["form5"], "away_form5": as_["form5"],
                "ppg_diff": hs["ppg"] - as_["ppg"],
                "gd_diff": hs["gd"] - as_["gd"],
                "home_euro_days": h_e[0], "away_euro_days": a_e[0],
                "home_euro_last7": h_e[1], "away_euro_last7": a_e[1],
                "home_euro_last14": h_e[2], "away_euro_last14": a_e[2],
                "home_euro_midweek": h_e[3], "away_euro_midweek": a_e[3],
                "euro_fatigue_diff": h_e[1] - a_e[1],
                "stability_diff": hs["stab"] - as_["stab"],
                "availability_diff": hs["avail"] - as_["avail"],
                "home_top_scorer_share": hs["scorer"], "away_top_scorer_share": as_["scorer"],
                "home_top_assist_share": hs["assist"], "away_top_assist_share": as_["assist"],
            }
            probs = model.predict_proba(pd.DataFrame([row])[FEATURE_COLS].values)[0]
            sides = ["H", "D", "A"]
            idx = int(np.argmax(probs))

            out_rows.append({
                "Date": str(r["Date"])[:10],
                "League": lg,
                "HomeTeam": h,
                "AwayTeam": a,
                "p_H": round(float(probs[0]), 3),
                "p_D": round(float(probs[1]), 3),
                "p_A": round(float(probs[2]), 3),
                "Called": sides[idx],
                "CalledProb": round(float(probs[idx]), 3),
                "HomeElo": round(hs["elo"], 0),
                "AwayElo": round(as_["elo"], 0),
                "HomeRest": h_rest, "AwayRest": a_rest,
                "HomeStability": round(hs["stab"], 2),
                "AwayStability": round(as_["stab"], 2),
                "HomeEuroDays": h_e[0], "AwayEuroDays": a_e[0],
                "HomeEuroLast7": h_e[1], "AwayEuroLast7": a_e[1],
            })

    out_df = pd.DataFrame(out_rows).sort_values(["Date", "League", "HomeTeam"]).reset_index(drop=True) if out_rows else pd.DataFrame()
    out_df.to_csv("outputs/upcoming_predictions.csv", index=False)
    print(f"[saved] outputs/upcoming_predictions.csv ({len(out_df)} upcoming fixtures)")
    return out_df


if __name__ == "__main__":
    predict_upcoming()