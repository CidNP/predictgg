import os
import json
import difflib
import requests
import numpy as np
import pandas as pd
from scipy.stats import poisson
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.pipeline import make_pipeline

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                  "(KHTML, like Gecko) Chrome/124.0 Safari/537.36",
    "Accept": "application/json,text/plain,*/*",
}

ESPN_URLS = {
    "EPL": "https://site.api.espn.com/apis/site/v2/sports/soccer/eng.1/scoreboard",
    "LaLiga": "https://site.api.espn.com/apis/site/v2/sports/soccer/esp.1/scoreboard",
}
ESPN_SLUG = {"EPL": "eng.1", "LaLiga": "esp.1"}
FPL_BOOT = "https://fantasy.premierleague.com/api/bootstrap-static/"
FPL_FIXTURES = "https://fantasy.premierleague.com/api/fixtures/"
TSDB_LIVE = "https://www.thesportsdb.com/api/v1/json/3/livescore.php?s=Soccer"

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

LIVE_COLS = [
    "Date", "League", "HomeTeam", "AwayTeam", "Status", "Clock",
    "HomeScore", "AwayScore",
    "p_H_pre", "p_D_pre", "p_A_pre",
    "p_H_live", "p_D_live", "p_A_live",
    "Called", "CalledProb", "HomeElo", "AwayElo",
    "LineupStatus", "HomeLineup", "AwayLineup",
    "HomeAttackAvailAdj", "AwayAttackAvailAdj",
    "HomeEuroDays", "AwayEuroDays",
    "HomeEuroLast7", "AwayEuroLast7",
    "HomeEuroMidweek", "AwayEuroMidweek",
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


def fetch_fpl_live(known_epl):
    try:
        boot = requests.get(FPL_BOOT, headers=HEADERS, timeout=25).json()
        fixes = requests.get(FPL_FIXTURES, headers=HEADERS, timeout=25).json()
        team_map = {t["id"]: t["name"] for t in boot.get("teams", [])}
    except Exception as e:
        print(f"[warn] FPL live fetch failed: {e}")
        return pd.DataFrame()
    rows = []
    for fx in fixes:
        if not fx.get("started") or fx.get("finished"):
            continue
        h = normalize_team(team_map.get(fx.get("team_h")), known_epl)
        a = normalize_team(team_map.get(fx.get("team_a")), known_epl)
        mins = fx.get("minutes", 0) or 0
        rows.append({
            "Date": str(pd.to_datetime(fx.get("kickoff_time"), utc=True).tz_convert(None))[:10] if fx.get("kickoff_time") else str(pd.Timestamp.today().date()),
            "League": "EPL", "HomeTeam": h, "AwayTeam": a,
            "Status": "LIVE", "Clock": f"{mins}'" if mins else "LIVE",
            "HomeScore": int(fx.get("team_h_score") or 0),
            "AwayScore": int(fx.get("team_a_score") or 0),
            "Source": "FPL", "EventId": "",
        })
    print(f"[info] FPL live matches: {len(rows)}")
    return pd.DataFrame(rows)


def fetch_espn_live(league, known_set):
    url = ESPN_URLS[league]
    rows = []
    try:
        r = requests.get(url, headers=HEADERS, timeout=25)
        print(f"[info] ESPN {league} status: {r.status_code}")
        if r.status_code != 200:
            return pd.DataFrame()
        data = r.json()
    except Exception as e:
        print(f"[warn] ESPN fetch failed for {league}: {e}")
        return pd.DataFrame()

    for ev in data.get("events", []):
        comp = ev.get("competitions", [{}])[0]
        status = comp.get("status", {})
        if status.get("type", {}).get("state", "") != "in":
            continue
        competitors = comp.get("competitors", [])
        home = next((c for c in competitors if c.get("homeAway") == "home"), None)
        away = next((c for c in competitors if c.get("homeAway") == "away"), None)
        if not home or not away:
            continue
        h_raw = home.get("team", {}).get("displayName", "")
        a_raw = away.get("team", {}).get("displayName", "")
        h = normalize_team(h_raw, known_set)
        a = normalize_team(a_raw, known_set)
        clock = status.get("displayClock", "") or status.get("type", {}).get("shortDetail", "")
        rows.append({
            "Date": str(pd.to_datetime(ev.get("date"), utc=True).tz_convert(None))[:10],
            "League": league, "HomeTeam": h, "AwayTeam": a,
            "Status": "LIVE", "Clock": str(clock),
            "HomeScore": int(home.get("score", 0) or 0),
            "AwayScore": int(away.get("score", 0) or 0),
            "Source": "ESPN", "EventId": str(ev.get("id", "")),
        })
    return pd.DataFrame(rows)


def fetch_tsdb_live(known_by_league):
    try:
        r = requests.get(TSDB_LIVE, headers=HEADERS, timeout=25)
        if r.status_code != 200:
            return pd.DataFrame()
        data = r.json()
    except Exception:
        return pd.DataFrame()
    events = data.get("events") or data.get("livescore") or []
    league_map = {"English Premier League": "EPL", "Spanish La Liga": "LaLiga"}
    rows = []
    for ev in events:
        lg = league_map.get(ev.get("strLeague", ""))
        if not lg:
            continue
        known_set = known_by_league.get(lg, set())
        h = normalize_team(ev.get("strHomeTeam", ""), known_set)
        a = normalize_team(ev.get("strAwayTeam", ""), known_set)
        if h not in known_set or a not in known_set:
            continue
        rows.append({
            "Date": str(pd.Timestamp.today().date()),
            "League": lg, "HomeTeam": h, "AwayTeam": a,
            "Status": "LIVE",
            "Clock": str(ev.get("strProgress", "") or "LIVE"),
            "HomeScore": int(ev.get("intHomeScore") or 0),
            "AwayScore": int(ev.get("intAwayScore") or 0),
            "Source": "TSDB", "EventId": "",
        })
    print(f"[info] TheSportsDB live matches: {len(rows)}")
    return pd.DataFrame(rows)


def fetch_espn_lineups(league, event_id):
    if not event_id:
        return {}
    slug = ESPN_SLUG.get(league)
    if not slug:
        return {}
    url = f"https://site.api.espn.com/apis/site/v2/sports/soccer/{slug}/summary?event={event_id}"
    try:
        r = requests.get(url, headers=HEADERS, timeout=20)
        if r.status_code != 200:
            return {}
        data = r.json()
    except Exception:
        return {}
    out = {}
    for roster in data.get("rosters", []):
        team_name = roster.get("team", {}).get("displayName", "")
        starters = []
        for item in roster.get("roster", []):
            if not item.get("starter"):
                continue
            ath = item.get("athlete", {})
            name = ath.get("displayName") or ath.get("shortName") or ""
            if name:
                starters.append(name)
        if team_name and starters:
            out[team_name] = starters
    return out


def load_attack_players():
    attack_map = {}
    if os.path.exists("data/season_players.json"):
        with open("data/season_players.json", "r", encoding="utf-8") as f:
            sp = json.load(f)
        latest = {}
        for key, players in sp.items():
            parts = key.split("|")
            if len(parts) != 3:
                continue
            lg, season, team = parts
            if not players:
                continue
            prev = latest.get(team)
            if prev is None or str(season) > prev[0]:
                latest[team] = (str(season), players)
        for team, (_, players) in latest.items():
            plist = []
            for pl in players:
                share = float(pl.get("goal_share", 0) or 0)
                plist.append((str(pl.get("player", "")), share))
            plist.sort(key=lambda x: x[1], reverse=True)
            attack_map[team] = plist[:5]

    if os.path.exists("data/fpl_players_current.csv"):
        fpl = pd.read_csv("data/fpl_players_current.csv")
        for team, g in fpl.groupby("team"):
            if team in attack_map:
                continue
            plist = []
            for _, r in g.iterrows():
                share = float(r.get("goal_share", 0) or 0)
                plist.append((str(r.get("player", "")), share))
            plist.sort(key=lambda x: x[1], reverse=True)
            attack_map[team] = plist[:5]
    return attack_map


def player_in_lineup(player_name, lineup_names):
    pl = player_name.lower().strip()
    if not pl:
        return False
    for ln in lineup_names:
        l = ln.lower()
        if pl in l or l in pl:
            return True
    last = pl.split()[-1]
    for ln in lineup_names:
        if last in ln.lower():
            return True
    return False


def adjust_availability_from_lineup(team, orig_avail, lineup_list, attack_map):
    if not lineup_list:
        return orig_avail
    players = attack_map.get(team, [])
    if not players:
        return orig_avail
    total = sum(w for _, w in players)
    if total <= 0:
        return orig_avail
    present = sum(w for p, w in players if player_in_lineup(p, lineup_list))
    ratio = present / total
    return max(0.1, min(1.0, orig_avail * max(0.25, ratio)))


def load_manual_lineups():
    if not os.path.exists("data/manual_lineups.json"):
        return {}
    try:
        with open("data/manual_lineups.json", "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def load_prematch_model_and_states():
    feat = pd.read_csv("data/features.csv")
    feat["Date"] = pd.to_datetime(feat["Date"], errors="coerce")
    feat["league"] = feat["league"].astype(str)
    feat["HomeTeam"] = feat["HomeTeam"].astype(str)
    feat["AwayTeam"] = feat["AwayTeam"].astype(str)

    for c, v in [
        ("home_euro_days", 30), ("away_euro_days", 30),
        ("home_euro_last7", 0), ("away_euro_last7", 0),
        ("home_euro_last14", 0), ("away_euro_last14", 0),
        ("home_euro_midweek", 0), ("away_euro_midweek", 0),
        ("euro_fatigue_diff", 0),
    ]:
        if c not in feat.columns:
            feat[c] = v
        else:
            feat[c] = feat[c].fillna(v)

    states = {}
    feat_sorted = feat.sort_values("Date")
    for lg, g in feat_sorted.groupby("league"):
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
                }

    models = {}
    for lg, g in feat.groupby("league"):
        train = g.dropna(subset=["outcome_idx"])
        if len(train) < 50:
            continue
        model = make_pipeline(
            HistGradientBoostingClassifier(
                max_iter=100, max_depth=4, learning_rate=0.05,
                min_samples_leaf=15, random_state=42,
            )
        )
        model.fit(train[FEATURE_COLS].values, train["outcome_idx"].values)
        models[lg] = model
    return models, states


def build_feature_vector(hs, as_, h_rest, a_rest, h_euro, a_euro, h_avail, a_avail):
    return {
        "elo_diff": (hs["elo"] + 60) - as_["elo"],
        "home_rest": h_rest, "away_rest": a_rest,
        "home_form5": hs["form5"], "away_form5": as_["form5"],
        "ppg_diff": hs["ppg"] - as_["ppg"],
        "gd_diff": hs["gd"] - as_["gd"],
        "home_euro_days": h_euro[0], "away_euro_days": a_euro[0],
        "home_euro_last7": h_euro[1], "away_euro_last7": a_euro[1],
        "home_euro_last14": h_euro[2], "away_euro_last14": a_euro[2],
        "home_euro_midweek": h_euro[3], "away_euro_midweek": a_euro[3],
        "euro_fatigue_diff": h_euro[1] - a_euro[1],
        "stability_diff": hs["stab"] - as_["stab"],
        "availability_diff": h_avail - a_avail,
        "home_top_scorer_share": hs["scorer"],
        "away_top_scorer_share": as_["scorer"],
        "home_top_assist_share": hs["assist"],
        "away_top_assist_share": as_["assist"],
    }


def parse_minute(clock_str):
    if not clock_str:
        return 0.0
    s = str(clock_str).strip().replace("'", "")
    try:
        if ":" in s:
            parts = s.split(":")
            return min(90.0, float(parts[0]) + float(parts[1]) / 60.0)
        return min(90.0, float(s))
    except Exception:
        return 0.0


def adjust_for_live_state(p_pre, home_score, away_score, minute):
    p_H_pre, p_D_pre, p_A_pre = p_pre
    remaining = max(0.0, 90.0 - minute)
    frac = remaining / 90.0
    base_total = 2.6
    lam_h = (base_total * 0.55) * frac
    lam_a = (base_total * 0.45) * frac
    max_g = 6
    h_probs = [poisson.pmf(i, lam_h) for i in range(max_g + 1)]
    a_probs = [poisson.pmf(i, lam_a) for i in range(max_g + 1)]
    p_H = p_D = p_A = 0.0
    for hg in range(max_g + 1):
        for ag in range(max_g + 1):
            joint = h_probs[hg] * a_probs[ag]
            fh, fa = home_score + hg, away_score + ag
            if fh > fa:
                p_H += joint
            elif fh == fa:
                p_D += joint
            else:
                p_A += joint
    total = p_H + p_D + p_A
    if total <= 0:
        return p_H_pre, p_D_pre, p_A_pre
    return p_H / total, p_D / total, p_A / total


def predict_live():
    os.makedirs("outputs", exist_ok=True)
    if not os.path.exists("data/features.csv"):
        raise RuntimeError("Run features.py first.")

    known_by_league, euro_dates = load_known_and_euro()
    models, states = load_prematch_model_and_states()
    attack_map = load_attack_players()
    manual_lineups = load_manual_lineups()

    frames = []
    for lg in ["EPL", "LaLiga"]:
        e = fetch_espn_live(lg, known_by_league.get(lg, set()))
        if not e.empty:
            frames.append(e)
    fpl = fetch_fpl_live(known_by_league.get("EPL", set()))
    if not fpl.empty:
        frames.append(fpl)
    tsdb = fetch_tsdb_live(known_by_league)
    if not tsdb.empty:
        frames.append(tsdb)

    live_df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    if live_df.empty:
        print("[info] No live EPL/LaLiga matches detected.")
        pd.DataFrame(columns=LIVE_COLS).to_csv("outputs/live_predictions.csv", index=False)
        return pd.DataFrame(columns=LIVE_COLS)

    live_df = live_df.drop_duplicates(subset=["League", "HomeTeam", "AwayTeam"]).reset_index(drop=True)
    rows = []

    for _, r in live_df.iterrows():
        lg = str(r["League"])
        h = str(r["HomeTeam"])
        a = str(r["AwayTeam"])
        known_set = known_by_league.get(lg, set())
        if h not in known_set or a not in known_set:
            print(f"[skip live] {lg} {h} vs {a}: team not in EPL/LaLiga training data")
            continue
        hs = states.get((lg, h))
        as_ = states.get((lg, a))
        model = models.get(lg)
        if not hs or not as_ or model is None:
            continue

        ref_date = pd.to_datetime(r["Date"], errors="coerce")
        if pd.isna(ref_date):
            ref_date = pd.Timestamp.today().normalize()
        h_e = euro_stats(h, ref_date, euro_dates)
        a_e = euro_stats(a, ref_date, euro_dates)

        home_lineup_list, away_lineup_list = [], []
        lineup_status = "Not available"

        if str(r.get("Source")) == "ESPN" and r.get("EventId"):
            lineups = fetch_espn_lineups(lg, str(r.get("EventId")))
            for disp_name, starters in lineups.items():
                norm = normalize_team(disp_name, known_set)
                if norm == h:
                    home_lineup_list = starters
                elif norm == a:
                    away_lineup_list = starters

        # Manual override
        manual_key1 = f"{lg}|{h}|{a}"
        manual_key2 = f"{h} vs {a}"
        if manual_key1 in manual_lineups:
            m = manual_lineups[manual_key1]
            home_lineup_list = m.get("home_lineup", home_lineup_list)
            away_lineup_list = m.get("away_lineup", away_lineup_list)
        elif manual_key2 in manual_lineups:
            m = manual_lineups[manual_key2]
            home_lineup_list = m.get("home_lineup", home_lineup_list)
            away_lineup_list = m.get("away_lineup", away_lineup_list)

        if home_lineup_list and away_lineup_list:
            lineup_status = "Confirmed"
        elif home_lineup_list or away_lineup_list:
            lineup_status = "Partial"

        h_avail_adj = adjust_availability_from_lineup(h, hs["avail"], home_lineup_list, attack_map)
        a_avail_adj = adjust_availability_from_lineup(a, as_["avail"], away_lineup_list, attack_map)

        feat_row = build_feature_vector(hs, as_, 7, 7, h_e, a_e, h_avail_adj, a_avail_adj)
        p_pre = model.predict_proba(pd.DataFrame([feat_row])[FEATURE_COLS].values)[0]

        minute = parse_minute(r["Clock"])
        p_live = adjust_for_live_state(p_pre, int(r["HomeScore"]), int(r["AwayScore"]), minute)
        sides = ["H", "D", "A"]
        idx = int(np.argmax(p_live))

        rows.append({
            "Date": str(ref_date)[:10],
            "League": lg, "HomeTeam": h, "AwayTeam": a,
            "Status": "LIVE", "Clock": r["Clock"],
            "HomeScore": int(r["HomeScore"]), "AwayScore": int(r["AwayScore"]),
            "p_H_pre": round(float(p_pre[0]), 3),
            "p_D_pre": round(float(p_pre[1]), 3),
            "p_A_pre": round(float(p_pre[2]), 3),
            "p_H_live": round(float(p_live[0]), 3),
            "p_D_live": round(float(p_live[1]), 3),
            "p_A_live": round(float(p_live[2]), 3),
            "Called": sides[idx],
            "CalledProb": round(float(p_live[idx]), 3),
            "HomeElo": round(hs["elo"], 0),
            "AwayElo": round(as_["elo"], 0),
            "LineupStatus": lineup_status,
            "HomeLineup": ", ".join(home_lineup_list),
            "AwayLineup": ", ".join(away_lineup_list),
            "HomeAttackAvailAdj": round(h_avail_adj, 2),
            "AwayAttackAvailAdj": round(a_avail_adj, 2),
            "HomeEuroDays": h_e[0], "AwayEuroDays": a_e[0],
            "HomeEuroLast7": h_e[1], "AwayEuroLast7": a_e[1],
            "HomeEuroMidweek": h_e[3], "AwayEuroMidweek": a_e[3],
        })
        print(f"[live] {lg}: {h} {r['HomeScore']}-{r['AwayScore']} {a} ({r['Clock']}) lineups={lineup_status}")

    out_df = pd.DataFrame(rows, columns=LIVE_COLS) if rows else pd.DataFrame(columns=LIVE_COLS)
    out_df.to_csv("outputs/live_predictions.csv", index=False)
    print(f"[saved] outputs/live_predictions.csv ({len(out_df)} live matches)")
    return out_df


if __name__ == "__main__":
    predict_live()