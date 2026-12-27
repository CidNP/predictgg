import os
import re
import json
import codecs
import difflib
import numpy as np
import pandas as pd
import requests

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                  "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"
}

FPL_BOOT = "https://fantasy.premierleague.com/api/bootstrap-static/"

SEASON_TO_UNDERSTAT = {
    "2021": "2021",
    "2122": "2021",
    "2223": "2022",
    "2324": "2023",
    "2425": "2024",
    "2526": "2025",
    "2627": "2026",
}

UNDERSTAT_LEAGUE = {
    "EPL": "EPL",
    "LaLiga": "La_liga",
}

ALIASES = {
    "Manchester Utd": "Man United",
    "Manchester United": "Man United",
    "Man Utd": "Man United",
    "Manchester City": "Man City",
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
    "Ath Bilbao": "Ath Bilbao",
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
    "Deportivo de La Coruna": "Deportivo",
}


def normalize_team(name, known_teams):
    if pd.isna(name):
        return ""
    name = str(name).strip()
    # Understat sometimes lists multiple teams comma-separated; take primary
    if "," in name:
        parts = [p.strip() for p in name.split(",") if p.strip()]
        name = parts[0] if parts else name
    if name in known_teams:
        return name
    if name in ALIASES and ALIASES[name] in known_teams:
        return ALIASES[name]
    matches = difflib.get_close_matches(name, list(known_teams), n=1, cutoff=0.55)
    return matches[0] if matches else name


def load_known_teams(matches_csv="data/matches.csv"):
    if not os.path.exists(matches_csv):
        return {}
    df = pd.read_csv(matches_csv)
    out = {}
    for league, g in df.groupby("league"):
        out[str(league)] = set(g["HomeTeam"].astype(str)).union(set(g["AwayTeam"].astype(str)))
    return out


def fetch_fpl_current():
    try:
        r = requests.get(FPL_BOOT, headers=HEADERS, timeout=30)
        r.raise_for_status()
        data = r.json()
    except Exception as e:
        print(f"[warn] FPL fetch failed: {e}")
        return pd.DataFrame()

    teams = {t["id"]: t["name"] for t in data["teams"]}
    elems = data["elements"]

    team_goals, team_assists = {}, {}
    for e in elems:
        tid = e["team"]
        team_goals[tid] = team_goals.get(tid, 0) + int(e.get("goals_scored", 0) or 0)
        team_assists[tid] = team_assists.get(tid, 0) + int(e.get("assists", 0) or 0)

    rows = []
    for e in elems:
        tid = e["team"]
        minutes = int(e.get("minutes", 0) or 0)
        goals = int(e.get("goals_scored", 0) or 0)
        assists = int(e.get("assists", 0) or 0)
        status = e.get("status", "a")
        chance = e.get("chance_of_playing_next_round")
        if status == "a" and (chance is None or chance >= 75):
            avail = 1.0
        elif status == "d":
            avail = 0.5
        else:
            avail = 0.0

        rows.append({
            "team": teams.get(tid, str(tid)),
            "player": e.get("web_name", ""),
            "minutes": minutes,
            "goals": goals,
            "assists": assists,
            "games": int(e.get("appearances", 0) or 0),
            "availability": avail,
            "goal_share": goals / team_goals[tid] if team_goals.get(tid, 0) > 0 else 0.0,
            "assist_share": assists / team_assists[tid] if team_assists.get(tid, 0) > 0 else 0.0,
        })

    return pd.DataFrame(rows)


def parse_understat_season(league_slug, year):
    url = f"https://understat.com/league/{league_slug}/{year}"
    try:
        r = requests.get(url, headers=HEADERS, timeout=25)
        if r.status_code != 200:
            return []
        m = re.search(r"playersData\s*=\s*JSON\.parse\('(.*?)'\);", r.text)
        if not m:
            return []
        raw = codecs.decode(m.group(1), "unicode_escape")
        return json.loads(raw)
    except Exception:
        return []


def aggregate_players(players, team_goals_map):
    rows = []
    by_team = {}
    for p in players:
        team_title = p.get("team_title", "")
        if "," in team_title:
            team_title = team_title.split(",")[0].strip()
        by_team.setdefault(team_title, []).append(p)

    for team, plist in by_team.items():
        total_g = sum(int(float(p.get("goals", 0) or 0)) for p in plist)
        total_a = sum(int(float(p.get("assists", 0) or 0)) for p in plist)
        total_g = max(total_g, team_goals_map.get(team, 0), 1)
        total_a = max(total_a, 1)

        out_players = []
        for p in plist:
            mins = int(float(p.get("time", 0) or 0))
            goals = int(float(p.get("goals", 0) or 0))
            assists = int(float(p.get("assists", 0) or 0))
            games = int(float(p.get("games", 0) or 0))
            out_players.append({
                "team_raw": team,
                "player": str(p.get("player_name", "")),
                "minutes": mins,
                "games": games,
                "goals": goals,
                "assists": assists,
                "goal_share": goals / total_g,
                "assist_share": assists / total_a,
                "availability": 1.0,
            })

        out_players.sort(key=lambda x: (x["goals"] * 3 + x["assists"] * 2 + x["minutes"] / 200.0), reverse=True)
        top5 = out_players[:5]
        mean_m = np.mean([x["minutes"] for x in top5]) if top5 else 0.0
        std_m = np.std([x["minutes"] for x in top5]) if top5 else 0.0
        cv = float(std_m / mean_m) if mean_m > 0 else 0.25
        stability = float(max(0.0, min(1.0, 1.0 - cv)))
        attack_avail = float(np.clip(0.4 + 0.6 * stability, 0.2, 1.0))

        rows.append({
            "team_raw": team,
            "top_scorer_share": max([x["goal_share"] for x in out_players], default=0.35),
            "top_assist_share": max([x["assist_share"] for x in out_players], default=0.25),
            "minutes_cv": cv,
            "lineup_stability": stability,
            "attack_availability": attack_avail,
            "players": out_players[:8],
            "source": "Understat",
        })
    return rows


def match_derived_team_season(matches_df, league, season):
    """Season-specific fallback metrics from match stats so every team-season varies."""
    sub = matches_df[(matches_df["league"] == league) & (matches_df["season"].astype(str) == str(season))]
    if sub.empty:
        return []

    league_sot = pd.concat([sub["HST"], sub["AST"]]).mean()
    league_goals = pd.concat([sub["FTHG"], sub["FTAG"]]).mean()
    teams = sorted(set(sub["HomeTeam"]).union(set(sub["AwayTeam"])))
    rows = []

    for team in teams:
        h = sub[sub["HomeTeam"] == team]
        a = sub[sub["AwayTeam"] == team]

        gf = pd.concat([h["FTHG"], a["FTAG"]]).astype(float)
        sot = pd.concat([h["HST"], a["AST"]]).astype(float)
        shots = pd.concat([h["HS"], a["AS"]]).astype(float)

        mean_sot = float(sot.mean()) if len(sot) else 0.0
        cv_sot = float(sot.std() / mean_sot) if mean_sot > 0 else 0.5

        stability = float(np.clip(1.0 - (cv_sot / 2.5), 0.25, 0.95))
        attack_avail = float(np.clip(0.45 + 0.45 * (mean_sot / (league_sot + 1e-6)), 0.2, 0.98))
        scorer_share = float(np.clip((gf.max() / (gf.sum() + 1e-6)) * 0.55 + 0.15, 0.15, 0.65))
        assist_share = float(np.clip(scorer_share * 0.8, 0.1, 0.55))

        rows.append({
            "team": team,
            "top_scorer_share": scorer_share,
            "top_assist_share": assist_share,
            "minutes_cv": float(np.clip(cv_sot / 2.0, 0.08, 0.6)),
            "lineup_stability": stability,
            "attack_availability": attack_avail,
            "source": "MatchStats-Derived",
        })
    return rows


def build_player_features(matches_csv="data/matches.csv", out_dir="data"):
    os.makedirs(out_dir, exist_ok=True)
    matches = pd.read_csv(matches_csv)
    matches["season"] = matches["season"].astype(str)
    known = load_known_teams(matches_csv)

    team_feature_rows = []
    season_players = {}

    # 1) Current FPL squad -> attach ONLY to current EPL season (2627 if present, else 2526)
    fpl = fetch_fpl_current()
    if not fpl.empty:
        epl_seasons = sorted(matches[matches["league"] == "EPL"]["season"].unique().tolist())
        current_epl_season = "2627" if "2627" in epl_seasons else epl_seasons[-1]
        fpl["team"] = fpl["team"].apply(lambda x: normalize_team(x, known.get("EPL", set())))
        fpl.to_csv(os.path.join(out_dir, "fpl_players_current.csv"), index=False)

        for team, g in fpl.groupby("team"):
            g = g.sort_values("minutes", ascending=False)
            top5 = g.head(5)
            total_m = g["minutes"].sum()
            mean_m = top5["minutes"].mean()
            cv = float(top5["minutes"].std() / mean_m) if mean_m > 0 else 0.25
            if pd.isna(cv):
                cv = 0.25
            stability = float(max(0.0, 1.0 - cv))
            attack_avail = float((g["goal_share"] * g["availability"]).sum())

            team_feature_rows.append({
                "league": "EPL",
                "season": current_epl_season,
                "team": team,
                "top_scorer_share": float(g["goal_share"].max()),
                "top_assist_share": float(g["assist_share"].max()),
                "minutes_cv": cv,
                "lineup_stability": stability,
                "attack_availability": min(1.0, max(0.0, attack_avail)),
                "source": "FPL-Current",
            })

            key = f"EPL|{current_epl_season}|{team}"
            plist = []
            for _, r in g.head(10).iterrows():
                plist.append({
                    "player": str(r["player"]),
                    "minutes": int(r["minutes"]),
                    "games": int(r.get("games", 0)),
                    "goals": int(r["goals"]),
                    "assists": int(r["assists"]),
                    "goal_share": round(float(r["goal_share"]), 3),
                    "assist_share": round(float(r["assist_share"]), 3),
                    "availability": round(float(r["availability"]), 2),
                })
            season_players[key] = plist

    # 2) Historical/Other seasons via Understat, with match-derived fallback
    existing_keys = {f"{r['league']}|{r['season']}|{r['team']}" for r in team_feature_rows}
    understat_cache = {}

    for (league, season), g in matches.groupby(["league", "season"]):
        season = str(season)
        year = SEASON_TO_UNDERSTAT.get(season)
        slug = UNDERSTAT_LEAGUE.get(league)

        us_rows = []
        if year and slug and (slug, year) not in understat_cache:
            raw_players = parse_understat_season(slug, year)
            team_goals = {}
            for t in set(g["HomeTeam"]).union(set(g["AwayTeam"])):
                ht = g[g["HomeTeam"] == t]["FTHG"].sum()
                at = g[g["AwayTeam"] == t]["FTAG"].sum()
                team_goals[t] = int(ht + at)
            understat_cache[(slug, year)] = aggregate_players(raw_players, team_goals)

        if year and slug:
            us_rows = understat_cache.get((slug, year), [])

        us_map = {}
        for r in us_rows:
            norm_t = normalize_team(r["team_raw"], known.get(league, set()))
            us_map[norm_t] = r

        fallback_rows = {r["team"]: r for r in match_derived_team_season(matches, league, season)}

        teams = sorted(set(g["HomeTeam"]).union(set(g["AwayTeam"])))
        for team in teams:
            key = f"{league}|{season}|{team}"
            if key in existing_keys:
                continue

            if team in us_map:
                u = us_map[team]
                team_feature_rows.append({
                    "league": league,
                    "season": season,
                    "team": team,
                    "top_scorer_share": round(float(u["top_scorer_share"]), 3),
                    "top_assist_share": round(float(u["top_assist_share"]), 3),
                    "minutes_cv": round(float(u["minutes_cv"]), 3),
                    "lineup_stability": round(float(u["lineup_stability"]), 3),
                    "attack_availability": round(float(u["attack_availability"]), 3),
                    "source": "Understat",
                })
                plist = []
                for pl in u["players"]:
                    plist.append({
                        "player": pl["player"],
                        "minutes": int(pl["minutes"]),
                        "games": int(pl["games"]),
                        "goals": int(pl["goals"]),
                        "assists": int(pl["assists"]),
                        "goal_share": round(float(pl["goal_share"]), 3),
                        "assist_share": round(float(pl["assist_share"]), 3),
                        "availability": 1.0,
                    })
                season_players[key] = plist
            else:
                fb = fallback_rows.get(team)
                if fb:
                    team_feature_rows.append({
                        "league": league,
                        "season": season,
                        "team": team,
                        "top_scorer_share": round(float(fb["top_scorer_share"]), 3),
                        "top_assist_share": round(float(fb["top_assist_share"]), 3),
                        "minutes_cv": round(float(fb["minutes_cv"]), 3),
                        "lineup_stability": round(float(fb["lineup_stability"]), 3),
                        "attack_availability": round(float(fb["attack_availability"]), 3),
                        "source": "MatchStats-Derived",
                    })
                    season_players[key] = []

    team_feat_df = pd.DataFrame(team_feature_rows)
    team_feat_df = team_feat_df.drop_duplicates(subset=["league", "season", "team"], keep="first")
    team_feat_df.to_csv(os.path.join(out_dir, "player_team_features.csv"), index=False)
    print(f"[saved] data/player_team_features.csv ({len(team_feat_df)} team-season rows)")

    with open(os.path.join(out_dir, "season_players.json"), "w", encoding="utf-8") as f:
        json.dump(season_players, f)
    print(f"[saved] data/season_players.json ({len(season_players)} team-seasons with player lists)")

    return team_feat_df


if __name__ == "__main__":
    build_player_features()