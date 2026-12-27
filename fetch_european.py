import os
import re
import difflib
import requests
import pandas as pd
import numpy as np

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                  "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"
}

# OpenFootball plain-text sources (GitHub raw)
OPENFOOTBALL_URLS = {
    "UCL": [
        "https://raw.githubusercontent.com/openfootball/champions-league/master/cl.txt",
    ],
    "UEL": [
        "https://raw.githubusercontent.com/openfootball/europa-league/master/el.txt",
    ],
}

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
    "Paris Saint-Germain": "Paris SG",
    "Paris SG": "Paris SG",
    "Bayern Munich": "Bayern Munich",
    "Borussia Dortmund": "Dortmund",
    "RB Leipzig": "RB Leipzig",
    "Bayer Leverkusen": "Leverkusen",
    "Inter Milan": "Inter Milan",
    "AC Milan": "AC Milan",
    "Juventus": "Juventus",
    "Napoli": "Napoli",
    "Atalanta": "Atalanta",
    "Benfica": "Benfica",
    "FC Porto": "Porto",
    "Sporting CP": "Sporting CP",
    "Ajax": "Ajax",
    "PSV": "PSV",
    "Feyenoord": "Feyenoord",
    "Club Brugge": "Club Brugge",
    "Celtic": "Celtic",
    "Rangers": "Rangers",
    "Red Star Belgrade": "Red Star",
    "Shakhtar Donetsk": "Shakhtar",
    "Dinamo Zagreb": "Dinamo Zagreb",
    "Slavia Prague": "Slavia Prague",
    "Sparta Prague": "Sparta Prague",
    "Fenerbahce": "Fenerbahce",
    "Galatasaray": "Galatasaray",
    "Olympiacos": "Olympiacos",
    "Sporting": "Sporting CP",
    "Real Madrid": "Real Madrid",
    "Barcelona": "Barcelona",
    "Liverpool": "Liverpool",
    "Arsenal": "Arsenal",
    "Chelsea": "Chelsea",
    "Aston Villa": "Aston Villa",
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


def load_domestic_teams():
    if not os.path.exists("data/matches.csv"):
        return set(), pd.DataFrame()
    df = pd.read_csv("data/matches.csv")
    teams = set(df["HomeTeam"].astype(str)).union(set(df["AwayTeam"].astype(str)))
    return teams, df


def parse_openfootball_text(text, comp, known_teams):
    rows = []
    # Match lines like: "2024-09-17 18:45 Real Madrid v Stuttgart 3-1"
    pattern = re.compile(r"^\s*(\d{4}-\d{2}-\d{2})\s+(?:\d{2}:\d{2}\s+)?(.+?)\s+v\s+(.+?)(?:\s+\d+-\d+)?\s*$")
    for line in text.splitlines():
        m = pattern.match(line)
        if not m:
            continue
        dt_str, home_raw, away_raw = m.group(1), m.group(2).strip(), m.group(3).strip()
        h = normalize_team(home_raw, known_teams)
        a = normalize_team(away_raw, known_teams)
        # Only keep if at least one team is an EPL/La Liga club we track
        if h in known_teams or a in known_teams:
            rows.append({
                "Date": pd.to_datetime(dt_str, errors="coerce"),
                "Competition": comp,
                "HomeTeam": h,
                "AwayTeam": a,
                "Season": "",
            })
    return rows


def fetch_openfootball(known_teams):
    rows = []
    for comp, urls in OPENFOOTBALL_URLS.items():
        for url in urls:
            try:
                r = requests.get(url, headers=HEADERS, timeout=20)
                if r.status_code != 200:
                    print(f"[warn] OpenFootball {comp} HTTP {r.status_code}")
                    continue
                parsed = parse_openfootball_text(r.text, comp, known_teams)
                print(f"[ok] OpenFootball {comp}: {len(parsed)} EPL/LaLiga club fixtures")
                rows.extend(parsed)
                break
            except Exception as e:
                print(f"[warn] OpenFootball {comp} failed: {e}")
    return rows


def build_midweek_proxy(matches_df, known_teams):
    """
    Fallback when external UEFA endpoints return 403:
    Estimate European/midweek fatigue dates from domestic congestion windows
    (Tue/Wed/Thu fixtures or short turnarounds between league matches).
    """
    rows = []
    if matches_df.empty:
        return rows

    df = matches_df.copy()
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df = df.dropna(subset=["Date"]).sort_values(["league", "season", "Date"])

    for (lg, sn), g in df.groupby(["league", "season"]):
        team_dates = {}
        for _, r in g.iterrows():
            d = r["Date"]
            for t in (str(r["HomeTeam"]), str(r["AwayTeam"])):
                team_dates.setdefault(t, []).append(d)

        for team, dates in team_dates.items():
            dates = sorted(set(dates))
            if len(dates) < 5:
                continue
            # Estimate midweek fixture dates between consecutive league games
            # when the gap is typical of a midweek European round (3–5 days apart)
            # or when the league match itself is Tue/Wed/Thu.
            for i, d in enumerate(dates):
                if d.weekday() in (1, 2, 3):  # Tue, Wed, Thu
                    rows.append({
                        "Date": d - pd.Timedelta(days=2),
                        "Competition": "Midweek-Proxy",
                        "HomeTeam": team,
                        "AwayTeam": "EuropeanOpponent",
                        "Season": str(sn),
                    })
                if i > 0:
                    gap = (d - dates[i - 1]).days
                    if 2 <= gap <= 4:
                        mid_d = dates[i - 1] + pd.Timedelta(days=gap // 2)
                        rows.append({
                            "Date": mid_d,
                            "Competition": "European-Congestion-Proxy",
                            "HomeTeam": team,
                            "AwayTeam": "EuropeanOpponent",
                            "Season": str(sn),
                        })
    return rows


def fetch_european_matches(out_dir="data"):
    os.makedirs(out_dir, exist_ok=True)
    known_teams, matches_df = load_domestic_teams()
    if not known_teams:
        print("[warn] data/matches.csv missing; run fetch_data.py first.")
        pd.DataFrame(columns=["Date", "Competition", "HomeTeam", "AwayTeam", "Season"]).to_csv(
            os.path.join(out_dir, "european_matches.csv"), index=False
        )
        return pd.DataFrame()

    # 1) Try OpenFootball GitHub raw
    rows = fetch_openfootball(known_teams)

    # 2) If external UEFA data is blocked/empty, use domestic midweek congestion proxy
    if len(rows) < 10:
        print("[info] Using domestic midweek congestion proxy for European fatigue...")
        proxy_rows = build_midweek_proxy(matches_df, known_teams)
        rows.extend(proxy_rows)
        print(f"[info] Proxy rows generated: {len(proxy_rows)}")

    if rows:
        df = pd.DataFrame(rows)
        df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
        df = df.dropna(subset=["Date"])
        df = df.drop_duplicates(subset=["Date", "Competition", "HomeTeam", "AwayTeam"]).sort_values("Date")
    else:
        df = pd.DataFrame(columns=["Date", "Competition", "HomeTeam", "AwayTeam", "Season"])

    out_path = os.path.join(out_dir, "european_matches.csv")
    df.to_csv(out_path, index=False)
    print(f"[saved] {out_path} ({len(df)} European/proxy matches)")
    return df


if __name__ == "__main__":
    fetch_european_matches()