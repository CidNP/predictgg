import os
import requests
import pandas as pd

BASE = "https://www.football-data.co.uk/mmz4281/{season}/{div}.csv"
SEASONS = ["2021", "2122", "2223", "2324", "2425", "2526", "2627"]
LEAGUES = {"E0": "EPL", "SP1": "LaLiga"}
HEADERS = {"User-Agent": "Mozilla/5.0 (research-bot)"}
KEEP = [
    "league", "season", "Date", "Time", "HomeTeam", "AwayTeam",
    "FTHG", "FTAG", "FTR", "HS", "AS", "HST", "AST",
    "HF", "AF", "HC", "AC", "HY", "AY", "HR", "AR"
]

def download_match_data(out_dir="data"):
    os.makedirs(out_dir, exist_ok=True)
    frames = []

    for season in SEASONS:
        for div, league in LEAGUES.items():
            url = BASE.format(season=season, div=div)
            try:
                r = requests.get(url, headers=HEADERS, timeout=25)
                r.raise_for_status()
                path = os.path.join(out_dir, f"{league}_{season}.csv")
                with open(path, "wb") as f:
                    f.write(r.content)

                df = pd.read_csv(path)
                df["league"] = league
                df["season"] = season
                frames.append(df)
                print(f"[ok] {league} {season}: {len(df)} rows")
            except Exception as e:
                print(f"[skip] {league} {season}: {e}")

    if not frames:
        raise RuntimeError("No match data downloaded. Check internet access.")

    full = pd.concat(frames, ignore_index=True)

    for c in KEEP:
        if c not in full.columns:
            if c in ["league", "season", "Date", "Time", "HomeTeam", "AwayTeam", "FTR"]:
                full[c] = ""
            else:
                full[c] = 0

    full = full[KEEP].copy()
    full["Date"] = pd.to_datetime(full["Date"], dayfirst=True, errors="coerce")
    full = full.dropna(subset=["Date", "HomeTeam", "AwayTeam", "FTR"])

    stat_cols = ["FTHG", "FTAG", "HS", "AS", "HST", "AST", "HF", "AF", "HC", "AC", "HY", "AY", "HR", "AR"]
    for c in stat_cols:
        full[c] = pd.to_numeric(full[c], errors="coerce").fillna(0)

    full = full.dropna(subset=["FTHG", "FTAG"]).reset_index(drop=True)
    full = full.sort_values(["Date", "league", "HomeTeam"]).reset_index(drop=True)

    out_path = os.path.join(out_dir, "matches.csv")
    full.to_csv(out_path, index=False)
    print(f"[saved] {out_path} ({len(full)} matches)")
    return full


if __name__ == "__main__":
    download_match_data()