import json
import os
import pandas as pd
import numpy as np


def safe_read_csv(path):
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except Exception:
        return pd.DataFrame()


def safe_read_json(path):
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        return {}
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def pretty_season(s):
    s = str(s)
    if len(s) == 4 and s.isdigit():
        return f"20{s[:2]}/20{s[2:]}"
    return s


def build_board_data():
    upcoming = safe_read_csv("outputs/upcoming_predictions.csv")
    live = safe_read_csv("outputs/live_predictions.csv")
    tables = safe_read_csv("outputs/table_projections.csv")
    features = safe_read_csv("data/features.csv")
    preds = safe_read_csv("outputs/backtest_predictions.csv")
    metrics = safe_read_json("outputs/metrics_summary.json")
    season_players = safe_read_json("data/season_players.json")
    fpl_players = safe_read_csv("data/fpl_players_current.csv")

    today = pd.Timestamp.today()
    day_iso = today.strftime("%Y-%m-%d")
    day_compact = today.strftime("%Y%m%d")

    # ---- Live rows ----
    live_rows = []
    if not live.empty:
        for _, r in live.iterrows():
            live_rows.append({
                "league": str(r.get("League", "")),
                "home": str(r.get("HomeTeam", "")),
                "away": str(r.get("AwayTeam", "")),
                "score": f"{int(float(r.get('HomeScore', 0)))}–{int(float(r.get('AwayScore', 0)))}",
                "clock": str(r.get("Clock", "LIVE")),
                "p_H": round(float(r.get("p_H_live", 0)) * 100, 1),
                "p_D": round(float(r.get("p_D_live", 0)) * 100, 1),
                "p_A": round(float(r.get("p_A_live", 0)) * 100, 1),
                "called": str(r.get("Called", "")),
                "called_prob": round(float(r.get("CalledProb", 0)) * 100, 1),
                "lineup_status": str(r.get("LineupStatus", "Not available")),
                "home_avail": round(float(r.get("HomeAttackAvailAdj", 0)), 2),
                "away_avail": round(float(r.get("AwayAttackAvailAdj", 0)), 2),
                "home_euro": int(float(r.get("HomeEuroDays", 30))),
                "away_euro": int(float(r.get("AwayEuroDays", 30))),
            })

    # ---- Upcoming calls ----
    upcoming_rows = []
    if not upcoming.empty:
        for _, r in upcoming.iterrows():
            called = str(r.get("Called", ""))
            called_prob = round(float(r.get("CalledProb", 0)) * 100, 1)
            side_label = {"H": "HOME WIN", "D": "DRAW", "A": "AWAY WIN"}.get(called, called)

            if called_prob >= 80:
                stars = 5
            elif called_prob >= 70:
                stars = 4
            elif called_prob >= 60:
                stars = 3
            elif called_prob >= 50:
                stars = 2
            else:
                stars = 1

            upcoming_rows.append({
                "date": str(r.get("Date", ""))[:10],
                "league": str(r.get("League", "")),
                "home": str(r.get("HomeTeam", "")),
                "away": str(r.get("AwayTeam", "")),
                "p_H": round(float(r.get("p_H", 0)) * 100, 1),
                "p_D": round(float(r.get("p_D", 0)) * 100, 1),
                "p_A": round(float(r.get("p_A", 0)) * 100, 1),
                "called": called,
                "called_label": side_label,
                "called_prob": called_prob,
                "stars": stars,
                "home_elo": int(float(r.get("HomeElo", 1500))),
                "away_elo": int(float(r.get("AwayElo", 1500))),
                "home_rest": int(float(r.get("HomeRest", 7))),
                "away_rest": int(float(r.get("AwayRest", 7))),
                "home_stab": round(float(r.get("HomeStability", 0.8)), 2),
                "away_stab": round(float(r.get("AwayStability", 0.8)), 2),
                "home_euro_days": int(float(r.get("HomeEuroDays", 30))),
                "away_euro_days": int(float(r.get("AwayEuroDays", 30))),
            })

    # ---- Table projections top 5 per league-season ----
    proj_rows = []
    if not tables.empty:
        tables["season"] = tables["season"].astype(str)
        for (lg, sn), g in tables.groupby(["league", "season"]):
            top5 = g.sort_values("projected_rank").head(5)
            for _, r in top5.iterrows():
                proj_rows.append({
                    "league": str(lg),
                    "season": pretty_season(sn),
                    "team": str(r.get("team", "")),
                    "proj_rank": int(r.get("projected_rank", 0)),
                    "proj_pts": round(float(r.get("projected_pts_mean", 0)), 1),
                    "actual_rank": int(r.get("actual_rank", 0)),
                    "actual_pts": int(r.get("actual_pts", 0)),
                })

    # ---- Team profiles (for search) ----
    fpl_by_team = {}
    if not fpl_players.empty:
        for _, r in fpl_players.iterrows():
            t = str(r.get("team", "")).strip()
            fpl_by_team.setdefault(t, []).append({
                "player": str(r.get("player", "")),
                "minutes": int(pd.to_numeric(r.get("minutes", 0), errors="coerce") or 0),
                "goals": int(pd.to_numeric(r.get("goals", 0), errors="coerce") or 0),
                "assists": int(pd.to_numeric(r.get("assists", 0), errors="coerce") or 0),
                "availability": round(float(pd.to_numeric(r.get("availability", 1.0), errors="coerce") or 1.0), 2),
                "goal_share": round(float(pd.to_numeric(r.get("goal_share", 0), errors="coerce") or 0), 3),
                "assist_share": round(float(pd.to_numeric(r.get("assist_share", 0), errors="coerce") or 0), 3),
            })
        for plist in fpl_by_team.values():
            plist.sort(key=lambda x: (x["goals"] * 3 + x["assists"] * 2 + x["minutes"] / 200.0), reverse=True)

    team_profiles = {}
    team_keys_by_name = {}

    if not features.empty and not tables.empty:
        features["Date"] = pd.to_datetime(features["Date"], errors="coerce")
        features["league"] = features["league"].astype(str)
        features["season"] = features["season"].astype(str)
        features["HomeTeam"] = features["HomeTeam"].astype(str)
        features["AwayTeam"] = features["AwayTeam"].astype(str)

        preds_work = preds.copy()
        if not preds_work.empty:
            preds_work["Date"] = pd.to_datetime(preds_work["Date"], errors="coerce")
            preds_work["league"] = preds_work["league"].astype(str)
            preds_work["season"] = preds_work["season"].astype(str)
            preds_work["HomeTeam"] = preds_work["HomeTeam"].astype(str)
            preds_work["AwayTeam"] = preds_work["AwayTeam"].astype(str)

        tables_work = tables.copy()
        tables_work["league"] = tables_work["league"].astype(str)
        tables_work["season"] = tables_work["season"].astype(str)
        tables_work["team"] = tables_work["team"].astype(str)

        for (lg, sn), tgroup in tables_work.groupby(["league", "season"]):
            fgroup = features[(features["league"] == lg) & (features["season"] == sn)]
            pgroup = preds_work[(preds_work["league"] == lg) & (preds_work["season"] == sn)] if not preds_work.empty else pd.DataFrame()

            for _, tr in tgroup.iterrows():
                team = str(tr["team"])
                key = f"{lg}|{sn}|{team}"

                th = fgroup[fgroup["HomeTeam"] == team]
                ta = fgroup[fgroup["AwayTeam"] == team]
                all_f = fgroup[(fgroup["HomeTeam"] == team) | (fgroup["AwayTeam"] == team)]

                def avg_pair(c1, c2, default=0.0):
                    vals = pd.concat([
                        th[c1] if c1 in th.columns else pd.Series(dtype=float),
                        ta[c2] if c2 in ta.columns else pd.Series(dtype=float),
                    ]).dropna()
                    return round(float(vals.mean()), 2) if len(vals) else default

                # Backtest stats for this team-season
                bt_h = pgroup[pgroup["HomeTeam"] == team] if not pgroup.empty else pd.DataFrame()
                bt_a = pgroup[pgroup["AwayTeam"] == team] if not pgroup.empty else pd.DataFrame()
                bt_all = pgroup[(pgroup["HomeTeam"] == team) | (pgroup["AwayTeam"] == team)] if not pgroup.empty else pd.DataFrame()

                wins = draws = losses = 0
                bt_brier = None
                recent_matches = []
                if not bt_all.empty:
                    for _, mr in bt_all.sort_values("Date").iterrows():
                        h_t = str(mr["HomeTeam"])
                        a_t = str(mr["AwayTeam"])
                        ftr = str(mr["FTR"])
                        if h_t == team:
                            is_win = ftr == "H"
                            is_draw = ftr == "D"
                        else:
                            is_win = ftr == "A"
                            is_draw = ftr == "D"
                        if is_win:
                            wins += 1
                        elif is_draw:
                            draws += 1
                        else:
                            losses += 1
                        called_side = str(mr.get("called_side", ""))
                        hit = (called_side == ftr)
                        if h_t == team:
                            p_team = float(mr.get("p_H_player", 0))
                        else:
                            p_team = float(mr.get("p_A_player", 0))
                        recent_matches.append({
                            "date": str(mr["Date"])[:10],
                            "opponent": a_t if h_t == team else h_t,
                            "home": h_t == team,
                            "score": f"{int(mr.get('FTHG', 0))}-{int(mr.get('FTAG', 0))}",
                            "result": ftr,
                            "called": called_side,
                            "called_prob": round(float(mr.get("p_H_player" if called_side == "H" else ("p_D_player" if called_side == "D" else "p_A_player"), 0)) * 100, 1),
                            "hit": bool(hit),
                            "brier": round(float(mr.get("brier_player", 0)), 3),
                            "team_win_prob": round(p_team * 100, 1),
                        })
                    bt_brier = round(float(bt_all["brier_player"].mean()), 4)
                    recent_matches = recent_matches[-8:][::-1]

                # Players: season_players.json first, FPL fallback for latest EPL
                plist = season_players.get(key, [])
                if not plist and lg == "EPL":
                    plist = fpl_by_team.get(team, [])
                    if not plist:
                        # simple substring fallback
                        for ft, fps in fpl_by_team.items():
                            if team.lower() in ft.lower() or ft.lower() in team.lower():
                                plist = fps
                                break

                team_profiles[key] = {
                    "league": lg,
                    "season": sn,
                    "season_pretty": pretty_season(sn),
                    "team": team,
                    "projected_rank": int(tr.get("projected_rank", 0)),
                    "projected_pts_mean": round(float(tr.get("projected_pts_mean", 0)), 1),
                    "projected_pts_p10": round(float(tr.get("projected_pts_p10", 0)), 1) if "projected_pts_p10" in tr else None,
                    "projected_pts_p90": round(float(tr.get("projected_pts_p90", 0)), 1) if "projected_pts_p90" in tr else None,
                    "actual_rank": int(tr.get("actual_rank", 0)),
                    "actual_pts": int(tr.get("actual_pts", 0)),
                    "wins": wins,
                    "draws": draws,
                    "losses": losses,
                    "backtest_matches": int(len(bt_all)),
                    "team_brier": bt_brier,
                    "avg_elo": avg_pair("home_elo", "away_elo", 1500.0),
                    "avg_ppg": avg_pair("home_ppg", "away_ppg", 1.3),
                    "avg_gd": avg_pair("home_gd", "away_gd", 0.0),
                    "avg_rest": avg_pair("home_rest", "away_rest", 7.0),
                    "avg_euro_days": avg_pair("home_euro_days", "away_euro_days", 30.0),
                    "avg_euro_last7": avg_pair("home_euro_last7", "away_euro_last7", 0.0),
                    "avg_lineup_stability": avg_pair("home_lineup_stability", "away_lineup_stability", 0.75),
                    "avg_attack_availability": avg_pair("home_attack_availability", "away_attack_availability", 0.70),
                    "avg_top_scorer_share": avg_pair("home_top_scorer_share", "away_top_scorer_share", 0.30),
                    "avg_top_assist_share": avg_pair("home_top_assist_share", "away_top_assist_share", 0.20),
                    "players": plist[:8],
                    "recent_matches": recent_matches,
                }
                team_keys_by_name.setdefault(team.lower(), []).append(key)

    # Sort keys per team by season descending
    team_index = {}
    for nm_lower, keys in team_keys_by_name.items():
        team_index[nm_lower] = sorted(keys, key=lambda k: k.split("|")[1], reverse=True)
    all_team_names = sorted({k.split("|")[2] for k in team_profiles.keys()})

    summary = metrics.get("summary", [])
    metrics_map = {x.get("model"): x for x in summary if isinstance(x, dict)}
    player_m = metrics_map.get("ranking_plus_player", {})
    base_m = metrics_map.get("ranking_elo", {})

    board = {
        "generated": day_iso,
        "day": day_compact,
        "live": live_rows,
        "upcoming": upcoming_rows,
        "projections": proj_rows,
        "team_profiles": team_profiles,
        "team_index": team_index,
        "all_teams": all_team_names,
        "metrics": {
            "n": int(player_m.get("n", 0)),
            "accuracy": round(float(player_m.get("accuracy", 0)) * 100, 1),
            "brier_player": round(float(player_m.get("brier", 0)), 4),
            "brier_base": round(float(base_m.get("brier", 0)), 4),
            "rps": round(float(player_m.get("rps", 0)), 4),
            "log_loss": round(float(player_m.get("log_loss", 0)), 4),
            "reliability": round(float(metrics.get("murphy_home_win", {}).get("reliability", 0)), 4),
            "resolution": round(float(metrics.get("murphy_home_win", {}).get("resolution", 0)), 4),
        }
    }

    os.makedirs("data", exist_ok=True)
    with open("data/board.json", "w", encoding="utf-8") as f:
        json.dump(board, f, indent=2)

    return board


def render_index_html(board):
    board_json = json.dumps(board).replace("</", "<\\/")

    html_doc = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Sharpz Football — tonight</title>
<meta name="description" content="Tonight's board and team search.">
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Archivo:wght@500;600;700;800&family=IBM+Plex+Mono:wght@400;500;600&family=IBM+Plex+Sans:wght@400;500;600&display=swap">
<style>
  :root {
    --bg: #0A0D12; --panel: #0E1219; --line: #1C232E;
    --ink: #ECEFF4; --mid: #8B98A9; --dim: #6B7A8D; --hot: #FF6B2C;
  }
  * { box-sizing: border-box; }
  body { margin: 0; background: var(--bg); color: var(--ink);
         font-family: 'IBM Plex Sans', system-ui, sans-serif;
         overflow-x: hidden; }
  a { color: var(--hot); text-decoration: none; }
  a:hover { color: #FF8A52; }
  .wrap { max-width: 860px; margin: 0 auto; padding: 0 16px; }
  @media (min-width: 720px) { .wrap { padding: 0 32px; } }
  .mono { font-family: 'IBM Plex Mono', monospace; }
  .arch { font-family: 'Archivo', sans-serif; }

  .pick { display: flex; gap: 14px; align-items: baseline;
          padding: 22px 0; border-top: 1px solid var(--line); }
  .rank { font-family: 'IBM Plex Mono', monospace; font-size: 12px;
          color: var(--hot); letter-spacing: 1px; min-width: 52px;
          flex: 0 0 auto; }
  .who  { flex: 1 1 auto; min-width: 0; }
  .nm   { font-family: 'Archivo', sans-serif; font-weight: 700;
          font-size: 25px; letter-spacing: -0.5px; line-height: 1.15; }
  .mk   { font-family: 'IBM Plex Mono', monospace; font-size: 12px;
          letter-spacing: 1.6px; color: var(--hot); margin-top: 6px; }
  .vs   { color: var(--dim); font-size: 14px; margin-top: 5px; }
  .ctx  { color: var(--dim); font-size: 12px; margin-top: 5px; font-family: 'IBM Plex Mono', monospace; }
  .num  { text-align: right; flex: 0 0 auto; }
  .big  { font-family: 'Archivo', sans-serif; font-weight: 700;
          font-size: 29px; letter-spacing: -0.5px; }
  .unit { font-family: 'IBM Plex Mono', monospace; font-size: 11px;
          color: var(--dim); letter-spacing: 1px; margin-top: 3px; }
  @media (max-width: 520px) {
    .nm { font-size: 21px; } .big { font-size: 24px; }
    .rank { min-width: 40px; }
  }
  .band-btn {
    font-family: 'IBM Plex Mono', monospace; font-size: 12px;
    letter-spacing: 0.6px; padding: 7px 13px; border-radius: 999px;
    cursor: pointer; transition: all .12s;
    border: 1px solid var(--line); background: transparent; color: var(--mid);
  }
  .band-btn.active {
    border-color: var(--hot); background: var(--hot); color: #0A0D12; font-weight: 600;
  }
  .search-input {
    background: var(--panel); border: 1px solid var(--line); color: var(--ink);
    font-family: 'IBM Plex Mono', monospace; font-size: 13px;
    padding: 9px 13px; border-radius: 999px; outline: none; width: 220px;
  }
  .search-input:focus { border-color: var(--hot); }
  .team-card { background: var(--panel); border: 1px solid var(--line); border-radius: 12px; padding: 18px; margin: 14px 0; }
  .team-grid { display: grid; grid-template-columns: repeat(4, 1fr); gap: 10px; margin: 12px 0; }
  @media (max-width: 620px) { .team-grid { grid-template-columns: repeat(2, 1fr); } }
  .mini { background: #121821; border: 1px solid var(--line); border-radius: 8px; padding: 10px; }
  .mini .l { font-family: 'IBM Plex Mono', monospace; font-size: 10px; color: var(--dim); text-transform: uppercase; }
  .mini .v { font-family: 'Archivo', sans-serif; font-weight: 700; font-size: 18px; margin-top: 3px; }
</style>
</head>
<body>

<div style="border-bottom: 1px solid var(--line)">
  <div class="wrap" style="padding-top: 20px; padding-bottom: 20px; display: flex; flex-wrap: wrap; gap: 18px; align-items: center; justify-content: space-between">
    <div style="display: flex; align-items: center; gap: 12px">
      <svg width="32" height="32" viewBox="0 0 32 32" role="img" aria-label="Sharpz Football">
        <circle cx="16" cy="16" r="14" fill="#FF6B2C"></circle>
        <polygon points="16,5 24,11 21,23 11,23 8,11" fill="none" stroke="#0A0D12" stroke-width="1.7"></polygon>
        <path d="M16 5 L16 11 M21 23 L24 11 M11 23 L8 11" stroke="#0A0D12" stroke-width="1.5"></path>
      </svg>
      <div style="line-height: 1">
        <div class="arch" style="font-weight: 800; font-size: 19px; letter-spacing: -0.4px">SHARPZ</div>
        <div class="mono" style="font-size: 9px; letter-spacing: 3.4px; color: var(--hot); margin-top: 3px">FOOTBALL</div>
      </div>
    </div>
    <div style="display: flex; flex-wrap: wrap; gap: 20px; align-items: center">
      <input id="teamSearch" class="search-input" list="teamList" placeholder="Search team (e.g. Chelsea)..." autocomplete="off">
      <datalist id="teamList"></datalist>
      <a href="performance.html" style="color: var(--mid); text-decoration: none; font-size: 15px">Performance</a>
    </div>
  </div>
</div>

<div class="wrap" style="padding-top: 54px; padding-bottom: 80px">
  <h1 class="arch" style="font-weight: 800; font-size: 46px; line-height: 1.02; letter-spacing: -1.6px; margin: 0 0 10px">
    Tonight
  </h1>
  <div class="mono" id="dateline" style="font-size: 12px; letter-spacing: 1px; color: var(--dim); margin-bottom: 24px"></div>

  <!-- TEAM FOCUS PANEL (shown when searching a team) -->
  <div id="teamFocusWrap" hidden style="margin-bottom: 36px">
    <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:10px">
      <h2 class="arch" id="teamFocusTitle" style="font-weight:800; font-size:32px; letter-spacing:-0.9px; margin:0"></h2>
      <button class="band-btn" onclick="clearTeamSearch()">← Back to full board</button>
    </div>
    <div id="teamFocusContent"></div>
  </div>

  <!-- STANDARD BOARD SECTIONS -->
  <div id="standardBoard">
    <div id="liveWrap" hidden style="margin-bottom: 34px">
      <div style="display: flex; flex-wrap: wrap; gap: 12px; align-items: baseline; justify-content: space-between; margin: 14px 0 4px">
        <h2 class="arch" style="font-weight: 800; font-size: 30px; letter-spacing: -0.9px; margin: 0; color: #FF6B6B">Live Now</h2>
        <div class="mono" id="liveMeta" style="font-size: 11px; letter-spacing: 1.4px; color: var(--dim)"></div>
      </div>
      <div id="liveList"></div>
    </div>

    <div style="display: flex; flex-wrap: wrap; gap: 12px; align-items: baseline; justify-content: space-between; margin: 28px 0 4px">
      <h2 class="arch" style="font-weight: 800; font-size: 30px; letter-spacing: -0.9px; margin: 0">Upcoming Calls</h2>
      <div class="mono" id="upcomingMeta" style="font-size: 11px; letter-spacing: 1.4px; color: var(--dim)"></div>
    </div>

    <div style="display: flex; flex-wrap: wrap; gap: 8px; margin: 14px 0 8px" id="leagueTabs">
      <button class="band-btn active" data-league="All">All</button>
      <button class="band-btn" data-league="EPL">EPL</button>
      <button class="band-btn" data-league="LaLiga">La Liga</button>
    </div>

    <div style="display: flex; flex-wrap: wrap; gap: 8px; margin: 6px 0 14px" id="bandTabs">
      <button class="band-btn active" data-band="all">All calls</button>
      <button class="band-btn" data-band="80">80%+</button>
      <button class="band-btn" data-band="70">70-80%</button>
      <button class="band-btn" data-band="60">60-70%</button>
    </div>

    <div id="picks"></div>

    <div style="margin-top: 54px">
      <div style="display: flex; flex-wrap: wrap; gap: 12px; align-items: baseline; justify-content: space-between; margin-bottom: 8px">
        <h2 class="arch" style="font-weight: 800; font-size: 30px; letter-spacing: -0.9px; margin: 0">Projected Table</h2>
        <a href="performance.html" class="mono" style="font-size: 11px; letter-spacing: 1.2px; color: var(--hot)">FULL PERFORMANCE →</a>
      </div>
      <div id="projections"></div>
    </div>

    <div style="margin-top: 54px">
      <div style="display: flex; flex-wrap: wrap; gap: 12px; align-items: baseline; justify-content: space-between; margin-bottom: 8px">
        <h2 class="arch" style="font-weight: 800; font-size: 30px; letter-spacing: -0.9px; margin: 0">Out-of-Sample Snapshot</h2>
        <a href="performance.html" class="mono" style="font-size: 11px; letter-spacing: 1.2px; color: var(--hot)">DETAILS →</a>
      </div>
      <div id="metricsBox" class="mono" style="border-top: 1px solid var(--line); padding-top: 14px; font-size: 13px; color: var(--mid); line-height: 1.9"></div>
    </div>
  </div>

  <div id="foot" class="mono" style="margin-top: 34px; padding-top: 18px; border-top: 1px solid var(--line); font-size: 12px; line-height: 1.8; color: var(--dim); letter-spacing: 0.3px"></div>
</div>

<script>
const BOARD = __BOARD_JSON__;

const esc = s => String(s == null ? '' : s).replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const SIDES = { H: 'HOME WIN', D: 'DRAW', A: 'AWAY WIN' };

let currentLeague = 'All';
let currentBand = 'all';

function dayText(d) {
  if (!/^\d{8}$/.test(d || '')) return BOARD.generated || '';
  const dt = new Date(+d.slice(0,4), +d.slice(4,6) - 1, +d.slice(6,8));
  return dt.toLocaleDateString('en-US', { weekday: 'long', month: 'long', day: 'numeric' }).toUpperCase();
}

function populateTeamList() {
  const dl = document.getElementById('teamList');
  const teams = BOARD.all_teams || [];
  dl.innerHTML = teams.map(t => `<option value="${esc(t)}"></option>`).join('');
}

function findTeamProfile(query) {
  const q = query.trim().toLowerCase();
  if (!q) return null;
  const idx = BOARD.team_index || {};
  let keys = idx[q];
  if (!keys) {
    for (const k of Object.keys(idx)) {
      if (k.includes(q) || q.includes(k)) { keys = idx[k]; break; }
    }
  }
  if (!keys || !keys.length) return null;
  const key = keys[0];
  return { key, profile: (BOARD.team_profiles || {})[key] };
}

function renderTeamFocus(query) {
  const res = findTeamProfile(query);
  const wrap = document.getElementById('teamFocusWrap');
  const std = document.getElementById('standardBoard');
  const box = document.getElementById('teamFocusContent');
  if (!res) {
    wrap.hidden = true;
    std.hidden = false;
    return;
  }
  const p = res.profile;
  wrap.hidden = false;
  std.hidden = true;

  document.getElementById('teamFocusTitle').textContent = p.team + ' — ' + p.league + ' ' + p.season_pretty;

  const upcomingForTeam = (BOARD.upcoming || []).filter(u => u.home === p.team || u.away === p.team);
  const liveForTeam = (BOARD.live || []).filter(l => l.home === p.team || l.away === p.team);

  const upcomingHtml = upcomingForTeam.length
    ? upcomingForTeam.map(u => `
        <div style="padding:10px 0;border-bottom:1px solid var(--line)">
          <strong>${esc(u.home)} vs ${esc(u.away)}</strong> · ${esc(u.league)} · ${esc(u.date)}<br>
          <span class="mono" style="color:var(--dim)">H ${u.p_H}% · D ${u.p_D}% · A ${u.p_A}% — Called ${esc(u.called_label)} (${u.called_prob}%) · Euro ${u.home_euro_days}d/${u.away_euro_days}d</span>
        </div>`).join('')
    : `<div class="mono" style="color:var(--dim);padding:8px 0">No upcoming EPL/La Liga fixture listed right now for ${esc(p.team)}.</div>`;

  const liveHtml = liveForTeam.length
    ? liveForTeam.map(l => `
        <div style="padding:10px 0;border-bottom:1px solid #5a2020;color:#ff9c9c">
          <strong>LIVE: ${esc(l.home)} ${esc(l.score)} ${esc(l.away)} (${esc(l.clock)})</strong><br>
          <span class="mono">Pre/Live: H ${l.p_H}% · D ${l.p_D}% · A ${l.p_A}% · Lineup: ${esc(l.lineup_status)} · Avail ${l.home_avail}/${l.away_avail}</span>
        </div>`).join('')
    : '';

  const playersHtml = (p.players && p.players.length)
    ? `<table style="width:100%;border-collapse:collapse;margin-top:8px;font-size:13px">
        <thead><tr style="color:var(--dim);text-align:left"><th>Player</th><th>Min</th><th>G</th><th>A</th><th>Goal%</th><th>Assist%</th><th>Avail</th></tr></thead>
        <tbody>${p.players.map(pl => `<tr style="border-top:1px solid var(--line)">
          <td><strong>${esc(pl.player)}</strong></td><td>${pl.minutes}</td><td>${pl.goals}</td><td>${pl.assists}</td>
          <td>${(pl.goal_share*100).toFixed(1)}%</td><td>${(pl.assist_share*100).toFixed(1)}%</td><td>${(pl.availability*100).toFixed(0)}%</td>
        </tr>`).join('')}</tbody></table>`
    : `<div class="mono" style="color:var(--dim);margin-top:8px">No player list found for this team-season in current data.</div>`;

  const recentHtml = (p.recent_matches && p.recent_matches.length)
    ? p.recent_matches.map(m => `
        <div style="display:flex;justify-content:space-between;gap:10px;padding:6px 0;border-bottom:1px solid var(--line);font-size:13px">
          <span>${esc(m.date)} · <strong>${m.home ? 'vs' : '@'} ${esc(m.opponent)}</strong> (${esc(m.score)}) · Called ${esc(m.called)} (${m.called_prob}%)</span>
          <span class="mono" style="color:${m.hit ? '#6ee7b7' : '#f87171'}">${m.hit ? '✓' : '✗'} · Brier ${m.brier}</span>
        </div>`).join('')
    : `<div class="mono" style="color:var(--dim)">No recent backtest rows for this selection.</div>`;

  box.innerHTML = `
    ${liveHtml ? `<div class="team-card" style="border-color:#5a2020">${liveHtml}</div>` : ''}

    <div class="team-card">
      <div class="team-grid">
        <div class="mini"><div class="l">Projected Rank</div><div class="v">#${p.projected_rank}</div></div>
        <div class="mini"><div class="l">Projected Pts</div><div class="v">${p.projected_pts_mean} <span class="mono" style="font-size:11px;color:var(--dim)">(${p.projected_pts_p10 ?? '–'}–${p.projected_pts_p90 ?? '–'})</span></div></div>
        <div class="mini"><div class="l">Actual Rank / Pts</div><div class="v">#${p.actual_rank} / ${p.actual_pts}</div></div>
        <div class="mini"><div class="l">Backtest Record</div><div class="v">${p.wins}–${p.draws}–${p.losses}</div></div>
      </div>
      <div class="mono" style="font-size:12px;color:var(--mid);line-height:1.8">
        Avg Elo: <strong>${p.avg_elo}</strong> · PPG: <strong>${p.avg_ppg}</strong> · GD/game: <strong>${p.avg_gd}</strong> · Rest: <strong>${p.avg_rest}d</strong> · Euro: <strong>${p.avg_euro_days}d (${p.avg_euro_last7} in last 7d)</strong><br>
        Lineup Stability: <strong>${p.avg_lineup_stability}</strong> · Attack Availability: <strong>${p.avg_attack_availability}</strong> · Top Scorer Share: <strong>${(p.avg_top_scorer_share*100).toFixed(1)}%</strong> · Top Assist Share: <strong>${(p.avg_top_assist_share*100).toFixed(1)}%</strong> · Team Brier: <strong>${p.team_brier ?? '–'}</strong>
      </div>
      <h4 class="arch" style="margin:16px 0 4px">Top Players</h4>
      ${playersHtml}
      <h4 class="arch" style="margin:16px 0 4px">Upcoming Fixtures</h4>
      ${upcomingHtml}
      <h4 class="arch" style="margin:16px 0 4px">Recent Backtested Matches</h4>
      ${recentHtml}
    </div>
  `;
}

function clearTeamSearch() {
  document.getElementById('teamSearch').value = '';
  document.getElementById('teamFocusWrap').hidden = true;
  document.getElementById('standardBoard').hidden = false;
}

function renderLive() {
  const wrap = document.getElementById('liveWrap');
  const list = document.getElementById('liveList');
  const meta = document.getElementById('liveMeta');
  const rows = BOARD.live || [];
  if (!rows.length) { wrap.hidden = true; return; }
  wrap.hidden = false;
  meta.textContent = rows.length + ' LIVE';
  list.innerHTML = rows.map(r => `
    <div class="pick">
      <div class="rank">LIVE</div>
      <div class="who">
        <div class="nm">${esc(r.home)} vs ${esc(r.away)}</div>
        <div class="mk">${esc(r.league)} · ${esc(r.clock)} · ${esc(r.score)}</div>
        <div class="vs">Pre/Live: H ${r.p_H}% · D ${r.p_D}% · A ${r.p_A}%</div>
        <div class="ctx">Lineup: ${esc(r.lineup_status)} · Avail ${r.home_avail}/${r.away_avail} · Euro ${r.home_euro}d/${r.away_euro}d</div>
      </div>
      <div class="num">
        <div class="big">${r.called_prob}%</div>
        <div class="unit">${esc(SIDES[r.called] || r.called)}</div>
      </div>
    </div>`).join('');
}

function getFilteredUpcoming() {
  return (BOARD.upcoming || []).filter(r => {
    if (currentLeague !== 'All' && r.league !== currentLeague) return false;
    if (currentBand === '80') return r.called_prob >= 80;
    if (currentBand === '70') return r.called_prob >= 70 && r.called_prob < 80;
    if (currentBand === '60') return r.called_prob >= 60 && r.called_prob < 70;
    return true;
  });
}

function renderUpcoming() {
  const box = document.getElementById('picks');
  const meta = document.getElementById('upcomingMeta');
  const rows = getFilteredUpcoming();
  meta.textContent = rows.length + ' CALLS';
  if (!rows.length) {
    box.innerHTML = `<div style="border-top: 1px solid var(--line); padding: 30px 0; font-size: 17px; color: var(--mid)">Nothing on the board in this band right now.</div>`;
    return;
  }
  box.innerHTML = rows.map(r => `
    <div class="pick">
      <div class="rank">${'★'.repeat(r.stars)}</div>
      <div class="who">
        <div class="nm">${esc(r.home)} vs ${esc(r.away)}</div>
        <div class="mk">${esc(r.league)} · ${esc(r.date)}</div>
        <div class="vs">H ${r.p_H}% · D ${r.p_D}% · A ${r.p_A}%</div>
        <div class="ctx">Elo ${r.home_elo}/${r.away_elo} · Rest ${r.home_rest}d/${r.away_rest}d · Stab ${r.home_stab}/${r.away_stab} · Euro ${r.home_euro_days}d/${r.away_euro_days}d</div>
      </div>
      <div class="num">
        <div class="big">${r.called_prob}%</div>
        <div class="unit">${esc(r.called_label)}</div>
      </div>
    </div>`).join('');
}

function renderProjections() {
  const box = document.getElementById('projections');
  const rows = (BOARD.projections || []).filter(r => currentLeague === 'All' || r.league === currentLeague);
  if (!rows.length) {
    box.innerHTML = '<div style="border-top: 1px solid var(--line); padding: 20px 0; color: var(--mid)">No table projections available.</div>';
    return;
  }
  const byGroup = {};
  rows.forEach(r => {
    const k = r.league + ' ' + r.season;
    if (!byGroup[k]) byGroup[k] = [];
    byGroup[k].push(r);
  });
  box.innerHTML = Object.keys(byGroup).map(k => `
    <div style="border-top: 1px solid var(--line); padding: 16px 0">
      <div class="mono" style="font-size: 12px; letter-spacing: 1px; color: var(--hot); margin-bottom: 10px">${esc(k)}</div>
      ${byGroup[k].map(r => `
        <div style="display:flex; justify-content:space-between; font-size:14px; padding:6px 0; border-bottom:1px solid #151b23">
          <span><strong>${r.proj_rank}. ${esc(r.team)}</strong></span>
          <span class="mono" style="color:var(--mid)">Proj ${r.proj_pts} pts · Actual #${r.actual_rank} (${r.actual_pts} pts)</span>
        </div>`).join('')}
    </div>`).join('');
}

function renderMetrics() {
  const box = document.getElementById('metricsBox');
  const m = BOARD.metrics || {};
  box.innerHTML = `
    Matches evaluated out-of-sample: <strong>${m.n || 0}</strong> · Accuracy: <strong>${m.accuracy || 0}%</strong><br>
    Brier (Player): <strong>${m.brier_player || 0}</strong> vs Baseline: <strong>${m.brier_base || 0}</strong> · RPS: <strong>${m.rps || 0}</strong> · Log Loss: <strong>${m.log_loss || 0}</strong><br>
    Murphy Decomposition: Reliability <strong>${m.reliability || 0}</strong> · Resolution <strong>${m.resolution || 0}</strong>
  `;
}

function bindFilters() {
  document.querySelectorAll('#leagueTabs .band-btn').forEach(btn => {
    btn.addEventListener('click', () => {
      currentLeague = btn.getAttribute('data-league');
      document.querySelectorAll('#leagueTabs .band-btn').forEach(b => b.classList.remove('active'));
      btn.classList.add('active');
      renderUpcoming();
      renderProjections();
    });
  });
  document.querySelectorAll('#bandTabs .band-btn').forEach(btn => {
    btn.addEventListener('click', () => {
      currentBand = btn.getAttribute('data-band');
      document.querySelectorAll('#bandTabs .band-btn').forEach(b => b.classList.remove('active'));
      btn.classList.add('active');
      renderUpcoming();
    });
  });
  document.getElementById('teamSearch').addEventListener('input', e => {
    const q = e.target.value.trim();
    if (!q) { clearTeamSearch(); return; }
    renderTeamFocus(q);
  });
}

document.getElementById('dateline').textContent = dayText(BOARD.day);
document.getElementById('foot').innerHTML =
  'No line was consulted. These are spots, not bets.<br>Built from Elo, PPG/GD, rolling form, rest days, European fixture load, and player stability · walk-forward evaluated in performance.html.';

populateTeamList();
renderLive();
renderUpcoming();
renderProjections();
renderMetrics();
bindFilters();
</script>
</body>
</html>"""

    html_doc = html_doc.replace("__BOARD_JSON__", board_json)
    with open("index.html", "w", encoding="utf-8") as f:
        f.write(html_doc)
    print("[saved] index.html")
    print("[saved] data/board.json")


def build_index():
    board = build_board_data()
    render_index_html(board)
    return board


if __name__ == "__main__":
    build_index()