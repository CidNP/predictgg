import os
import numpy as np
import pandas as pd


def simulate_table(pred_df, league, season, n_sims=2000, seed=42):
    rng = np.random.default_rng(seed)

    sub = pred_df[
        (pred_df["league"] == league) & (pred_df["season"] == season)
    ].copy()

    if sub.empty:
        return pd.DataFrame()

    teams = sorted(set(sub["HomeTeam"]).union(set(sub["AwayTeam"])))
    team_to_idx = {t: i for i, t in enumerate(teams)}
    n_teams = len(teams)

    home_idx = sub["HomeTeam"].map(team_to_idx).to_numpy()
    away_idx = sub["AwayTeam"].map(team_to_idx).to_numpy()

    # Probabilities for H, D, A
    probs = sub[["p_H_player", "p_D_player", "p_A_player"]].to_numpy(dtype=float)
    probs = np.clip(probs, 0, 1)
    probs = probs / probs.sum(axis=1, keepdims=True)

    # Actual final points
    actual_pts = np.zeros(n_teams, dtype=int)
    for h, a, ftr in zip(home_idx, away_idx, sub["FTR"].to_numpy()):
        if ftr == "H":
            actual_pts[h] += 3
        elif ftr == "A":
            actual_pts[a] += 3
        else:
            actual_pts[h] += 1
            actual_pts[a] += 1

    # Simulation: loop over matches, vectorize across sims
    sim_pts = np.zeros((n_sims, n_teams), dtype=int)

    for i in range(len(sub)):
        p = probs[i]
        # Sample outcome for all sims at once
        r = rng.random(n_sims)
        outcome = np.where(r < p[0], 0, np.where(r < p[0] + p[1], 1, 2))

        h = home_idx[i]
        a = away_idx[i]

        # Home win
        mask_h = outcome == 0
        sim_pts[mask_h, h] += 3
        # Draw
        mask_d = outcome == 1
        sim_pts[mask_d, h] += 1
        sim_pts[mask_d, a] += 1
        # Away win
        mask_a = outcome == 2
        sim_pts[mask_a, a] += 3

    rows = []
    for i, t in enumerate(teams):
        arr = sim_pts[:, i]
        rows.append({
            "league": league,
            "season": season,
            "team": t,
            "projected_pts_mean": float(arr.mean()),
            "projected_pts_p10": float(np.percentile(arr, 10)),
            "projected_pts_p90": float(np.percentile(arr, 90)),
            "actual_pts": int(actual_pts[i]),
        })

    table = pd.DataFrame(rows).sort_values(
        "projected_pts_mean", ascending=False
    ).reset_index(drop=True)

    table["projected_rank"] = table.index + 1
    table["actual_rank"] = table["actual_pts"].rank(
        ascending=False, method="min"
    ).astype(int)

    return table


def run_preseason():
    pred_df = pd.read_csv("outputs/backtest_predictions.csv")

    all_tables = []
    for (league, season), g in pred_df.groupby(["league", "season"]):
        if len(g) >= 30:
            print(f"[sim] {league} {season} ({len(g)} matches)...")
            t = simulate_table(pred_df, league, season, n_sims=2000)
            if not t.empty:
                all_tables.append(t)

    if all_tables:
        out = pd.concat(all_tables, ignore_index=True)
        out.to_csv("outputs/table_projections.csv", index=False)
        print(f"[saved] outputs/table_projections.csv ({len(out)} rows)")
        return out
    else:
        print("[warn] No league-season groups with >=30 matches.")
        return pd.DataFrame()


if __name__ == "__main__":
    run_preseason()