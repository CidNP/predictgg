import json
import os
import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import log_loss
from sklearn.pipeline import make_pipeline

BASE_FEATURES = [
    "elo_diff", "home_rest", "away_rest",
    "home_form5", "away_form5", "ppg_diff", "gd_diff",
    "home_euro_days", "away_euro_days",
    "home_euro_last7", "away_euro_last7",
    "home_euro_last14", "away_euro_last14",
    "home_euro_midweek", "away_euro_midweek",
    "euro_fatigue_diff",
]

PLAYER_FEATURES = BASE_FEATURES + [
    "stability_diff", "availability_diff",
    "home_top_scorer_share", "away_top_scorer_share",
    "home_top_assist_share", "away_top_assist_share",
]

EURO_DEFAULTS = {
    "home_euro_days": 30, "away_euro_days": 30,
    "home_euro_last7": 0, "away_euro_last7": 0,
    "home_euro_last14": 0, "away_euro_last14": 0,
    "home_euro_midweek": 0, "away_euro_midweek": 0,
    "euro_fatigue_diff": 0,
}


def ensure_feature_columns(df):
    df = df.copy()
    for c, v in EURO_DEFAULTS.items():
        if c not in df.columns:
            df[c] = v
        else:
            df[c] = df[c].fillna(v)
    return df


def make_model():
    return make_pipeline(
        HistGradientBoostingClassifier(
            max_iter=100,
            max_depth=4,
            learning_rate=0.05,
            min_samples_leaf=15,
            random_state=42,
        )
    )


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


def run_walk_forward(df, min_train=120):
    df = df.copy()
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df = df.dropna(subset=["Date"])
    df = ensure_feature_columns(df)
    df = df.sort_values(["Date", "league", "HomeTeam"]).reset_index(drop=True)

    min_date = df["Date"].min()
    df["block"] = ((df["Date"] - min_date).dt.days // 7).astype(int)

    preds = []
    blocks = sorted(df["block"].unique())
    total_blocks = len(blocks)

    for idx_block, blk in enumerate(blocks):
        test = df[df["block"] == blk]
        if test.empty:
            continue
        block_start = test["Date"].min()
        train = df[df["Date"] < block_start]
        if len(train) < min_train:
            continue
        y_tr = train["outcome_idx"].values
        if len(np.unique(y_tr)) < 3:
            continue

        counts = np.bincount(y_tr, minlength=3) + 1.0
        p_rate = counts / counts.sum()

        m_base = make_model()
        m_base.fit(train[BASE_FEATURES].values, y_tr)
        p_base_all = m_base.predict_proba(test[BASE_FEATURES].values)

        m_player = make_model()
        m_player.fit(train[PLAYER_FEATURES].values, y_tr)
        p_player_all = m_player.predict_proba(test[PLAYER_FEATURES].values)

        for row_idx, (_, test_row) in enumerate(test.iterrows()):
            preds.append({
                "Date": test_row["Date"],
                "league": test_row["league"],
                "season": test_row["season"],
                "HomeTeam": test_row["HomeTeam"],
                "AwayTeam": test_row["AwayTeam"],
                "FTR": test_row["FTR"],
                "outcome_idx": int(test_row["outcome_idx"]),
                "p_H_rate": float(p_rate[0]),
                "p_D_rate": float(p_rate[1]),
                "p_A_rate": float(p_rate[2]),
                "p_H_base": float(p_base_all[row_idx, 0]),
                "p_D_base": float(p_base_all[row_idx, 1]),
                "p_A_base": float(p_base_all[row_idx, 2]),
                "p_H_player": float(p_player_all[row_idx, 0]),
                "p_D_player": float(p_player_all[row_idx, 1]),
                "p_A_player": float(p_player_all[row_idx, 2]),
                "stable_lineup_game": bool(test_row["stable_lineup_game"]),
                "short_rest_game": bool(test_row["short_rest_game"]),
                "top_attack_both_available": bool(test_row["top_attack_both_available"]),
                "quiet_game": bool(test_row["quiet_game"]),
            })

        if (idx_block + 1) % 20 == 0 or (idx_block + 1) == total_blocks:
            print(f"  [walk-forward] block {idx_block+1}/{total_blocks} ({block_start.date()}) — {len(preds)} preds")

    pred_df = pd.DataFrame(preds)
    if pred_df.empty:
        raise RuntimeError("No predictions produced — check min_train or date parsing.")

    y_all = pred_df["outcome_idx"].values
    p_rate_all = pred_df[["p_H_rate", "p_D_rate", "p_A_rate"]].values
    p_base_all = pred_df[["p_H_base", "p_D_base", "p_A_base"]].values
    p_player_all = pred_df[["p_H_player", "p_D_player", "p_A_player"]].values

    def summarize(name, probs):
        chosen = probs.argmax(axis=1)
        acc = float(np.mean(chosen == y_all))
        return {
            "model": name,
            "n": int(len(y_all)),
            "accuracy": acc,
            "brier": brier_multiclass(y_all, probs),
            "rps": rps_multiclass(y_all, probs),
            "log_loss": float(log_loss(y_all, np.clip(probs, 1e-6, 1 - 1e-6), labels=[0, 1, 2])),
        }

    summary = [
        summarize("base_rate", p_rate_all),
        summarize("ranking_elo", p_base_all),
        summarize("ranking_plus_player", p_player_all),
    ]
    murphy = murphy_binary_decomp((y_all == 0).astype(int), p_player_all[:, 0])

    onehot = np.eye(3)[y_all]
    pred_df["brier_player"] = np.sum((p_player_all - onehot) ** 2, axis=1)
    pred_df["brier_base"] = np.sum((p_base_all - onehot) ** 2, axis=1)
    pred_df["called_side"] = np.array(["H", "D", "A"])[p_player_all.argmax(axis=1)]

    os.makedirs("outputs", exist_ok=True)
    pred_df.to_csv("outputs/backtest_predictions.csv", index=False)

    with open("outputs/metrics_summary.json", "w") as f:
        json.dump({"summary": summary, "murphy_home_win": murphy}, f, indent=2)

    return pred_df, summary, murphy


def subgroup_analysis(pred_df):
    groups = {
        "all_matches": pd.Series(True, index=pred_df.index),
        "quiet_game": pred_df["quiet_game"],
        "stable_lineup_game": pred_df["stable_lineup_game"],
        "short_rest_game": pred_df["short_rest_game"],
        "top_attack_both_available": pred_df["top_attack_both_available"],
        "EPL": pred_df["league"] == "EPL",
        "LaLiga": pred_df["league"] == "LaLiga",
    }
    rows = []
    for name, mask in groups.items():
        sub = pred_df[mask]
        n = len(sub)
        if n == 0:
            continue
        won = (sub["called_side"] == sub["FTR"]).mean()
        claimed = sub[["p_H_player", "p_D_player", "p_A_player"]].max(axis=1).mean()
        gap = won - claimed
        p = max(min(claimed, 0.99), 0.01)
        needed = 2.80 * np.sqrt(p * (1 - p) / n)
        callable_flag = (abs(gap) >= needed) and (n >= 30)
        rows.append({
            "group": name,
            "n": int(n),
            "won_rate": float(won),
            "claimed_rate": float(claimed),
            "gap": float(gap),
            "needed_floor": float(needed),
            "status": "CALLABLE" if callable_flag else "TOO SMALL TO CALL",
            "brier": float(sub["brier_player"].mean()),
        })

    out = pd.DataFrame(rows)
    if out.empty:
        return out
    z = out["gap"] / (out["needed_floor"] / 2.80 + 1e-9)
    pvals = 2 * (1 - norm.cdf(np.abs(z)))
    out["p_value_raw"] = pvals

    m = len(pvals)
    sorted_idx = np.argsort(pvals)
    sorted_p = pvals[sorted_idx]
    adj = sorted_p * m / np.arange(1, m + 1)
    adj = np.minimum.accumulate(adj[::-1])[::-1]
    adj = np.clip(adj, 0, 1)
    bh = np.empty_like(pvals)
    bh[sorted_idx] = adj
    out["p_value_bh"] = bh
    out["significant_bh_0_05"] = out["p_value_bh"] < 0.05
    out["confidence_x_gap"] = np.abs(out["gap"]) / (out["needed_floor"] + 1e-9)
    out = out.sort_values("confidence_x_gap", ascending=False)
    out.to_csv("outputs/subgroups.csv", index=False)
    return out


if __name__ == "__main__":
    df = pd.read_csv("data/features.csv")
    pred_df, summary, murphy = run_walk_forward(df)
    sub = subgroup_analysis(pred_df)
    print(json.dumps(summary, indent=2))
    print(sub[["group", "n", "gap", "needed_floor", "status"]])