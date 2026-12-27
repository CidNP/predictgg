import pandas as pd
from fetch_data import download_match_data
from fetch_european import fetch_european_matches
from fetch_players import build_player_features
from features import build_features
from model import run_walk_forward, subgroup_analysis
from preseason import run_preseason
from fetch_fixtures import predict_upcoming
from fetch_live import predict_live
from make_dashboard import build_dashboard
from make_index import build_index


def main():
    print("1/9 Downloading EPL & La Liga match data...")
    download_match_data()

    print("2/9 Fetching UEFA Champions/Europa/Conference fixtures...")
    fetch_european_matches()

    print("3/9 Fetching season-specific player/team stability features...")
    build_player_features()

    print("4/9 Building pre-match features (Elo, rest, form, player stability, European fatigue)...")
    build_features()

    print("5/9 Running strict walk-forward backtests...")
    df = pd.read_csv("data/features.csv")
    pred_df, summary, murphy = run_walk_forward(df, min_train=120)
    subgroup_analysis(pred_df)

    print("6/9 Running historical table projections...")
    run_preseason()

    print("7/9 Predicting upcoming fixtures...")
    predict_upcoming()

    print("8/9 Checking live matches + lineups...")
    predict_live()

    

    print("9/9 Generating performance.html...")
    build_dashboard()
    print("\nDONE. Open performance.html")

    print("10/10 Generating index.html landing page...")
    build_index()
    print("\nDONE. Open index.html or performance.html")


if __name__ == "__main__":
    main()