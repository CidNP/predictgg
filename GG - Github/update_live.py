from fetch_live import predict_live
from make_dashboard import build_dashboard
from make_index import build_index

def main():
    print("1/3 Updating live predictions...")
    predict_live()
    print("2/3 Rebuilding performance.html...")
    build_dashboard()
    print("3/3 Rebuilding index.html...")
    build_index()
    print("Done live refresh.")

if __name__ == "__main__":
    main()