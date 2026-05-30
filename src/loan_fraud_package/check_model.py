import pickle
from pathlib import Path


def main() -> None:
    file_path = Path("artifacts") / "model_columns.pkl"
    with file_path.open("rb") as f:
        cols = pickle.load(f)

    print("Total Columns:", len(cols))
    for i in range(min(100, len(cols))):
        print(cols[i])


if __name__ == "__main__":
    main()