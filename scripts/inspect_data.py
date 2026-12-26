import pandas as pd
files = [
    "data/cookie_model_data.csv",
    "data/parsed_transcripts.csv",
    "data/dataset_index.csv",
]

for file in files:
    try:
        df = pd.read_csv(file, nrows=15)

        print(f"\n{'=' * 60}")
        print(f"FILE: {file}")
        print("COLUMNS:", df.columns.tolist())
        print(df.head(5).to_string(index=False))
    except FileNotFoundError:
        print(f"\nNot found: {file}")