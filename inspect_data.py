
from pathlib import Path
import pandas as pd

folders = [
    Path("data/raw/iowa/soil_moisture"),
    Path("data/raw/manitoba/soil_moisture")
]

for folder in folders:
    print("\n" + "=" * 70)
    print("REGION:", folder)
    print("=" * 70)

    for file in folder.glob("*.csv"):
        print(f"\nFILE: {file.name}")

        try:
            df = pd.read_csv(file, nrows=5)

            print("Columns:")
            print(df.columns.tolist())

            print("Sample:")
            print(df.head(3).to_string(index=False))

            print("Shape (first 5 rows loaded):", df.shape)

        except Exception as e:
            print("ERROR:", e)
