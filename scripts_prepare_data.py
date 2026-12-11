"""Rebuild data/ samples from the Urban Mobility raw files (or any Citi Bike
monthly CSVs placed at the paths below). Real data only; prints SHA-256."""
import hashlib, os
import pandas as pd

RAW = os.environ.get("CITIBIKE_RAW_DIR", os.path.expanduser(
    "~/workspace/goals/secure-a-tech-industry-role/files/projects/"
    "urban-mobility-analytics-platform/data/raw"))
COLS = ["ride_id", "rideable_type", "started_at", "ended_at",
        "start_station_id", "end_station_id", "start_lat", "start_lng",
        "member_casual"]

def build(src, n, seed, out):
    df = pd.read_csv(src, usecols=COLS, low_memory=False).sample(n=n, random_state=seed)
    df["started_at"] = pd.to_datetime(df["started_at"])
    df["ended_at"] = pd.to_datetime(df["ended_at"])
    df["duration_sec"] = (df["ended_at"] - df["started_at"]).dt.total_seconds()
    df["start_hour"] = df["started_at"].dt.hour
    df = df.drop(columns=["started_at", "ended_at"])
    os.makedirs("data", exist_ok=True)
    df.to_csv(out, index=False, compression="gzip")
    print(out, len(df), hashlib.sha256(open(out, "rb").read()).hexdigest())

if __name__ == "__main__":
    build(f"{RAW}/202501-citibike-tripdata_1.csv", 300_000, 42, "data/jan2025_sample.csv.gz")
    build(f"{RAW}/202412-citibike-tripdata_1.csv", 100_000, 7, "data/dec2024_sample.csv.gz")
