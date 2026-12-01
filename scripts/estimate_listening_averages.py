"""Recompute the averages in src/features/listening.py, and check that the stored ones match.

    python scripts/estimate_listening_averages.py

Uses only train events up to Oct 11, 00:00. Exits with an error if a stored average differs.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data import load_events
from src.features import listening as L

if __name__ == "__main__":
    ev = load_events("train", ["userId", "time", "page", "sessionId", "length"])
    new = L.estimate_averages(ev)
    ratio = L.song_ratios(ev.loc[ev["time"] <= L.AVERAGES_UNTIL])["ratio"]
    songs = ((ev["page"] == "NextSong") & (ev["time"] <= L.AVERAGES_UNTIL)).sum()
    print(f"{len(ratio):,} of {songs:,} songs have a valid ratio; quantiles "
          f"{ratio.quantile([0.05, 0.25, 0.5, 0.75, 0.95]).round(3).tolist()}")
    for name, value in new.items():
        print(f"{name} = {value:.8f}")
    stored = {"SKIP_AVERAGE": L.SKIP_AVERAGE, "FULL_PLAY_AVERAGE": L.FULL_PLAY_AVERAGE}
    if any(stored[k] is None or abs(stored[k] - v) > 1e-7 for k, v in new.items()):
        sys.exit("The stored averages differ from these values")
    print("The stored averages match")
