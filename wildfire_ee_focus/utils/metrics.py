"""AER, latency, VRAM — state kept in plain dicts, no tracker class."""

from __future__ import annotations

import time
from typing import Any

import torch


def new_efficiency_state() -> dict[str, Any]:
    return {"exit_counts": {"Early Exit": 0, "Deep Focus": 0}, "latencies": []}


def log_exit(state: dict[str, Any], mode: str, start_time: float) -> None:
    state["latencies"].append(time.time() - start_time)
    state["exit_counts"][mode] += 1


def print_efficiency_stats(state: dict[str, Any]) -> None:
    exit_counts = state["exit_counts"]
    latencies = state["latencies"]
    total = sum(exit_counts.values())
    print("--- Efficiency Stats ---")
    if total == 0:
        print("No frames processed (check video path / capture).")
        return
    aer = (exit_counts["Early Exit"] / total) * 100
    print(f"Avg Exit Rate (AER): {aer:.2f}%")
    if latencies:
        avg_lat = sum(latencies) / len(latencies)
        print(f"Avg Latency: {avg_lat * 1000:.2f}ms")
    else:
        print("Avg Latency: N/A")
    if torch.cuda.is_available():
        vram = torch.cuda.max_memory_allocated() / 1024**2
        print(f"Peak VRAM: {vram:.2f}MB")


def _main() -> None:
    s = new_efficiency_state()
    t0 = time.time()
    log_exit(s, "Early Exit", t0)
    time.sleep(0.01)
    log_exit(s, "Deep Focus", t0)
    print_efficiency_stats(s)


if __name__ == "__main__":
    _main()
