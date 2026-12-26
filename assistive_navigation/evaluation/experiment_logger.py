"""
Experiment and Benchmark Logger for Project SIGHT.
Records navigation metrics, obstacle avoidance trials, Find-My-Object tests,
and guidance latencies into CSV at `experiments/assistive_navigation_metrics.csv`.
"""

import os
import csv
import time
from typing import Dict, List, Any, Optional


class AssistiveExperimentLogger:
    """Logs evaluation trials for autonomous assistive navigation."""

    DEFAULT_CSV_PATH = os.path.join("experiments", "assistive_navigation_metrics.csv")

    FIELDNAMES = [
        "timestamp",
        "trial_id",
        "task_name",
        "start_room",
        "target_room_or_object",
        "navigation_mode",        # "VLM_GUIDED", "PURE_SPATIAL", "PRIORITY_AUDIO"
        "success",
        "time_taken_s",
        "distance_walked_m",
        "collisions_count",
        "critical_hazards_avoided",
        "ocr_accuracy",
        "latency_ms",
        "notes"
    ]

    def __init__(self, csv_path: str = DEFAULT_CSV_PATH):
        self.csv_path = csv_path
        os.makedirs(os.path.dirname(self.csv_path), exist_ok=True)
        self._ensure_header()

    def _ensure_header(self) -> None:
        if not os.path.exists(self.csv_path) or os.path.getsize(self.csv_path) == 0:
            with open(self.csv_path, mode="w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=self.FIELDNAMES)
                writer.writeheader()

    def log_trial(
        self,
        trial_id: str,
        task_name: str,
        start_room: str,
        target_room_or_object: str,
        navigation_mode: str,
        success: bool,
        time_taken_s: float,
        distance_walked_m: float,
        collisions_count: int,
        critical_hazards_avoided: int,
        ocr_accuracy: float = 1.0,
        latency_ms: float = 120.0,
        notes: str = ""
    ) -> None:
        row = {
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "trial_id": trial_id,
            "task_name": task_name,
            "start_room": start_room,
            "target_room_or_object": target_room_or_object,
            "navigation_mode": navigation_mode,
            "success": success,
            "time_taken_s": round(time_taken_s, 2),
            "distance_walked_m": round(distance_walked_m, 2),
            "collisions_count": collisions_count,
            "critical_hazards_avoided": critical_hazards_avoided,
            "ocr_accuracy": round(ocr_accuracy, 2),
            "latency_ms": round(latency_ms, 1),
            "notes": notes
        }
        with open(self.csv_path, mode="a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=self.FIELDNAMES)
            writer.writerow(row)
        print(f"[METRIC LOGGED] Trial {trial_id}: {task_name} | Success={success} | Collisions={collisions_count} -> {self.csv_path}")

