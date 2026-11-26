from __future__ import annotations

import csv
from pathlib import Path
from tempfile import NamedTemporaryFile

BOROUGHS = ("Bronx", "Brooklyn", "Manhattan", "Queens", "Staten Island")
DIRECTIONS = ("north", "east", "south", "west")
BOROUGH_TO_IDX = {borough: i for i, borough in enumerate(BOROUGHS)}
SUBMISSION_COLUMNS = ("sample_id", "borough", "latitude", "longitude")
GPS_ERROR_CUTOFF_KM = 5.0
METRIC_VERSION = "nycguessr-2026-11-17-5km"


def haversine_km(lat1, lon1, lat2, lon2):
    import numpy as np

    r = 6371.0
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    return 2 * r * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def competition_score(y_true_b, y_pred_b, lat_t, lon_t, lat_p, lon_p):
    import numpy as np

    mean_km = float(np.mean(haversine_km(lat_t, lon_t, lat_p, lon_p)))
    return score_from_mean_km(y_true_b, y_pred_b, mean_km)


def score_from_mean_km(y_true_b, y_pred_b, mean_km: float) -> dict[str, float]:
    from sklearn.metrics import f1_score

    macro_f1 = float(
        f1_score(y_true_b, y_pred_b, average="macro", labels=list(range(len(BOROUGHS))))
    )
    gps_score = max(0.0, 1.0 - mean_km / GPS_ERROR_CUTOFF_KM)
    return {
        "macro_f1": macro_f1,
        "mean_km": mean_km,
        "gps_score": gps_score,
        "final": 0.10 * macro_f1 + 0.90 * gps_score,
    }


def write_submission(path: Path, test_ids, pb, plat, plon):
    temporary_path = None
    try:
        with NamedTemporaryFile(
            mode="w",
            newline="",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as f:
            temporary_path = Path(f.name)
            writer = csv.DictWriter(f, fieldnames=SUBMISSION_COLUMNS)
            writer.writeheader()
            for sid, borough, latitude, longitude in zip(test_ids, pb, plat, plon, strict=True):
                writer.writerow(
                    {
                        "sample_id": int(sid),
                        "borough": BOROUGHS[int(borough)],
                        "latitude": float(latitude),
                        "longitude": float(longitude),
                    }
                )
        temporary_path.replace(path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
