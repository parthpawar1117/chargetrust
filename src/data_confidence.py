"""Data confidence: how well a station is documented in OpenStreetMap (Category A, real).

Deliberately separate from P(working), which is simulated (Category C). The two are never
combined into one score: a well-documented station can still be broken.
"""
from __future__ import annotations

import pandas as pd

NOTE = "Measures how completely the station is mapped, not whether it works."


def _has(v) -> bool:
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return False
    return str(v).strip() not in ("", "{}", "nan", "None")


def documentation(row: pd.Series) -> dict:
    fields = {"name": row.get("name"), "operator": row.get("operator"),
              "connectors": row.get("connectors", row.get("sockets"))}
    if "max_power_kw" in row.index:
        fields["power"] = row.get("max_power_kw")
    fields["port count"] = row.get("num_connectors", row.get("capacity_osm"))
    known = [k for k, v in fields.items() if _has(v)]
    missing = [k for k in fields if k not in known]
    score = round(len(known) / len(fields), 2)
    label = "Well documented" if score >= 0.75 else "Partly documented" if score >= 0.4 else "Poorly documented"
    return {"score": score, "label": label, "known": known, "missing": missing, "note": NOTE}
