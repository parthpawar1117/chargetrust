import pandas as pd

from src.data_confidence import documentation


def test_pune_schema():
    r = pd.Series({"name": None, "operator": "PowerUP", "capacity_osm": None, "sockets": '{"type2": "1"}', "ports_assumed": True})
    d = documentation(r)
    assert d["known"] == ["operator", "connectors"] and set(d["missing"]) == {"name", "port count"}
    assert d["label"] == "Partly documented" and d["score"] == 0.5


def test_national_schema_and_never_operational():
    r = pd.Series({"name": "Hub", "operator": "Tata", "connectors": "CCS2", "max_power_kw": 60.0, "num_connectors": 4})
    d = documentation(r)
    assert d["label"] == "Well documented" and d["score"] == 1.0
    assert "not whether it works" in d["note"]
    assert documentation(pd.Series({"name": None, "operator": None}))["label"] == "Poorly documented"
