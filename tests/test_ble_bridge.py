import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from scentience_olfaction.bridge.ble_schema import ble_frame, _invert_power_law
from scentience_olfaction.sensors.mox import MOX_RED


def test_inversion_roundtrip():
    A, beta = MOX_RED.sensitivity["ethanol"]
    c = 50.0
    ratio = A * c ** (-beta)
    assert abs(_invert_power_law(ratio, A, beta) - c) / c < 1e-9
    assert _invert_power_law(1.2, A, beta) == 0.0   # above baseline -> 0


def test_frame_schema_and_zero_omission():
    reading = {"chem_left_red": 1.0, "chem_left_nh3": 1.0, "chem_left_ox": 1.0,
               "chem_right_red": 1.0, "chem_right_nh3": 1.0, "chem_right_ox": 1.0,
               "co2_ppm": 420.0, "temperature_c": 21.0,
               "relative_humidity": 45.0, "ec1": 0.0, "ec2": 0.0}
    f = ble_frame(reading, timestamp="2026-01-01T00:00:00Z")
    assert "C2H5OH" not in f and "NH3" not in f     # clean air -> omitted
    assert f["ENV_temperatureC"] == 21.0 and f["UID"] == "SIM001"
    reading["chem_left_red"] = 0.2                       # strong ethanol response
    f2 = ble_frame(reading, timestamp="2026-01-01T00:00:00Z")
    assert f2["C2H5OH"] > 0


def test_unit_packet_has_both_packages_and_repeats_each_die():
    from scentience_olfaction.bridge import PACKAGE_DIE_KEYS, unit_packet
    reading = {"chem_left_red": 0.2, "chem_left_nh3": 0.5, "chem_left_ox": 1.0,
               "chem_right_red": 0.3, "chem_right_nh3": 1.0, "chem_right_ox": 1.0,
               "co2_ppm": 420.0, "temperature_c": 21.0,
               "relative_humidity": 45.0, "ec1": 0.0, "ec2": 0.0}
    p = unit_packet(reading, timestamp="2026-01-01T00:00:00Z")
    left = ble_frame(reading, timestamp="2026-01-01T00:00:00Z", side="left")
    right = ble_frame(reading, timestamp="2026-01-01T00:00:00Z", side="right")
    assert {p[f"{k}_A"] for k in PACKAGE_DIE_KEYS["red"]} == {left["C2H5OH"]}
    assert {p[f"{k}_B"] for k in PACKAGE_DIE_KEYS["red"]} == {right["C2H5OH"]}
    assert p["NH3_A"] == left["NH3"] and "NH3_B" not in p       # clean die omitted
    assert not any(k.startswith(("NO2_", "NO_")) for k in p)    # OX at baseline
    assert p["CO2"] == 420.0 and p["UID"] == "SIM001" and "C2H5OH" not in p
    assert not any(k.startswith(("BATT_", "STATUS_", "_sim")) for k in p)
