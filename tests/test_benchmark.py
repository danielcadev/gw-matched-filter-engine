import csv

from benchmark_gpu import record_timing


def test_timings_persist_outside_temporary_results(tmp_path):
    # The detector with the longer total need not have the longer scan.
    detectors = {
        "H1": {"seconds": {"total": 8.0, "scan": 6.0}},
        "L1": {"seconds": {"total": 9.0, "scan": 5.5}},
    }
    path = tmp_path / "bench" / "runs.csv"
    for backend in ("hip", "cuda"):
        record_timing(path, "190412", backend, 10.25, detectors)
    with path.open() as stream:
        rows = list(csv.DictReader(stream))
    assert [r["backend"] for r in rows] == ["hip", "cuda"]
    for r in rows:
        assert r["scan_site"] == "L1"
        assert float(r["wall_s"]) == 10.25
        assert float(r["scan_s"]) == 5.5
        assert float(r["outside_scan_s"]) == 4.75
