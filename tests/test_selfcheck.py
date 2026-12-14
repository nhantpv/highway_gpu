"""The Kaggle self-check passes on the reference recorded from highway-v0, and catches a single changed value."""
import numpy as np

from hgpu.selfcheck import REFERENCE, check


def test_the_batched_env_replays_the_recorded_highway_v0():
    report = check("cpu", exact=True)
    assert all(r["values_differing"] == 0 for r in report.values()), report


def test_one_changed_value_is_caught(tmp_path):
    ref = dict(np.load(REFERENCE))
    ref["kin_vehicles"][90, 2, 0, 5] = np.nextafter(ref["kin_vehicles"][90, 2, 0, 5], np.inf)
    ref["occ_reward"][30, 1] = np.nextafter(ref["occ_reward"][30, 1], -np.inf)
    np.savez_compressed(tmp_path / "ref.npz", **ref)
    report = check("cpu", exact=True, path=tmp_path / "ref.npz")
    assert report["kin"]["values_differing"] == 1 and report["kin"]["first"] == "step 90: vehicles 2"
    assert report["occ"]["values_differing"] == 1 and report["occ"]["first"] == "step 30: reward"


def test_the_live_check_records_this_machines_highway_v0_first(tmp_path, monkeypatch):
    import hgpu.selfcheck as sc
    monkeypatch.setattr(sc, "STEPS", 6)
    before = REFERENCE.stat().st_mtime_ns
    assert sc.main(["--live", "--device", "cpu", "--scratch", str(tmp_path)]) == 0
    assert (tmp_path / "live_reference.npz").exists() and REFERENCE.stat().st_mtime_ns == before


def test_reset_observations_and_step_counts_are_compared(tmp_path):
    from hgpu.selfcheck import RECORD_FIELDS
    ref = dict(np.load(REFERENCE))
    t, b = np.argwhere(ref["kin_ends"].any(-1))[0]
    ref["kin_resets"][t, b, 0] = np.nextafter(ref["kin_resets"][t, b, 0], np.inf)
    ref["occ_records"][50, 0, RECORD_FIELDS.index("t")] += 1
    np.savez_compressed(tmp_path / "ref.npz", **ref)
    report = check("cpu", exact=True, path=tmp_path / "ref.npz")
    assert report["kin"]["values_differing"] == 1 and report["kin"]["first"] == f"step {t}: reset observation"
    assert report["occ"]["values_differing"] == 1 and report["occ"]["first"] == "step 50: step record"
