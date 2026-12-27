"""从仓库真实导出入口验证碰撞门禁和原始编号。"""

import json

import pytest

from data_pipeline import export_dataset_to_pi05_lerobot
from data_pipeline.table_calibration import calibrate_table
from tests.data_pipeline.test_interactive_pipeline import _write_raw_episode
from tests.data_pipeline.test_table_calibration import LAYOUT, session


@pytest.fixture
def dataset(tmp_path, session, monkeypatch):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    raw = tmp_path / "raw"
    for index, right_y in [(4, -.4), (93, .003)]:
        ep = raw / f"episode{index}"
        _write_raw_episode(ep, n_frames=30)
        for path in ep.glob("localization/pose/pika_[lr]/*.json"):
            pose = json.loads(path.read_text())
            pose.update(x=.4, y=0. if path.parent.name == "pika_l" else right_y)
            path.write_text(json.dumps(pose))
    image = (session.parent / "d405/000.png").read_bytes()
    for path in raw.glob("episode*/camera/color/*/*.png"):
        path.write_bytes(image)
    cal = tmp_path / "cal.json"
    cal.write_text(json.dumps(calibrate_table(session, **LAYOUT)))
    dst = tmp_path / "export"
    export_dataset_to_pi05_lerobot(raw_dir=raw, target_dir=dst, dataset_name="collision",
                                  table_calibration=cal)
    return dst


def test_read_checked_episodes_rejects_mismatched_action_and_missing_table(dataset):
    import pyarrow as pa
    import pyarrow.parquet as pq
    from verification.mesh_audit.dataset import read_dataset

    meta, episodes = read_dataset(dataset)
    assert meta["total_frames"] == 60
    assert [ep["source_episode"] for ep in episodes] == ["episode4", "episode93"]
    path, = (dataset / "data").rglob("*.parquet")
    data = pq.read_table(path)
    actions = data["action"].to_pylist()
    actions[2][0] += .001
    pq.write_table(data.set_column(data.column_names.index("action"), "action",
                                   pa.array(actions, type=data["action"].type)), path)
    with pytest.raises(ValueError, match="action"):
        read_dataset(dataset)
    pq.write_table(data, path)
    (dataset / "meta/table_poses.parquet").unlink()
    with pytest.raises(ValueError, match="table"):
        read_dataset(dataset)


def test_offline_gate_invalidates_only_colliding_source_and_keeps_inputs(dataset, tmp_path):
    import csv
    from hashlib import sha256
    from verification.mesh_audit.__main__ import main

    out = tmp_path / "result"
    files = {p: sha256(p.read_bytes()).digest() for p in dataset.rglob("*") if p.is_file()}
    assert main(["--dataset", str(dataset), "--output", str(out)]) == 1
    summary = json.loads((out / "audit.json").read_text())
    assert summary["status"] == "FAIL"
    assert summary["failed_sources"] == ["episode93"]
    assert summary["passed_sources"] == ["episode4"]
    assert summary["incomplete_sources"] == []
    assert summary["dataset"]["total_frames"] == 60
    with (out / "contacts.csv").open() as fh:
        hits = list(csv.DictReader(fh))
    assert hits and {h["source_episode"] for h in hits} == {"episode93"}
    assert {h["episode_index"] for h in hits} == {"1"}
    assert {h["mode"] for h in hits} == {"recorded"}
    assert {h["step"] for h in hits} == set(map(str, range(30)))
    witness, = json.loads((out / "witnesses.json").read_text())
    assert witness["source_episode"] == "episode93" and witness["step"] == 0
    assert witness["group"] == "cross_arm"
    assert len(witness["T_world_link"]) == 17
    for name in (hits[0]["link_a"], hits[0]["link_b"], "table"):
        assert witness["T_world_link"][name][3] == [0., 0., 0., 1.]
    assert main(["--dataset", str(dataset), "--output", str(dataset / "bad")]) == 2
    assert main(["--dataset", str(dataset), "--output", str(out)]) == 2
    assert {p: sha256(p.read_bytes()).digest() for p in dataset.rglob("*") if p.is_file()} == files


def test_rejects_unusable_opening_and_incompatible_fingertip_reference(dataset):
    from verification.mesh_audit.dataset import read_dataset

    meta = dataset / "meta"
    dp, rp = meta / "autolife_deploy_meta.json", meta / "pi05_export_report.json"
    deploy, report = json.loads(dp.read_text()), json.loads(rp.read_text())
    for limit in (0., -1., .00005):
        bad = dict(deploy, gripper_max_open_m=limit)
        dp.write_text(json.dumps(bad))
        rp.write_text(json.dumps(dict(report, autolife_deploy_meta=bad,
                                      gripper_normalization=dict(report["gripper_normalization"], max_open_m=limit))))
        with pytest.raises(ValueError):
            read_dataset(dataset)
    dp.write_text(json.dumps(deploy))
    for patch in (dict(pika_offset_calibrated=True), dict(pika_pivot_reference="distal_tip")):
        rp.write_text(json.dumps(dict(report, **patch)))
        with pytest.raises(ValueError):
            read_dataset(dataset)
