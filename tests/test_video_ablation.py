import importlib.util
import json
from pathlib import Path
from unittest.mock import Mock

import cv2
import matplotlib
import numpy as np
import pandas as pd
import pytest

from src.processing import video_ablation
from src.utils.visualization import (
    load_video_ablation_reports,
    plot_val_tracker_calibration,
    plot_video_ablation_dashboard,
)

matplotlib.use("Agg")


def _load_cli_module():
    script_path = Path(__file__).resolve().parent.parent / "scripts" / "07_video_ablation.py"
    spec = importlib.util.spec_from_file_location("video_ablation_cli_test", script_path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _write_summary(run_dir: Path, *, hota: float, idf1: float, mota: float, idsw: int = 0) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    headers = "HOTA DetA AssA LocA MOTA MOTP CLR_Re CLR_Pr CLR_TP CLR_FN CLR_FP IDSW Frag MT PT ML IDF1"
    values = f"{hota:.3f} 60.000 62.000 85.000 {mota:.3f} 84.000 78.000 90.000 10 2 1 {idf1:.3f} 1 1 0 0 {idf1:.3f}"
    (run_dir / "pedestrian_summary.txt").write_text(f"{headers}\n{values}\n", encoding="utf-8")


def _write_fake_sequence_bundle(tmp_path: Path, split: str, seq_name: str, n_frames: int = 4) -> dict[str, list[dict[str, object]]]:
    mot_dir = tmp_path / "mot_dataset"
    gt_dir = mot_dir / f"drone-{split}" / seq_name / "gt"
    gt_dir.mkdir(parents=True, exist_ok=True)
    seqinfo_dir = mot_dir / f"drone-{split}" / seq_name
    (seqinfo_dir / "seqinfo.ini").write_text(
        f"[Sequence]\nname={seq_name}\nimDir=img1\nframeRate=30\nseqLength={n_frames}\nimWidth=1280\nimHeight=720\nimExt=.jpg\n",
        encoding="utf-8",
    )
    gt_lines = [f"{i},1,400.00,300.00,20.00,20.00,1,1,1.00" for i in range(1, n_frames + 1)]
    (gt_dir / "gt.txt").write_text("\n".join(gt_lines) + "\n", encoding="utf-8")

    img_dir = tmp_path / "frames" / split
    img_dir.mkdir(parents=True, exist_ok=True)
    frames = []
    for i in range(1, n_frames + 1):
        img_path = img_dir / f"{seq_name}_f{i:04d}.jpg"
        assert cv2.imwrite(str(img_path), np.full((720, 1280, 3), 20 * i, dtype=np.uint8))
        frames.append({"video_id": seq_name, "image_path": img_path, "mot_frame": i, "dt_frames": 1})
    return {seq_name: frames}


class _FixedBoxDetector:
    def __init__(self) -> None:
        self.calls = 0

    def predict(self, bgr_image: np.ndarray, *, conf_thres: float | None = None) -> np.ndarray:
        self.calls += 1
        h, w = bgr_image.shape[:2]
        if (w, h) == (640, 640):
            return np.array([[290.0, 290.0, 310.0, 310.0, 0.9, 0.0]], dtype=np.float32)
        return np.array([[400.0, 300.0, 420.0, 320.0, 0.9, 0.0]], dtype=np.float32)


def test_compute_track_small_recall_splits_coco_small_and_overall(tmp_path):
    gt_split_dir = tmp_path / "drone-test"
    tracker_data_dir = tmp_path / "tracker_data"
    (gt_split_dir / "seq1" / "gt").mkdir(parents=True)
    tracker_data_dir.mkdir(parents=True)

    (gt_split_dir / "seq1" / "gt" / "gt.txt").write_text(
        "\n".join([
            "1,1,10.00,10.00,10.00,10.00,1,1,1.00",
            "1,2,100.00,100.00,20.00,20.00,1,1,1.00",
            "2,1,200.00,200.00,50.00,50.00,1,1,1.00",
        ]),
        encoding="utf-8",
    )
    (tracker_data_dir / "seq1.txt").write_text(
        "\n".join([
            "1,1,10.00,10.00,10.00,10.00,0.95,-1,-1,-1",
            "1,2,500.00,500.00,15.00,15.00,0.60,-1,-1,-1",
            "2,1,200.00,200.00,50.00,50.00,0.92,-1,-1,-1",
        ]),
        encoding="utf-8",
    )

    metrics = video_ablation.compute_track_small_recall(gt_split_dir, tracker_data_dir, ["seq1"])
    assert metrics["gt_small_count"] == 2
    assert metrics["tp_small_count"] == 1
    assert metrics["track_recall_small"] == pytest.approx(0.5)
    assert metrics["gt_total_count"] == 3
    assert metrics["tp_total_count"] == 2
    assert metrics["track_recall_all"] == pytest.approx(2.0 / 3.0)
    assert metrics["track_precision_all"] == pytest.approx(2.0 / 3.0)


def test_calibrate_trackers_and_roi_on_val_selects_best_configs(tmp_path, monkeypatch):
    sequences = _write_fake_sequence_bundle(tmp_path, "val", "quad_001", n_frames=3)
    mot_dir = tmp_path / "mot_dataset"
    ablation_dir = tmp_path / "video_ablation"

    def fake_run_trackeval(split_name, trackers_to_eval, dataset_base_dir, trackers_out_dir):
        for name in trackers_to_eval:
            hota = 72.0 if ("run_1" in name or "lost4" in name) else 61.0
            _write_summary(
                Path(trackers_out_dir) / f"drone-{split_name}" / name,
                hota=hota,
                idf1=hota + 2.0,
                mota=hota - 1.0,
            )

    monkeypatch.setattr(video_ablation, "run_trackeval", fake_run_trackeval)
    det_1280 = _FixedBoxDetector()
    det_640 = _FixedBoxDetector()

    res = video_ablation.calibrate_trackers_and_roi_on_val(
        sequences,
        det_1280,
        det_640,
        mot_dir,
        ablation_dir,
        bytetrack_grid={"track_thresh": [0.4, 0.5], "track_buffer": [30], "match_thresh": [0.8]},
        ocsort_grid={"det_thresh": [0.4, 0.5], "max_age": [30], "iou_threshold": [0.3]},
        lost_frames_candidates=(3, 4),
    )

    assert (ablation_dir / "detections_cache" / "val" / "quad_001.txt").is_file()
    assert res["best_tracker_configs"]["bytetrack"]["track_thresh"] == 0.5
    assert res["best_tracker_configs"]["ocsort"]["det_thresh"] == 0.5
    assert res["best_max_lost_frames"] == 4
    assert res["val_grid_csv"].is_file()
    assert res["val_roi_csv"].is_file()


def test_run_video_ablation_on_test_supports_resume_and_visualizes(tmp_path, monkeypatch):
    sequences = _write_fake_sequence_bundle(tmp_path, "test", "quad_002", n_frames=3)
    mot_dir = tmp_path / "mot_dataset"
    ablation_dir = tmp_path / "video_ablation"

    def fake_run_trackeval(split_name, trackers_to_eval, dataset_base_dir, trackers_out_dir):
        for name in trackers_to_eval:
            hota = 68.0 if "roi_kalman" in name else 64.0
            _write_summary(
                Path(trackers_out_dir) / f"drone-{split_name}" / name,
                hota=hota,
                idf1=hota + 1.5,
                mota=hota - 2.0,
            )

    monkeypatch.setattr(video_ablation, "run_trackeval", fake_run_trackeval)
    det_1280 = _FixedBoxDetector()
    det_640 = _FixedBoxDetector()
    best_cfgs = {
        "bytetrack": {"track_thresh": 0.5, "track_buffer": 30, "match_thresh": 0.8},
        "ocsort": {"det_thresh": 0.5, "max_age": 30, "iou_threshold": 0.3},
    }

    res1 = video_ablation.run_video_ablation_on_test(
        sequences,
        det_1280,
        det_640,
        mot_dir,
        ablation_dir,
        tracker_configs=best_cfgs,
        max_lost_frames=4,
        modes=("full_1280", "roi_kalman"),
        trackers=("bytetrack", "ocsort"),
        eval_split="test",
    )
    assert len(res1["results_df"]) == 4
    assert res1["csv_path"].is_file()
    assert res1["metadata_path"].is_file()
    calls_after_first = (det_1280.calls, det_640.calls)

    res2 = video_ablation.run_video_ablation_on_test(
        sequences,
        det_1280,
        det_640,
        mot_dir,
        ablation_dir,
        tracker_configs=best_cfgs,
        max_lost_frames=4,
        modes=("full_1280", "roi_kalman"),
        trackers=("bytetrack", "ocsort"),
        eval_split="test",
        resume=True,
    )
    assert (det_1280.calls, det_640.calls) == calls_after_first
    assert len(res2["results_df"]) == 4

    loaded = load_video_ablation_reports(ablation_dir, eval_split="test")
    dash_path = tmp_path / "dash.png"
    plot_video_ablation_dashboard(loaded["results_df"], save_path=dash_path, show=False)
    assert dash_path.is_file()

    val_grid_df = pd.DataFrame([
        {"tracker": "bytetrack", "param_track_thresh": 0.4, "param_track_buffer": 30, "HOTA": 65.0},
        {"tracker": "bytetrack", "param_track_thresh": 0.5, "param_track_buffer": 30, "HOTA": 70.0},
        {"tracker": "ocsort", "param_det_thresh": 0.4, "param_max_age": 30, "HOTA": 62.0},
        {"tracker": "ocsort", "param_det_thresh": 0.5, "param_max_age": 30, "HOTA": 67.0},
    ])
    val_roi_df = pd.DataFrame([
        {"tracker": "bytetrack", "max_lost_frames": 3, "HOTA": 68.0},
        {"tracker": "bytetrack", "max_lost_frames": 4, "HOTA": 70.0},
        {"tracker": "ocsort", "max_lost_frames": 3, "HOTA": 65.0},
        {"tracker": "ocsort", "max_lost_frames": 4, "HOTA": 66.0},
    ])
    cal_path = tmp_path / "val_cal.png"
    plot_val_tracker_calibration(val_grid_df, val_roi_df=val_roi_df, save_path=cal_path, show=False)
    assert cal_path.is_file()


def test_video_ablation_cli_requires_val_metadata_before_test(tmp_path, monkeypatch):
    cli = _load_cli_module()
    monkeypatch.setenv("LOCAL_BASE_DIR", str(tmp_path))
    monkeypatch.setattr(cli, "build_openvino_detector_pair", lambda *a, **k: (Mock(), Mock()))

    with pytest.raises(FileNotFoundError):
        cli.main(["--stage", "test", "--skip-prepare-gt", "--no-source-check"])


def test_prepare_curated_mot_ground_truth_downloads_missing_annotations(tmp_path, monkeypatch):
    hf_dir = tmp_path / "hf_data"
    source_path = tmp_path / "hf.json"
    source_path.write_text(
        json.dumps({
            "repo_id": "owner/ds",
            "repo_type": "dataset",
            "revision": "rev123",
            "annotation_version": "v1",
        }),
        encoding="utf-8",
    )
    dl_calls = []

    def fake_snapshot_download(**kwargs):
        dl_calls.append(kwargs)
        val_dir = Path(kwargs["local_dir"]) / "labels_curated" / "v1" / "val"
        val_dir.mkdir(parents=True, exist_ok=True)
        (val_dir / "seq_1.zip").write_bytes(b"zip")
        return str(hf_dir)

    compile_mock = Mock(return_value={"val": ["seq_1"]})
    monkeypatch.setattr(video_ablation, "snapshot_download", fake_snapshot_download)
    monkeypatch.setattr(video_ablation, "compile_kaggle_mot_dataset", compile_mock)
    monkeypatch.setattr(video_ablation.config, "HF_TOKEN", "tok-1", raising=False)

    out = video_ablation.prepare_curated_mot_ground_truth(
        hf_dir,
        tmp_path / "baseline",
        tmp_path / "mot",
        tmp_path / "seqmaps",
        splits=("val", "test"),
        source_path=source_path,
    )

    assert out == {"val": ["seq_1"]}
    assert len(dl_calls) == 1
    assert dl_calls[0]["repo_id"] == "owner/ds"
    assert dl_calls[0]["repo_type"] == "dataset"
    assert dl_calls[0]["revision"] == "rev123"
    assert dl_calls[0]["token"] == "tok-1"
    assert dl_calls[0]["allow_patterns"] == [
        "labels_curated/v1/val/**",
        "labels_curated/v1/test/**",
    ]
    assert compile_mock.call_args.kwargs["annotation_version"] == "v1"


def test_prepare_curated_mot_ground_truth_skips_download_when_present(tmp_path, monkeypatch):
    hf_dir = tmp_path / "hf_data"
    for split in ("val", "test"):
        split_dir = hf_dir / "labels_curated" / "v1" / split
        split_dir.mkdir(parents=True, exist_ok=True)
        (split_dir / "seq.zip").write_bytes(b"zip")

    dl_mock = Mock()
    compile_mock = Mock(return_value={"val": [], "test": []})
    monkeypatch.setattr(video_ablation, "snapshot_download", dl_mock)
    monkeypatch.setattr(video_ablation, "compile_kaggle_mot_dataset", compile_mock)

    video_ablation.prepare_curated_mot_ground_truth(
        hf_dir,
        tmp_path / "baseline",
        tmp_path / "mot",
        tmp_path / "seqmaps",
        splits=("val", "test"),
        repo_id="owner/ds",
    )

    dl_mock.assert_not_called()
    compile_mock.assert_called_once()


def test_calibrate_roi640_tracks_separate_configs_and_picks_bytetrack_hysteresis(tmp_path, monkeypatch):
    sequences = _write_fake_sequence_bundle(tmp_path, "val", "quad_001", n_frames=3)
    mot_dir = tmp_path / "mot_dataset"
    ablation_dir = tmp_path / "video_ablation"

    def fake_run_trackeval(split_name, trackers_to_eval, dataset_base_dir, trackers_out_dir):
        for name in trackers_to_eval:
            if name == "va_val_bytetrack_run_0":
                hota = 78.0
            elif name == "va_val_roi640_bytetrack_run_1":
                hota = 80.0
            elif "_bytetrack_" in name and name.endswith("_lost7"):
                hota = 82.0
            elif "_ocsort_" in name and name.endswith("_lost3"):
                hota = 65.0
            elif "_bytetrack_" in name and "_lost" in name:
                hota = 70.0
            else:
                hota = 55.0
            _write_summary(
                Path(trackers_out_dir) / f"drone-{split_name}" / name,
                hota=hota,
                idf1=hota + 1.0,
                mota=hota - 1.0,
            )

    monkeypatch.setattr(video_ablation, "run_trackeval", fake_run_trackeval)
    det_1280 = _FixedBoxDetector()
    det_640 = _FixedBoxDetector()

    res = video_ablation.calibrate_trackers_and_roi_on_val(
        sequences,
        det_1280,
        det_640,
        mot_dir,
        ablation_dir,
        bytetrack_grid={"track_thresh": [0.7, 0.5], "track_buffer": [15], "match_thresh": [0.9]},
        ocsort_grid={"det_thresh": [0.6], "max_age": [15], "iou_threshold": [0.2]},
        roi_bytetrack_grid={"track_thresh": [0.25, 0.35], "track_buffer": [15], "match_thresh": [0.8]},
        roi_ocsort_grid={"det_thresh": [0.35], "max_age": [15], "iou_threshold": [0.3]},
        lost_frames_candidates=(3, 7),
        roi_calibration_modes=("roi_static", "roi_kalman"),
    )

    assert (ablation_dir / "detections_cache" / "val_roi640" / "quad_001.txt").is_file()
    assert res["best_tracker_configs"]["bytetrack"]["track_thresh"] == 0.7
    assert res["best_tracker_configs_640"]["bytetrack"]["track_thresh"] == 0.35
    assert res["best_max_lost_frames"] == 7
    assert res["val_roi_grid_csv"].is_file()
    assert set(res["val_roi_df"]["mode"]) == {"roi_static", "roi_kalman"}
    assert res["val_roi_df"]["config_json"].str.contains("0.35").any()


def test_run_video_ablation_on_test_routes_1280_and_640_tracker_configs(tmp_path, monkeypatch):
    sequences = _write_fake_sequence_bundle(tmp_path, "test", "quad_002", n_frames=3)
    mot_dir = tmp_path / "mot_dataset"
    ablation_dir = tmp_path / "video_ablation"
    captured = {}

    def fake_run_roi(seqs, *, search_detector, track_detector, config, output_dir, frame_loader):
        captured[config.mode] = dict(config.tracker_config)
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "quad_002.txt").write_text("1,1,400.00,300.00,20.00,20.00,0.90,-1,-1,-1\n", encoding="utf-8")
        return {
            "e2e_fps": 20.0,
            "e2e_mean_ms": 50.0,
            "e2e_p50_ms": 48.0,
            "e2e_p95_ms": 60.0,
            "total_frames": 3,
            "search_frames": 3 if config.mode == "full_1280" else 1,
            "track_frames": 0 if config.mode == "full_1280" else 2,
            "pct_track_frames": 0.0 if config.mode == "full_1280" else 66.7,
            "search_to_track_transitions": 0,
            "track_to_search_transitions": 0,
            "search_transitions": 0,
        }

    def fake_run_trackeval(split_name, trackers_to_eval, dataset_base_dir, trackers_out_dir):
        for name in trackers_to_eval:
            _write_summary(Path(trackers_out_dir) / f"drone-{split_name}" / name, hota=68.0, idf1=70.0, mota=66.0)

    monkeypatch.setattr(video_ablation, "run_adaptive_roi_on_sequences", fake_run_roi)
    monkeypatch.setattr(video_ablation, "run_trackeval", fake_run_trackeval)

    cfgs_1280 = {"bytetrack": {"track_thresh": 0.7, "track_buffer": 15, "match_thresh": 0.9}}
    cfgs_640 = {"bytetrack": {"track_thresh": 0.35, "track_buffer": 30, "match_thresh": 0.8}}
    res = video_ablation.run_video_ablation_on_test(
        sequences,
        _FixedBoxDetector(),
        _FixedBoxDetector(),
        mot_dir,
        ablation_dir,
        tracker_configs=cfgs_1280,
        tracker_configs_640=cfgs_640,
        max_lost_frames=7,
        modes=("full_1280", "roi_static"),
        trackers=("bytetrack",),
    )

    assert captured["full_1280"]["track_thresh"] == 0.7
    assert captured["roi_static"]["track_thresh"] == 0.35
    assert res["metadata"]["tracker_configs_640"]["bytetrack"]["track_thresh"] == 0.35


def test_video_ablation_cli_forwards_tracker_configs_640_on_test(tmp_path, monkeypatch):
    cli = _load_cli_module()
    monkeypatch.setenv("LOCAL_BASE_DIR", str(tmp_path))
    monkeypatch.setattr(cli, "build_openvino_detector_pair", lambda *a, **k: (Mock(), Mock()))
    monkeypatch.setattr(cli, "load_curated_ablation_sequences", lambda *a, **k: {"seq": []})

    ablation_dir = tmp_path / "working" / "video_ablation"
    reports_dir = ablation_dir / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / "video_ablation_metadata.json").write_text(
        json.dumps({
            "tracker_configs": {"bytetrack": {"track_thresh": 0.7}},
            "tracker_configs_640": {"bytetrack": {"track_thresh": 0.35}},
            "max_lost_frames": 7,
        }),
        encoding="utf-8",
    )

    captured = {}

    def fake_test_ablation(*args, **kwargs):
        captured.update(kwargs)
        return {"results_df": pd.DataFrame(), "csv_path": reports_dir / "test.csv"}

    monkeypatch.setattr(cli, "run_video_ablation_on_test", fake_test_ablation)
    exit_code = cli.main(["--stage", "test", "--skip-prepare-gt", "--no-source-check"])

    assert exit_code == 0
    assert captured["tracker_configs"]["bytetrack"]["track_thresh"] == 0.7
    assert captured["tracker_configs_640"]["bytetrack"]["track_thresh"] == 0.35
    assert captured["max_lost_frames"] == 7




def test_run_video_ablation_on_test_sleeps_cooldown_only_between_executed_runs(tmp_path, monkeypatch):
    sequences = _write_fake_sequence_bundle(tmp_path, "test", "quad_002", n_frames=2)
    mot_dir = tmp_path / "mot_dataset"
    ablation_dir = tmp_path / "video_ablation"
    sleep_calls = []

    monkeypatch.setattr(video_ablation.time, "sleep", sleep_calls.append)
    monkeypatch.setattr(
        video_ablation,
        "run_trackeval",
        lambda split_name, names, base, out: [
            _write_summary(Path(out) / f"drone-{split_name}" / n, hota=65.0, idf1=68.0, mota=64.0)
            for n in names
        ],
    )

    cfgs = {"bytetrack": {"track_thresh": 0.5, "track_buffer": 15, "match_thresh": 0.9}}
    with pytest.raises(ValueError, match="cooldown_seconds"):
        video_ablation.run_video_ablation_on_test(
            sequences,
            _FixedBoxDetector(),
            _FixedBoxDetector(),
            mot_dir,
            ablation_dir,
            tracker_configs=cfgs,
            modes=("full_1280",),
            trackers=("bytetrack",),
            cooldown_seconds=-1.0,
        )

    res = video_ablation.run_video_ablation_on_test(
        sequences,
        _FixedBoxDetector(),
        _FixedBoxDetector(),
        mot_dir,
        ablation_dir,
        tracker_configs=cfgs,
        modes=("full_1280", "roi_static"),
        trackers=("bytetrack",),
        cooldown_seconds=12.0,
    )
    assert sleep_calls == [12.0]
    assert res["metadata"]["cooldown_seconds"] == 12.0

    sleep_calls.clear()
    video_ablation.run_video_ablation_on_test(
        sequences,
        _FixedBoxDetector(),
        _FixedBoxDetector(),
        mot_dir,
        ablation_dir,
        tracker_configs=cfgs,
        modes=("full_1280", "roi_static"),
        trackers=("bytetrack",),
        resume=True,
        cooldown_seconds=12.0,
    )
    assert sleep_calls == []


def test_video_ablation_cli_validates_and_forwards_cooldown_seconds(tmp_path, monkeypatch):
    cli = _load_cli_module()
    with pytest.raises(SystemExit):
        cli.main(["--cooldown-seconds", "-5"])

    monkeypatch.setenv("LOCAL_BASE_DIR", str(tmp_path))
    monkeypatch.setattr(cli, "build_openvino_detector_pair", lambda *a, **k: (Mock(), Mock()))
    monkeypatch.setattr(cli, "load_curated_ablation_sequences", lambda *a, **k: {"seq": []})

    ablation_dir = tmp_path / "working" / "video_ablation"
    reports_dir = ablation_dir / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / "video_ablation_metadata.json").write_text(
        json.dumps({"tracker_configs": {"bytetrack": {"track_thresh": 0.7}}, "max_lost_frames": 3}),
        encoding="utf-8",
    )

    captured = {}

    def fake_test_ablation(*args, **kwargs):
        captured.update(kwargs)
        return {"results_df": pd.DataFrame(), "csv_path": reports_dir / "test.csv"}

    monkeypatch.setattr(cli, "run_video_ablation_on_test", fake_test_ablation)
    exit_code = cli.main(["--stage", "test", "--skip-prepare-gt", "--no-source-check", "--cooldown-seconds", "90"])

    assert exit_code == 0
    assert captured["cooldown_seconds"] == 90.0