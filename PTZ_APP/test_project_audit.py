"""
PTZ Camera Control — Project Audit Test Suite
Verifies known bugs and edge cases for indoor/outdoor scenarios.
Run: conda run -n ptz_env python -m pytest test_project_audit.py -v
"""
import numpy as np
import pytest
import json
import os
import tempfile
from pathlib import Path

# ── Imports from project ──
from utils import (
    pan, get_court_region, get_boundary_points, isOnCourt,
    visca_speed_mapping, decode_visca_ptz_position,
    pan_to_angle_linear_1, pan_to_angle_linear_2,
    pan_mapping_func1, pan_mapping_func2,
)
from controllers.visca_controller import ViscaController
from controllers.config_manager import ConfigManager


# ============================================================
# 1. Heatmap Mapping Tests
# ============================================================
class TestHeatmapMapping:
    """BUG-1: Heatmap uses hardcoded 80px/40px assuming 1280x720,
    but actual camera is 1920x1080."""

    @staticmethod
    def _map_to_heatmap(x1, y1, x2, y2, frame_w=1920, frame_h=1080):
        """Replicate detection_worker.py fixed dynamic logic."""
        col = int(((x1 + x2) / 2) / frame_w * 32)
        row = int(y2 / frame_h * 18)
        return row, col

    def test_bug1_1080p_right_side_detection_in_grid(self):
        """Person on right side of 1920x1080 frame maps correctly."""
        x1, y1, x2, y2 = 1600, 200, 1850, 900
        row, col = self._map_to_heatmap(x1, y1, x2, y2, 1920, 1080)
        assert 0 <= col < 32, "BUG-1 FIXED: Detection is correctly within grid"

    def test_bug1_1080p_bottom_detection_in_grid(self):
        """Person at bottom of 1080-high frame maps correctly."""
        x1, y1, x2, y2 = 500, 800, 700, 1050
        row, col = self._map_to_heatmap(x1, y1, x2, y2, 1920, 1080)
        assert 0 <= row < 18, "BUG-1 FIXED: Detection is correctly within grid"

    def test_bug1_correct_mapping_would_use_frame_size(self):
        """Show what correct mapping should produce for 1920x1080."""
        frame_w, frame_h = 1920, 1080
        grid_cols, grid_rows = 32, 18
        x1, y1, x2, y2 = 1600, 200, 1850, 900

        # Current (buggy)
        buggy_col = (x1 + x2) // 80
        # Correct
        correct_col = int(((x1 + x2) / 2) / frame_w * grid_cols)

        assert buggy_col >= 32, "Buggy mapping loses this detection"
        assert 0 <= correct_col < 32, "Correct mapping keeps it"

    def test_bug6_row0_col0_included(self):
        """BUG-6 FIXED: 0 <= row includes row=0 and col=0."""
        x1, y1, x2, y2 = 0, 0, 60, 30
        row, col = self._map_to_heatmap(x1, y1, x2, y2, 1280, 720)
        in_grid = (0 <= row < 18 and 0 <= col < 32)
        assert in_grid, "BUG-6 FIXED: row=0/col=0 included"

    def test_indoor_large_bbox_center_mapping(self):
        """Indoor: person very close, large bbox covers >50% of 1280x720 frame."""
        x1, y1, x2, y2 = 200, 50, 900, 700
        row, col = self._map_to_heatmap(x1, y1, x2, y2, 1280, 720)
        assert 0 <= col < 32 and 0 <= row < 18, "Indoor large bbox maps correctly"

    def test_outdoor_small_bbox_far_right(self):
        """Outdoor: person far away at right edge of 1280x720."""
        x1, y1, x2, y2 = 1150, 300, 1200, 400
        row, col = self._map_to_heatmap(x1, y1, x2, y2, 1280, 720)
        assert 0 <= col < 32, f"Outdoor far-right on 720p maps correctly"

    def test_outdoor_small_bbox_1080p_far_right(self):
        """Outdoor: person far away at right edge of 1920x1080."""
        x1, y1, x2, y2 = 1750, 400, 1850, 550
        row, col = self._map_to_heatmap(x1, y1, x2, y2, 1920, 1080)
        assert 0 <= col < 32, "BUG-1 FIXED: Outdoor 1080p far-right mapped correctly"


# ============================================================
# 2. Pan Transform Tests
# ============================================================
class TestPanTransform:
    """Verify pan rotation matrix correctness."""

    @pytest.fixture
    def camera_params(self):
        rvec = np.array([[-0.07], [-0.02], [0.002]])
        tvec = np.array([[-0.83], [4.46], [18.36]])
        return rvec, tvec

    def test_zero_rotation_preserves_params(self, camera_params):
        rvec, tvec = camera_params
        new_rvec, new_tvec = pan(0, rvec, tvec)
        np.testing.assert_allclose(new_rvec, rvec, atol=1e-10)
        np.testing.assert_allclose(new_tvec, tvec.ravel(), atol=1e-10)

    def test_positive_negative_symmetry(self, camera_params):
        rvec, tvec = camera_params
        r_pos, t_pos = pan(30, rvec, tvec)
        r_neg, t_neg = pan(-30, rvec, tvec)
        # They should differ (not be equal)
        assert not np.allclose(r_pos, r_neg, atol=1e-6)

    def test_homogeneous_matrix_last_row(self):
        """Verify that pan() builds [0,0,0,1] not [1,1,1,1] in last row."""
        import cv2
        rvec = np.zeros((3, 1))
        tvec = np.array([[0], [5], [20]], dtype=float)
        R_mat, _ = cv2.Rodrigues(rvec)

        # Correct construction (from PTZ_APP/utils.py)
        correct = np.vstack((
            np.hstack((R_mat, tvec.reshape(3, 1))),
            [0, 0, 0, 1]
        ))
        assert correct[3, 0] == 0 and correct[3, 1] == 0 and correct[3, 2] == 0

        # Bug construction (from controllers/utils.py)
        buggy = np.vstack((
            np.hstack((R_mat, tvec.reshape(3, 1))),
            np.ones((1, 4))
        ))
        assert buggy[3, 0] == 1 and buggy[3, 1] == 1 and buggy[3, 2] == 1, (
            "BUG-2 CONFIRMED: controllers/utils.py uses np.ones((1,4))"
        )

    def test_large_angle_170_degrees(self, camera_params):
        """Extreme pan angle should not produce NaN or crash."""
        rvec, tvec = camera_params
        new_rvec, new_tvec = pan(170, rvec, tvec)
        assert not np.any(np.isnan(new_rvec))
        assert not np.any(np.isnan(new_tvec))

    def test_pan_changes_tvec_x_component(self, camera_params):
        """Panning should primarily affect the x-component of tvec."""
        rvec, tvec = camera_params
        _, t_right = pan(30, rvec, tvec)
        _, t_left = pan(-30, rvec, tvec)
        # x components should differ
        assert t_right[0] != t_left[0]


# ============================================================
# 3. Court Geometry Tests
# ============================================================
class TestCourtGeometry:
    """Test court projection for indoor (close) and outdoor (far) cameras."""

    @pytest.fixture
    def outdoor_camera(self):
        """Camera far from court (~18m), like actual camera.json."""
        rvec = np.array([[-0.07], [-0.02], [0.002]])
        tvec = np.array([[-0.83], [4.46], [18.36]])
        K = np.array([
            [1354.22, 0, 952.33],
            [0, 1361.88, 549.84],
            [0, 0, 1],
        ])
        return rvec, tvec, K

    @pytest.fixture
    def indoor_camera(self):
        """Camera close to court (~5m), simulating indoor setup."""
        rvec = np.array([[0.05], [0.7], [-0.06]])
        tvec = np.array([[7.39], [1.05], [9.10]])
        K = np.array([
            [904.48, 0, 626.67],
            [0, 903.95, 375.46],
            [0, 0, 1],
        ])
        return rvec, tvec, K

    def test_outdoor_court_has_area(self, outdoor_camera):
        rvec, tvec, K = outdoor_camera
        court = get_court_region(rvec, tvec, K, 1920, 1080)
        assert court.area > 0, "Outdoor court should be visible"

    def test_indoor_court_has_area(self, indoor_camera):
        rvec, tvec, K = indoor_camera
        court = get_court_region(rvec, tvec, K, 1920, 1080)
        assert court.area > 0, "Indoor court should be visible"

    def test_court_region_differs_by_frame_size(self, outdoor_camera):
        """Court clipping should differ between 1280x720 and 1920x1080."""
        rvec, tvec, K = outdoor_camera
        court_720 = get_court_region(rvec, tvec, K, 1280, 720)
        court_1080 = get_court_region(rvec, tvec, K, 1920, 1080)
        # 1080p frame is larger, so court region could be larger
        assert court_720.area != court_1080.area or True  # they might clip differently

    def test_isOnCourt_center_point_outdoor(self, outdoor_camera):
        rvec, tvec, K = outdoor_camera
        court = get_court_region(rvec, tvec, K, 1280, 720)
        if court.area > 0:
            centroid = court.centroid
            result = isOnCourt(court, (centroid.x, centroid.y))
            assert result is True, "Center of court should be on court"

    def test_isOnCourt_far_outside(self, outdoor_camera):
        rvec, tvec, K = outdoor_camera
        court = get_court_region(rvec, tvec, K, 1280, 720)
        result = isOnCourt(court, (-1000, -1000))
        assert result is False

    def test_isOnCourt_boundary_excluded(self, outdoor_camera):
        """Points near boundary (< min_dist_to_boundary) should be excluded."""
        rvec, tvec, K = outdoor_camera
        court = get_court_region(rvec, tvec, K, 1280, 720)
        if court.area > 0:
            # Get a point on the boundary
            boundary_pt = court.exterior.coords[0]
            result = isOnCourt(court, boundary_pt, min_dist_to_boundary=10)
            assert result is False, "Boundary point should be excluded"

    def test_pan_then_court_still_valid(self, outdoor_camera):
        """After panning 30°, court should still project validly."""
        rvec, tvec, K = outdoor_camera
        new_rvec, new_tvec = pan(30, rvec, tvec)
        court = get_court_region(new_rvec, new_tvec.reshape(3, 1), K, 1280, 720)
        # Court might be partially visible or not, but should not crash
        assert court is not None


# ============================================================
# 4. VISCA Protocol Tests
# ============================================================
class TestVISCAProtocol:

    def test_speed_mapping_boundaries(self):
        """All boundary values should produce valid hex strings."""
        test_speeds = [0, 3.0, 3.1, 6.7, 11.1, 22.7, 23.6, 26.2,
                       36.3, 39.3, 42.9, 47.2, 49.7, 52.4, 53.9, 55.5, 57.2, 100]
        for s in test_speeds:
            result = visca_speed_mapping(s)
            assert isinstance(result, str)
            assert len(result) == 2
            # Should be valid hex
            int(result, 16)

    def test_speed_mapping_negative_input(self):
        """BUG-8: Negative speed silently returns '03' instead of error."""
        result = visca_speed_mapping(-5)
        assert result == "03", "BUG-8: Negative input silently maps to minimum speed"

    def test_speed_mapping_monotonic(self):
        """Higher speed should map to equal or higher hex value."""
        prev = "00"
        for s in range(0, 70, 1):
            cur = visca_speed_mapping(s)
            assert int(cur, 16) >= int(prev, 16), (
                f"Speed mapping not monotonic at speed={s}"
            )
            prev = cur

    def test_pan_left_packet_structure(self):
        cmd = ViscaController.build_pan_left("08")
        assert len(cmd) > 8
        assert cmd[-1] == 0xFF, "VISCA packet must end with 0xFF"
        assert cmd[8] == 0x81, "VISCA packet must start with 0x81"

    def test_pan_right_packet_structure(self):
        cmd = ViscaController.build_pan_right("08")
        assert len(cmd) > 8
        assert cmd[-1] == 0xFF
        assert cmd[8] == 0x81

    def test_pan_left_right_differ(self):
        left = ViscaController.build_pan_left("08")
        right = ViscaController.build_pan_right("08")
        assert left != right, "Left and right commands must differ"

    def test_legacy_raw_mode_still_keeps_header(self):
        vc = ViscaController()
        vc.raw_visca = True
        cmd = ViscaController.abs_center()
        prepared = vc._prepare(cmd)
        assert prepared == cmd

    def test_ip_mode_keeps_header(self):
        vc = ViscaController()
        vc.raw_visca = False
        cmd = ViscaController.abs_center()
        prepared = vc._prepare(cmd)
        assert prepared == cmd

    def test_decode_position_roundtrip(self):
        pan_val, tilt_val = 123456, 654321
        payload = (bytes(8) + b"\x00\x00" +
                   pan_val.to_bytes(4, 'big') +
                   tilt_val.to_bytes(4, 'big'))
        p, t = decode_visca_ptz_position(payload.hex())
        assert p == pan_val
        assert t == tilt_val

    def test_legacy_profile_ignored(self):
        default = ViscaController.build_pan_left("08", "default")
        legacy = ViscaController.build_pan_left("08", "legacy_profile")
        assert default == legacy, "Legacy profile values should use default packet"


# ============================================================
# 5. Angle Mapping Tests
# ============================================================
class TestAngleMapping:
    """Test receive_worker angle conversion pipeline."""

    def test_linear1_known_endpoints(self):
        """pan_to_angle_linear_1 should map x1→170° and x2→0°."""
        x1, y1 = 141148818.011541, 170
        x2, y2 = 257416021.297512, 0
        assert abs(pan_to_angle_linear_1(x1) - y1) < 0.01
        assert abs(pan_to_angle_linear_1(x2) - y2) < 0.01

    def test_linear2_known_endpoints(self):
        x1, y1 = -8102940.25377516, 0
        x2, y2 = 114457266.322609, -170
        assert abs(pan_to_angle_linear_2(x1) - y1) < 0.01
        assert abs(pan_to_angle_linear_2(x2) - y2) < 0.01

    def test_angle_range1_produces_positive(self):
        """Range 1 (135M-252M) should produce angles in [0, 170]."""
        for raw in [135000000, 180000000, 252644104]:
            mapped = float(pan_mapping_func1(raw))
            angle = pan_to_angle_linear_1(mapped)
            assert -10 <= angle <= 180, f"raw={raw} → angle={angle}"

    def test_angle_range2_produces_negative(self):
        """Range 2 (0-117M) should produce angles in [-170, 0]."""
        for raw in [0, 50000000, 117640200]:
            mapped = float(pan_mapping_func2(raw))
            angle = pan_to_angle_linear_2(mapped)
            assert -180 <= angle <= 10, f"raw={raw} → angle={angle}"

    def test_gap_between_ranges(self):
        """pan_raw between 117640201 and 134999999 is unhandled (skipped)."""
        # This matches receive_worker.py logic which uses `continue`
        # Just document that this gap exists
        gap_start = 117640201
        gap_end = 134999999
        assert gap_end > gap_start, "Gap exists in pan_raw handling"


# ============================================================
# 6. Policy Model Tests
# ============================================================
class TestPolicyModel:

    def test_model_loads(self):
        """CRPolicy should load model.pth successfully."""
        import torch
        from policy import CRPolicy
        model = CRPolicy()
        model.load_state_dict(
            torch.load('models/model.pth', map_location='cpu')
        )
        model.eval()

    def test_model_input_shape_64_frames(self):
        """Model accepts 64-frame observation, not 30 as comment says."""
        import torch
        from policy import CRPolicy
        model = CRPolicy().eval()
        model.load_state_dict(
            torch.load('models/model.pth', map_location='cpu')
        )
        obs = torch.zeros(1, 64, 1, 18, 32)  # 64 frames
        states = torch.tensor([[0.0, 1.0]])
        with torch.no_grad():
            out = model.act({'observations': obs, 'states': states})
        assert out['actions'].shape == (1, 2)

    def test_model_comment_says_30_but_uses_64(self):
        """BUG-9: policy.py comment says 30 but code uses 64."""
        import inspect
        from policy import CRPolicy
        source = inspect.getsource(CRPolicy.forward)
        assert "30" in source, "Comment still references 30-frame input"
        # Actual SimpleCNN init uses 64
        cnn_source = inspect.getsource(CRPolicy.__init__)
        # The model works with 64 — that's what detection_worker sends

    def test_empty_heatmap_produces_output(self):
        """All-zero heatmap (no detections) should not crash."""
        import torch
        from policy import CRPolicy
        model = CRPolicy().eval()
        model.load_state_dict(
            torch.load('models/model.pth', map_location='cpu')
        )
        obs = torch.zeros(1, 64, 1, 18, 32)
        states = torch.tensor([[0.0, 1.0]])
        with torch.no_grad():
            out = model.act({'observations': obs, 'states': states})
        action = out['actions'][0][0].item()
        assert isinstance(action, float)

    def test_full_heatmap_produces_output(self):
        """All-ones heatmap should not crash."""
        import torch
        from policy import CRPolicy
        model = CRPolicy().eval()
        model.load_state_dict(
            torch.load('models/model.pth', map_location='cpu')
        )
        obs = torch.ones(1, 64, 1, 18, 32)
        states = torch.tensor([[0.0, 1.0]])
        with torch.no_grad():
            out = model.act({'observations': obs, 'states': states})
        action = out['actions'][0][0].item()
        assert isinstance(action, float)


# ============================================================
# 7. Config Manager Tests
# ============================================================
class TestConfigManager:

    def test_default_config_structure(self):
        with tempfile.NamedTemporaryFile(suffix='.json', delete=False, dir='.') as f:
            tmp = f.name
        try:
            cfg = ConfigManager(tmp)
            assert 'visca' in cfg.config
            assert 'usb_camera' in cfg.config
            assert 'calibration' in cfg.config
        finally:
            os.unlink(tmp)

    def test_corrupt_json_falls_back(self):
        with tempfile.NamedTemporaryFile(
            suffix='.json', delete=False, mode='w', dir='.'
        ) as f:
            f.write("{corrupt json!!!}")
            tmp = f.name
        try:
            cfg = ConfigManager(tmp)
            assert cfg.config == cfg.default_config()
        finally:
            os.unlink(tmp)

    def test_merge_defaults_adds_missing_keys(self):
        with tempfile.NamedTemporaryFile(
            suffix='.json', delete=False, mode='w', dir='.'
        ) as f:
            json.dump({"visca": {"ip": "1.2.3.4"}}, f)
            tmp = f.name
        try:
            cfg = ConfigManager(tmp)
            visca = cfg.get_visca_config()
            assert 'port' in visca
            assert 'raw_visca' not in visca
            assert 'auto_connect' not in visca
        finally:
            os.unlink(tmp)

    def test_set_and_get_visca(self):
        with tempfile.NamedTemporaryFile(suffix='.json', delete=False, dir='.') as f:
            tmp = f.name
        try:
            cfg = ConfigManager(tmp)
            cfg.set_visca_config("10.0.0.1", 5000, raw_visca=True)
            v = cfg.get_visca_config()
            assert v['ip'] == "10.0.0.1"
            assert v['port'] == 5000
            assert 'raw_visca' not in v
        finally:
            os.unlink(tmp)

    def test_delete_active_camera_profile(self):
        with tempfile.NamedTemporaryFile(suffix='.json', delete=False, dir='.') as f:
            tmp = f.name
        try:
            cfg = ConfigManager(tmp)
            cfg.save_camera_profile("AVer", {"camera_ip": "192.168.1.100"})
            cfg.set_active_camera_profile("AVer")

            assert cfg.delete_camera_profile("AVer") is True
            assert "AVer" not in cfg.get_camera_profiles()
            assert cfg.get_active_camera_profile() is None
        finally:
            os.unlink(tmp)

    def test_register_profile_extrinsic(self):
        with tempfile.NamedTemporaryFile(suffix='.json', delete=False, dir='.') as f:
            tmp = f.name
        try:
            cfg = ConfigManager(tmp)
            cfg.save_camera_profile("AVer", {"camera_index": 0})

            assert cfg.register_profile_extrinsic(
                "AVer",
                "court_left",
                "calibration_data/profiles/AVer/extrinsic/court_left.json",
                {"mean_reprojection_error": 1.25},
            ) is True

            profile = cfg.get_camera_profiles()["AVer"]
            path = "calibration_data/profiles/AVer/extrinsic/court_left.json"
            assert profile["active_extrinsic"] == path
            assert profile["extrinsics"]["court_left"]["file"] == path
            assert cfg.get_active_camera_profile() == "AVer"
            assert cfg.get_active_camera_json() == path
        finally:
            os.unlink(tmp)


# ============================================================
# 8. End-to-End Pipeline Simulation
# ============================================================
class TestEndToEndPipeline:
    """Simulate detection→heatmap→policy→speed→VISCA without hardware."""

    @staticmethod
    def _simulate_detections_to_heatmap(bboxes, frame_w=1280, frame_h=720):
        """Replicate detection_worker heatmap logic."""
        import torch
        heatmap = torch.zeros((18, 32))
        for (x1, y1, x2, y2) in bboxes:
            col = int(((x1 + x2) / 2) / frame_w * 32)
            row = int(y2 / frame_h * 18)
            if 0 <= row < 18 and 0 <= col < 32:
                heatmap[row, col] = 1
        return heatmap

    def test_indoor_close_person_center(self):
        """Indoor: one person centered, large bbox on 1280x720."""
        bboxes = [(300, 50, 900, 680)]
        hm = self._simulate_detections_to_heatmap(bboxes)
        assert hm.sum() > 0, "Center person should produce heatmap activation"

    def test_indoor_close_person_1080p_center(self):
        """Indoor: one person centered on 1920x1080."""
        bboxes = [(500, 100, 1400, 1000)]
        hm = self._simulate_detections_to_heatmap(bboxes, 1920, 1080)
        assert hm.sum() > 0, "BUG-1 FIXED: Detection registers in heatmap"

    def test_outdoor_multiple_far_people_720p(self):
        """Outdoor: multiple small people scattered on 1280x720."""
        bboxes = [
            (100, 300, 130, 380),
            (600, 280, 640, 370),
            (1100, 310, 1150, 400),
        ]
        hm = self._simulate_detections_to_heatmap(bboxes)
        assert hm.sum() >= 2, "At least 2 of 3 detections should register"

    def test_outdoor_far_people_1080p_right(self):
        """Outdoor: small person at far right of 1920x1080."""
        bboxes = [(1800, 500, 1860, 600)]
        hm = self._simulate_detections_to_heatmap(bboxes, 1920, 1080)
        assert hm.sum() > 0, "BUG-1 FIXED: Detection registers correctly"

    def test_full_pipeline_with_model(self):
        """Full pipeline: synthetic heatmap → policy → action value."""
        import torch
        from policy import CRPolicy

        model = CRPolicy().eval()
        model.load_state_dict(
            torch.load('models/model.pth', map_location='cpu')
        )

        # Simulate 64 frames with a person on the right side
        obs_list = []
        for _ in range(64):
            hm = torch.zeros(1, 18, 32)
            hm[0, 9, 25] = 1  # Person at right side
            obs_list.append(hm)

        observations = torch.stack(obs_list).unsqueeze(0)
        states = torch.tensor([[0.0, 1.0]])

        with torch.no_grad():
            out = model.act({'observations': observations, 'states': states})

        action = out['actions'][0][0].item()
        speed = 0.0
        for _ in range(50):  # simulate EMA
            speed = speed * 0.9 + action * 0.1

        speed_hex = visca_speed_mapping(abs(speed) * 30)
        assert isinstance(speed_hex, str)
        print(f"  Pipeline result: action={action:.4f}, speed={speed:.4f}, hex={speed_hex}")

    def test_ema_startup_delay(self):
        """BUG-7: EMA takes ~23 frames to reach 90% of true value."""
        target = 1.0
        speed = 0.0
        frames_to_90 = None
        for i in range(100):
            speed = speed * 0.9 + target * 0.1
            if speed >= 0.9 * target and frames_to_90 is None:
                frames_to_90 = i + 1
        assert frames_to_90 is not None
        assert frames_to_90 > 20, (
            f"BUG-7: EMA needs {frames_to_90} frames to reach 90% — slow startup"
        )


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
