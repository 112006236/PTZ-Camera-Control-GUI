import json
import socket
from copy import deepcopy
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from PyQt6.QtCore import QEvent, QSize, Qt, QTimer
from PyQt6.QtGui import QColor, QIcon, QImage, QPen, QPixmap
from PyQt6.QtWidgets import (
    QComboBox, QDialog, QGroupBox, QHeaderView, QHBoxLayout, QLabel,
    QListWidget, QListWidgetItem, QMessageBox, QPushButton,
    QStyledItemDelegate, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget,
)

from dinocalib_overlay import draw_extrinsic_court
from utils import pan as calculate_panned_extrinsics
from workers.receive_worker import ReceiveWorker


class CalibrationItemDelegate(QStyledItemDelegate):
    """Draw persistent active/reference borders around gallery items."""

    ACTIVE_ROLE = int(Qt.ItemDataRole.UserRole) + 10
    REFERENCE_ROLE = int(Qt.ItemDataRole.UserRole) + 11

    def paint(self, painter, option, index):
        super().paint(painter, option, index)
        is_active = bool(index.data(self.ACTIVE_ROLE))
        is_reference = bool(index.data(self.REFERENCE_ROLE))
        if not is_active and not is_reference:
            return
        painter.save()
        if is_reference:
            painter.setPen(QPen(QColor("#d252d2"), 4))
            painter.drawRect(option.rect.adjusted(3, 3, -4, -4))
        if is_active:
            inset = 8 if is_reference else 3
            painter.setPen(QPen(QColor("#27ae60"), 4))
            painter.drawRect(option.rect.adjusted(inset, inset, -inset - 1, -inset - 1))
        painter.restore()


class ExtrinsicCalibrationTestPage(QWidget):
    """Profile-scoped browser and live test for saved calibrations."""

    POINT_NAMES = (
        "Right baseline - top corner",
        "Right lane - top edge at baseline",
        "Right lane - bottom edge at baseline",
        "Right baseline - bottom corner",
        "Right free-throw line - top corner",
        "Right free-throw line - bottom corner",
        "Half-line - top end",
        "Half-line - bottom end",
        "Left free-throw line - top corner",
        "Left free-throw line - bottom corner",
        "Left baseline - top corner",
        "Left lane - top edge at baseline",
        "Left lane - bottom edge at baseline",
        "Left baseline - bottom corner",
    )

    def __init__(self, usb, visca, config, go_back_callback, go_control_callback):
        super().__init__()
        self.usb = usb
        self.visca = visca
        self.config = config
        self.go_back_callback = go_back_callback
        self.go_control_callback = go_control_callback
        self.selected_path = None
        self.calibration = None
        self.camera_angle = 0.0
        self.live = False
        self.keyboard_pan_active = False
        self.editing = False
        self.edit_frame = None
        self.edit_points = None
        self.edit_world_points = None
        self.edit_point_indices = None
        self.edit_selected = None
        self.edit_dragging = False
        self.edit_drag_start = None
        self.edit_undo_stack = []
        self.edit_original_calibration = None
        self.reference_path = None
        self.reference_calibration = None
        self.reference_projected_points = None
        self.reference_drifts = None
        self.comparison_selecting = False
        self.edit_mode = "readjust"
        self.last_display_frame = None
        self.comparison_reference_frame = None
        self.comparison_target_frame = None
        self.large_preview_dialog = None
        self.large_preview_label = None
        self.receiver = None
        self.frame_timer = QTimer(self)
        self.frame_timer.timeout.connect(self.update_frame)
        self.query_timer = QTimer(self)
        self.query_timer.setInterval(250)
        self.query_timer.timeout.connect(self.query_position)
        self._build_ui()
        self.reload_gallery()

    @staticmethod
    def _path_key(path):
        return str(Path(path).resolve()).casefold()

    def _build_ui(self):
        root = QVBoxLayout(self)
        title = QLabel("Test Saved Extrinsic Calibration")
        title.setStyleSheet("font-size:22px; font-weight:bold; padding:6px;")
        root.addWidget(title)
        body = QHBoxLayout()

        saved_group = QGroupBox("Saved Calibrations")
        saved_layout = QVBoxLayout(saved_group)
        self.profile_label = QLabel()
        self.gallery = QListWidget()
        self.gallery.setViewMode(QListWidget.ViewMode.IconMode)
        self.gallery.setIconSize(QSize(190, 107))
        self.gallery.setGridSize(QSize(215, 180))
        self.gallery.setResizeMode(QListWidget.ResizeMode.Adjust)
        self.gallery.setMovement(QListWidget.Movement.Static)
        self.gallery.setWrapping(True)
        self.gallery.setWordWrap(True)
        self.gallery.setSpacing(4)
        self.gallery.setHorizontalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAlwaysOff
        )
        self.gallery.setItemDelegate(CalibrationItemDelegate(self.gallery))
        self.gallery.currentItemChanged.connect(self.load_selection)
        self.gallery.itemClicked.connect(self.activate_selection)
        border_legend = QLabel(
            '<span style="color:#27ae60; font-weight:bold;">Green: active</span>'
            ' &nbsp;|&nbsp; '
            '<span style="color:#d252d2; font-weight:bold;">Magenta: reference</span>'
        )
        saved_layout.addWidget(self.profile_label)
        saved_layout.addWidget(border_legend)
        saved_layout.addWidget(self.gallery, 1)

        test_panel = QWidget()
        test_layout = QVBoxLayout(test_panel)
        self.preview = QLabel("Select a calibration thumbnail")
        self.preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.preview.setMinimumSize(640, 360)
        self.preview.setStyleSheet("background:black; color:white; border:2px solid #3498db;")
        self.preview.setMouseTracking(True)
        self.preview.installEventFilter(self)
        self.details = QLabel("No calibration selected")
        self.details.setWordWrap(True)
        self.details.setStyleSheet("background:#17202a; color:white; padding:9px; font-weight:bold;")
        test_layout.addWidget(self.preview, 1)

        preview_actions = QHBoxLayout()
        preview_actions.addStretch()
        self.btn_large_preview = QPushButton("Large Preview")
        self.btn_side_by_side = QPushButton("Side-by-Side")
        for button in (self.btn_large_preview, self.btn_side_by_side):
            button.setMaximumWidth(170)
            button.setMinimumHeight(30)
        self.btn_large_preview.clicked.connect(self.open_large_preview)
        self.btn_side_by_side.clicked.connect(self.open_side_by_side_comparison)
        self.btn_large_preview.setEnabled(False)
        self.btn_side_by_side.setEnabled(False)
        preview_actions.addWidget(self.btn_large_preview)
        preview_actions.addWidget(self.btn_side_by_side)
        test_layout.addLayout(preview_actions)
        test_layout.addWidget(self.details)

        editing_group = QGroupBox("Editing Mode")
        editing_layout = QVBoxLayout(editing_group)
        editing_layout.setSpacing(10)
        editing_group.setMinimumWidth(500)

        mode_label = QLabel("Mode")
        mode_label.setStyleSheet("font-weight:bold;")
        self.mode_combo = QComboBox()
        self.mode_combo.addItem("Readjust Court", "readjust")
        self.mode_combo.addItem("Compare Courts", "compare")
        self.mode_combo.addItem("Compare and Readjust", "compare_edit")
        self.mode_combo.setMinimumHeight(42)
        self.mode_combo.currentIndexChanged.connect(
            lambda: self.set_edit_mode(self.mode_combo.currentData())
        )

        self.editing_help = QLabel(
            "Select a saved calibration from the left. Edit its landmarks, or use it "
            "as the reference for a comparison."
        )
        self.editing_help.setWordWrap(True)
        self.editing_help.setStyleSheet(
            "background:#17202a; color:white; padding:10px;"
        )
        self.btn_edit = QPushButton("Edit Calibration File")
        self.btn_restart_comparison = QPushButton("Choose New Reference")
        self.btn_save_edit = QPushButton("Save Modified Calibration")
        self.btn_cancel_edit = QPushButton("Cancel Adjustment")
        for button in (
            self.btn_edit, self.btn_restart_comparison,
            self.btn_save_edit, self.btn_cancel_edit,
        ):
            button.setMinimumHeight(42)
        self.btn_edit.clicked.connect(self.start_edit)
        self.btn_restart_comparison.clicked.connect(self.begin_comparison)
        self.btn_save_edit.clicked.connect(self.save_modified_calibration)
        self.btn_cancel_edit.clicked.connect(self.cancel_edit)

        self.drift_table = QTableWidget(0, 7)
        self.drift_table.setHorizontalHeaderLabels((
            "Index", "Landmark", "Pred X", "Pred Y",
            "Click X", "Click Y", "Error px",
        ))
        self.drift_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.drift_table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        header = self.drift_table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)

        self.drift_assessment = QLabel("No comparison available")
        self.drift_assessment.setWordWrap(True)
        self.drift_assessment.setStyleSheet(
            "padding:10px; border:1px solid #3498db; font-weight:bold;"
        )

        editing_layout.addWidget(mode_label)
        editing_layout.addWidget(self.mode_combo)
        editing_layout.addWidget(self.editing_help)
        editing_layout.addWidget(self.btn_edit)
        editing_layout.addWidget(self.btn_restart_comparison)
        editing_layout.addWidget(self.drift_table, 1)
        editing_layout.addWidget(self.drift_assessment)
        editing_layout.addWidget(self.btn_save_edit)
        editing_layout.addWidget(self.btn_cancel_edit)

        pan_group = QGroupBox("PTZ Projection Test")
        pan = QHBoxLayout(pan_group)
        self.btn_left = QPushButton("←")
        self.btn_center = QPushButton("⌾")
        self.btn_right = QPushButton("→")
        self.btn_left.setToolTip("Pan left")
        self.btn_center.setToolTip("Center camera")
        self.btn_right.setToolTip("Pan right")
        self.btn_left.pressed.connect(lambda: self._send(self.visca.pan_left(speed="06")))
        self.btn_left.released.connect(self.stop_pan)
        self.btn_center.clicked.connect(lambda: self._send(self.visca.abs_center()))
        self.btn_right.pressed.connect(lambda: self._send(self.visca.pan_right(speed="06")))
        self.btn_right.released.connect(self.stop_pan)
        pan.addWidget(self.btn_left)
        pan.addWidget(self.btn_center)
        pan.addWidget(self.btn_right)
        self.btn_left.installEventFilter(self)
        self.btn_center.installEventFilter(self)
        self.btn_right.installEventFilter(self)
        self.gallery.installEventFilter(self)
        test_layout.addWidget(pan_group)

        body.addWidget(saved_group, 2)
        body.addWidget(test_panel, 4)
        body.addWidget(editing_group, 2)
        root.addLayout(body, 1)
        footer = QHBoxLayout()
        back = QPushButton("Back to Calibration")
        controls = QPushButton("Open PTZ Control")
        back.clicked.connect(self.go_back)
        controls.clicked.connect(self.open_controls)
        footer.addWidget(back)
        footer.addStretch()
        footer.addWidget(controls)
        root.addLayout(footer)
        self._enable_actions(False)
        self.set_edit_mode("readjust", begin_selection=False)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

    def _entries(self):
        name = self.config.get_active_camera_profile() if self.config else None
        profile = self.config.get_camera_profiles().get(name, {}) if name else {}
        result = []
        for label, entry in profile.get("extrinsics", {}).items():
            if isinstance(entry, dict) and Path(entry.get("file", "")).is_file():
                result.append((label, entry, Path(entry["file"])))
        return name, profile, result

    def reload_gallery(self):
        name, profile, entries = self._entries()
        self.profile_label.setText(f"Camera profile: {name or 'None'}")
        active = profile.get("active_extrinsic")
        active_key = self._path_key(active) if active else None
        self.gallery.clear()
        active_item = None
        for label, entry, path in sorted(entries, reverse=True):
            error = entry.get("mean_reprojection_error")
            error_text = f"{float(error):.2f} px" if error is not None else "--"
            start_angle = entry.get("init_angle")
            if start_angle is None:
                try:
                    with path.open("r", encoding="utf-8") as handle:
                        start_angle = json.load(handle).get("init_angle")
                except (OSError, ValueError, TypeError):
                    start_angle = None
            try:
                angle_text = f"{float(np.asarray(start_angle).reshape(-1)[0]):.2f} deg"
            except (TypeError, ValueError, IndexError):
                angle_text = "--"
            status = []
            if self._path_key(path) == active_key:
                status.append("ACTIVE")
            if entry.get("modified"):
                status.append("MODIFIED")
            prefix = " | ".join(status)
            prefix = f"{prefix}\n" if prefix else ""
            item = QListWidgetItem(
                f"{prefix}{label}\nStart angle: {angle_text}\nError: {error_text}"
            )
            image = entry.get("preview_image") or entry.get("source_frame")
            if image and Path(image).is_file():
                item.setIcon(QIcon(str(image)))
            item.setData(Qt.ItemDataRole.UserRole, str(path))
            item.setData(int(Qt.ItemDataRole.UserRole) + 1, image)
            item.setData(
                int(Qt.ItemDataRole.UserRole) + 2,
                entry.get("source_frame"),
            )
            self.gallery.addItem(item)
            if self._path_key(path) == active_key:
                active_item = item
        if active_item:
            self.gallery.setCurrentItem(active_item)
        elif self.gallery.count():
            self.gallery.setCurrentRow(0)
        self._refresh_gallery_borders()

    def _refresh_gallery_borders(self):
        active_key = self._path_key(self.selected_path) if self.selected_path else None
        reference_key = (
            self._path_key(self.reference_path) if self.reference_path else None
        )
        for row in range(self.gallery.count()):
            item = self.gallery.item(row)
            item_key = self._path_key(item.data(Qt.ItemDataRole.UserRole))
            item.setData(
                CalibrationItemDelegate.ACTIVE_ROLE,
                bool(active_key and item_key == active_key),
            )
            item.setData(
                CalibrationItemDelegate.REFERENCE_ROLE,
                bool(reference_key and item_key == reference_key),
            )
        self.gallery.viewport().update()

    def load_selection(self, item, _previous=None):
        self.stop_live_test()
        if item is None:
            self._enable_actions(False)
            return
        path = Path(item.data(Qt.ItemDataRole.UserRole))
        try:
            with path.open("r", encoding="utf-8") as handle:
                data = json.load(handle)
            missing = {"K", "rvec", "tvec", "init_angle"} - set(data)
            if missing:
                raise ValueError("Missing fields: " + ", ".join(sorted(missing)))
            data["K"] = np.asarray(data["K"], dtype=float).reshape(3, 3)
            data["dist"] = np.asarray(data.get("dist", np.zeros((1, 5))), dtype=float)
            data["rvec"] = np.asarray(data["rvec"], dtype=float).reshape(3, 1)
            data["tvec"] = np.asarray(data["tvec"], dtype=float).reshape(3, 1)
            data["init_angle"] = float(np.asarray(data["init_angle"]).reshape(-1)[0])
        except Exception as exc:
            QMessageBox.critical(self, "Invalid Calibration", str(exc))
            return
        self.selected_path = path
        self.calibration = data
        self.selected_image = item.data(int(Qt.ItemDataRole.UserRole) + 1)
        self.selected_source = (
            data.get("source_frame")
            or item.data(int(Qt.ItemDataRole.UserRole) + 2)
        )
        self._refresh_gallery_borders()
        error = data.get("mean_reprojection_error")
        error_text = f"{float(error):.2f} px" if error is not None else "--"
        modified_text = (
            " | Modified landmark revision"
            if data.get("modified")
            else ""
        )
        self.details.setText(
            f"{path.stem} | Reference angle: {data['init_angle']:.2f} deg | "
            f"Mean error: {error_text}{modified_text}"
        )
        self._enable_actions(True)
        self.show_saved_preview()

    def _enable_actions(self, enabled):
        for button in (self.btn_left, self.btn_center, self.btn_right):
            button.setEnabled(enabled)
        self.btn_edit.setEnabled(enabled and not self.editing)
        self.btn_restart_comparison.setEnabled(enabled and not self.editing)
        self.btn_save_edit.setEnabled(enabled and self.editing)
        self.btn_cancel_edit.setEnabled(enabled and self.editing)

    def set_edit_mode(self, mode, begin_selection=True):
        if mode not in ("readjust", "compare", "compare_edit"):
            return
        previous_mode = self.edit_mode
        comparison_modes = ("compare", "compare_edit")
        preserve_comparison = (
            previous_mode in comparison_modes
            and mode in comparison_modes
            and self.reference_path is not None
            and self.reference_calibration is not None
        )
        preserved_reference_path = self.reference_path
        preserved_reference = self.reference_calibration
        preserved_selecting = self.comparison_selecting
        if self.editing:
            self.cancel_edit()
        self.edit_mode = mode
        self.comparison_selecting = False
        self.reference_path = (
            preserved_reference_path if preserve_comparison else None
        )
        self.reference_calibration = (
            preserved_reference if preserve_comparison else None
        )
        self.reference_projected_points = None
        self.reference_drifts = None
        self.comparison_reference_frame = None
        self.comparison_target_frame = None
        self._clear_drift_report()

        readjust = mode == "readjust"
        comparing = mode in ("compare", "compare_edit")
        self.btn_edit.setVisible(readjust)
        self.btn_restart_comparison.setVisible(comparing)
        self.drift_table.setVisible(comparing)
        self.drift_assessment.setVisible(comparing)
        self.btn_side_by_side.setVisible(comparing)
        self.btn_side_by_side.setEnabled(False)
        self.btn_save_edit.setVisible(mode != "compare")
        self.btn_cancel_edit.setVisible(mode != "compare")

        combo_index = self.mode_combo.findData(mode)
        if combo_index >= 0 and self.mode_combo.currentIndex() != combo_index:
            self.mode_combo.blockSignals(True)
            self.mode_combo.setCurrentIndex(combo_index)
            self.mode_combo.blockSignals(False)

        # Always remove the previous mode's edit/comparison drawing first.
        if self.calibration is not None:
            self.show_saved_preview()

        if readjust:
            self.editing_help.setText(
                "Select one calibration from the left, then start editing its "
                "saved court landmarks."
            )
        elif mode == "compare":
            self.editing_help.setText(
                "The selected calibration becomes the reference. Then choose the "
                "second calibration from the gallery on the left."
            )
        else:
            self.editing_help.setText(
                "Select a reference, then choose the calibration to readjust. "
                "The drift report updates as its landmarks move."
            )
        self._enable_actions(self.calibration is not None)
        if comparing and self.calibration is not None:
            if preserve_comparison:
                same_as_reference = (
                    self._path_key(self.selected_path)
                    == self._path_key(self.reference_path)
                )
                if preserved_selecting or same_as_reference:
                    self.comparison_selecting = True
                    self.details.setText(
                        f"Reference selected: {self.reference_path.stem}\n"
                        "Choose the second calibration from the gallery on the left."
                    )
                elif mode == "compare_edit":
                    self.start_edit(keep_reference=True)
                else:
                    self.show_calibration_comparison()
            elif begin_selection:
                self.begin_comparison()
        self._refresh_gallery_borders()

    def _clear_drift_report(self):
        self.drift_table.setRowCount(0)
        self.drift_assessment.setText("No comparison available")
        self.comparison_reference_frame = None
        self.comparison_target_frame = None
        self.btn_side_by_side.setEnabled(False)

    def _update_drift_report(
        self, point_indices, reference_points, clicked_points, drifts
    ):
        self.drift_table.setRowCount(len(point_indices))
        for row, (index, prediction, clicked, error) in enumerate(zip(
            point_indices, reference_points, clicked_points, drifts
        )):
            name = (
                self.POINT_NAMES[index]
                if 0 <= index < len(self.POINT_NAMES)
                else "Unknown landmark"
            )
            values = (
                str(index), name,
                f"{prediction[0]:.1f}", f"{prediction[1]:.1f}",
                f"{clicked[0]:.1f}", f"{clicked[1]:.1f}",
                f"{error:.1f}",
            )
            for column, value in enumerate(values):
                item = QTableWidgetItem(value)
                if column != 1:
                    item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                self.drift_table.setItem(row, column, item)

        mean_error = float(np.mean(drifts)) if len(drifts) else float("nan")
        max_error = float(np.max(drifts)) if len(drifts) else float("nan")
        if not np.isfinite(mean_error):
            assessment = "Unavailable: no matching landmarks were found."
            color = "#7f8c8d"
        elif mean_error <= 5.0:
            assessment = "Good: the two calibrations are closely aligned."
            color = "#27ae60"
        elif mean_error <= 15.0:
            assessment = "Review: inspect the landmarks with the largest drift."
            color = "#d68910"
        else:
            assessment = "Poor: recalibration or landmark correction is recommended."
            color = "#c0392b"
        self.drift_assessment.setText(
            f"Mean {mean_error:.2f} px | Median {np.median(drifts):.2f} px | "
            f"Maximum {max_error:.2f} px\n{assessment}"
        )
        self.drift_assessment.setStyleSheet(
            f"padding:10px; border:1px solid {color}; color:{color}; font-weight:bold;"
        )

    def activate_selection(self, _item):
        """Make a clicked thumbnail active and begin its live projection."""
        if not self.selected_path or not self.calibration:
            return
        if self.comparison_selecting:
            self.finish_comparison_selection()
            return
        if (
            self.edit_mode == "compare"
            and self.reference_path is not None
            and self._path_key(self.selected_path) != self._path_key(self.reference_path)
        ):
            self.show_calibration_comparison()
            return
        name = self.config.get_active_camera_profile()
        try:
            saved = self.config.set_profile_active_extrinsic(
                name, self.selected_path
            )
        except (ValueError, OSError) as exc:
            QMessageBox.critical(self, "Selection Failed", str(exc))
            return
        if not saved:
            QMessageBox.critical(
                self, "Selection Failed", "The calibration could not be activated."
            )
            return
        self.reload_gallery()
        self.start_live_test()
        self.setFocus(Qt.FocusReason.MouseFocusReason)

    def show_saved_preview(self):
        self.stop_live_test()
        frame = cv2.imread(str(self.selected_image)) if self.selected_image else None
        if frame is None:
            self.preview.setPixmap(QPixmap())
            self.preview.setText("No thumbnail was saved for this older calibration.")
            return
        self.show_frame(frame)

    def start_edit(self, _checked=False, keep_reference=False):
        """Restore saved correspondences and edit this calibration alone."""
        self.stop_live_test()
        if not self.calibration:
            return
        required = ("points_2d", "points_3d", "point_indices")
        if any(not self.calibration.get(key) for key in required):
            QMessageBox.warning(
                self,
                "Landmarks Unavailable",
                "This older calibration does not contain saved landmark correspondences.",
            )
            return
        source = cv2.imread(str(self.selected_source)) if self.selected_source else None
        if source is None:
            QMessageBox.warning(
                self,
                "Source Frame Unavailable",
                "The original frozen calibration frame was not saved, so its landmarks cannot be adjusted.",
            )
            return

        self.editing = True
        self.edit_original_calibration = deepcopy(self.calibration)
        if not keep_reference:
            self.reference_path = None
            self.reference_calibration = None
            self.reference_projected_points = None
            self.reference_drifts = None
        self.edit_frame = source
        self.edit_points = np.asarray(self.calibration["points_2d"], dtype=np.float32).reshape(-1, 2)
        self.edit_world_points = np.asarray(self.calibration["points_3d"], dtype=np.float32).reshape(-1, 3)
        self.edit_point_indices = [int(value) for value in self.calibration["point_indices"]]
        self.edit_selected = None
        self.edit_dragging = False
        self.edit_drag_start = None
        self.edit_undo_stack.clear()
        self.gallery.setEnabled(False)
        self._enable_actions(True)
        self.btn_left.setEnabled(False)
        self.btn_center.setEnabled(False)
        self.btn_right.setEnabled(False)
        if keep_reference:
            self.details.setText(
                f"Editing: {self.selected_path.stem} | "
                f"Reference: {self.reference_path.stem}\n"
                "Drag a white landmark; the drift report updates automatically."
            )
        else:
            self.details.setText(
                f"Editing: {self.selected_path.stem}\n"
                "Drag a white landmark, or use Shift + Arrow keys for fine adjustment."
            )
        self.recalculate_edit()

    def begin_comparison(self):
        """Use the selected gallery item as reference, then wait for a target."""
        if not self.calibration or not self.selected_path:
            return
        if self.gallery.count() < 2:
            QMessageBox.warning(
                self,
                "Two Calibrations Required",
                "Save at least two extrinsic calibrations before comparing them.",
            )
            return
        self.stop_live_test()
        self.reference_path = Path(self.selected_path)
        self.reference_calibration = deepcopy(self.calibration)
        self.comparison_selecting = True
        self._clear_drift_report()
        self._refresh_gallery_borders()
        self.details.setText(
            f"Reference selected: {self.reference_path.stem}\n"
            "Now click the calibration you want to compare from the gallery on the left."
        )

    def finish_comparison_selection(self):
        if not self.reference_path or not self.reference_calibration:
            self.comparison_selecting = False
            return
        if self._path_key(self.selected_path) == self._path_key(self.reference_path):
            self.details.setText(
                f"Reference selected: {self.reference_path.stem}\n"
                "Choose a different calibration from the gallery on the left."
            )
            return
        self.comparison_selecting = False
        if self.edit_mode == "compare_edit":
            self.start_edit(keep_reference=True)
        else:
            self.show_calibration_comparison()

    def show_calibration_comparison(self):
        required = ("points_2d", "points_3d", "point_indices")
        if any(not self.calibration.get(key) for key in required):
            QMessageBox.warning(
                self,
                "Keypoints Unavailable",
                "The calibration being compared does not contain saved landmark correspondences.",
            )
            return
        source_path = self.calibration.get("source_frame") or self.selected_source
        frame = cv2.imread(str(source_path)) if source_path else None
        if frame is None:
            QMessageBox.warning(
                self, "Source Frame Unavailable",
                "The calibration frame was not saved, so the comparison cannot be displayed.",
            )
            return
        world_points = np.asarray(self.calibration["points_3d"], dtype=float).reshape(-1, 3)
        target_points = np.asarray(self.calibration["points_2d"], dtype=float).reshape(-1, 2)
        point_indices = [int(value) for value in self.calibration["point_indices"]]
        angle_delta = (
            float(self.calibration["init_angle"])
            - float(self.reference_calibration["init_angle"])
        )
        reference_rvec, reference_tvec = calculate_panned_extrinsics(
            angle_delta,
            self.reference_calibration["rvec"],
            self.reference_calibration["tvec"],
        )
        reference_points, _ = cv2.projectPoints(
            world_points,
            reference_rvec,
            reference_tvec,
            self.reference_calibration["K"],
            self.reference_calibration["dist"],
        )
        reference_points = reference_points.reshape(-1, 2)
        drifts = np.linalg.norm(target_points - reference_points, axis=1)
        self._update_drift_report(
            point_indices, reference_points, target_points, drifts
        )

        target_overlay = draw_extrinsic_court(
            frame,
            self.calibration["K"], self.calibration["dist"],
            self.calibration["rvec"], self.calibration["tvec"],
            color=(0, 220, 60),
        )
        reference_overlay = draw_extrinsic_court(
            frame,
            self.reference_calibration["K"],
            self.reference_calibration["dist"],
            reference_rvec, reference_tvec,
            color=(220, 0, 220), thickness=2,
        )
        self.comparison_target_frame = target_overlay.copy()
        self.comparison_reference_frame = reference_overlay.copy()
        self.btn_side_by_side.setEnabled(True)
        output = draw_extrinsic_court(
            target_overlay,
            self.reference_calibration["K"],
            self.reference_calibration["dist"],
            reference_rvec, reference_tvec,
            color=(220, 0, 220), thickness=2,
        )
        for index, target, reference, drift in zip(
            point_indices, target_points, reference_points, drifts
        ):
            if (
                not np.isfinite(target).all()
                or not np.isfinite(reference).all()
                or np.max(np.abs(target)) > 1_000_000
                or np.max(np.abs(reference)) > 1_000_000
            ):
                continue
            target_center = tuple(int(value) for value in np.rint(target))
            reference_center = tuple(int(value) for value in np.rint(reference))
            cv2.line(output, reference_center, target_center, (0, 220, 220), 1, cv2.LINE_AA)
            cv2.drawMarker(
                output, reference_center, (220, 0, 220),
                cv2.MARKER_TILTED_CROSS, 13, 2, cv2.LINE_AA,
            )
            cv2.circle(output, target_center, 6, (255, 255, 255), 2)
            cv2.putText(
                output, f"{index}: {drift:.1f}px",
                (target_center[0] + 8, target_center[1] - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 220, 220), 1, cv2.LINE_AA,
            )
        self.show_frame(output)
        self.details.setText(
            f"Reference: {self.reference_path.stem} (magenta) | "
            f"Compared: {self.selected_path.stem} (green)\n"
            f"Keypoint drift: mean {np.mean(drifts):.2f} px | "
            f"median {np.median(drifts):.2f} px | max {np.max(drifts):.2f} px | "
            f"points {len(drifts)}"
        )

    @staticmethod
    def _load_calibration_data(path):
        with Path(path).open("r", encoding="utf-8") as handle:
            data = json.load(handle)
        missing = {"K", "rvec", "tvec", "init_angle"} - set(data)
        if missing:
            raise ValueError("Missing fields: " + ", ".join(sorted(missing)))
        data["K"] = np.asarray(data["K"], dtype=float).reshape(3, 3)
        data["dist"] = np.asarray(
            data.get("dist", np.zeros((1, 5))), dtype=float
        )
        data["rvec"] = np.asarray(data["rvec"], dtype=float).reshape(3, 1)
        data["tvec"] = np.asarray(data["tvec"], dtype=float).reshape(3, 1)
        data["init_angle"] = float(np.asarray(data["init_angle"]).reshape(-1)[0])
        return data

    def cancel_edit(self):
        if self.edit_original_calibration is not None:
            self.calibration = self.edit_original_calibration
        self.editing = False
        self.edit_original_calibration = None
        self.reference_path = None
        self.reference_calibration = None
        self.reference_projected_points = None
        self.reference_drifts = None
        self.comparison_selecting = False
        self.gallery.setEnabled(True)
        self._clear_drift_report()
        self.edit_frame = None
        self.edit_points = None
        self.edit_selected = None
        self.edit_dragging = False
        self.edit_drag_start = None
        self.edit_undo_stack.clear()
        self._enable_actions(self.calibration is not None)
        self._refresh_gallery_borders()
        self.show_saved_preview()

    def _preview_to_frame(self, position, image_label=None):
        if image_label is None:
            image_label = self.preview
        if self.edit_frame is None or image_label.pixmap() is None:
            return None
        frame_h, frame_w = self.edit_frame.shape[:2]
        scale = min(
            image_label.width() / frame_w,
            image_label.height() / frame_h,
        )
        shown_w, shown_h = frame_w * scale, frame_h * scale
        offset_x = (image_label.width() - shown_w) / 2.0
        offset_y = (image_label.height() - shown_h) / 2.0
        x = (position.x() - offset_x) / scale
        y = (position.y() - offset_y) / scale
        if not (0 <= x < frame_w and 0 <= y < frame_h):
            return None
        return np.asarray([x, y], dtype=np.float32)

    def _edit_mouse_press(self, event, image_label=None):
        if image_label is None:
            image_label = self.preview
        point = self._preview_to_frame(event.position(), image_label)
        if point is None or self.edit_points is None:
            return False
        scale = min(
            image_label.width() / self.edit_frame.shape[1],
            image_label.height() / self.edit_frame.shape[0],
        )
        distances = np.linalg.norm(self.edit_points - point, axis=1)
        nearest = int(np.argmin(distances))
        if distances[nearest] > max(12.0, 20.0 / max(scale, 1e-6)):
            return False
        self.edit_selected = nearest
        self.edit_dragging = True
        self.edit_drag_start = self.edit_points[nearest].copy()
        image_label.setFocus(Qt.FocusReason.MouseFocusReason)
        self.redraw_edit_frame()
        return True

    def _edit_mouse_move(self, event, image_label=None):
        if not self.edit_dragging or self.edit_selected is None:
            return False
        point = self._preview_to_frame(event.position(), image_label)
        if point is None:
            return True
        self.edit_points[self.edit_selected] = point
        self.redraw_edit_frame()
        return True

    def _edit_mouse_release(self, event, image_label=None):
        if not self.edit_dragging:
            return False
        self._edit_mouse_move(event, image_label)
        self.edit_dragging = False
        if (
            self.edit_selected is not None
            and self.edit_drag_start is not None
            and not np.array_equal(
                self.edit_drag_start, self.edit_points[self.edit_selected]
            )
        ):
            self.edit_undo_stack.append(
                (self.edit_selected, self.edit_drag_start.copy())
            )
        self.edit_drag_start = None
        self.recalculate_edit()
        return True

    def _handle_edit_key_press(self, event):
        if not self.editing:
            return False
        if (
            event.key() == Qt.Key.Key_Z
            and event.modifiers() & Qt.KeyboardModifier.ControlModifier
        ):
            if self.edit_undo_stack:
                position, previous = self.edit_undo_stack.pop()
                self.edit_points[position] = previous
                self.edit_selected = position
                self.recalculate_edit()
            return True
        if event.key() not in (
            Qt.Key.Key_Left, Qt.Key.Key_Right,
            Qt.Key.Key_Up, Qt.Key.Key_Down,
        ):
            return False
        if not event.modifiers() & Qt.KeyboardModifier.ShiftModifier:
            return False
        if self.edit_selected is None:
            self.details.setText(
                "Select a white landmark first, then use Shift + Arrow keys."
            )
            return True
        delta = {
            Qt.Key.Key_Left: (-5, 0),
            Qt.Key.Key_Right: (5, 0),
            Qt.Key.Key_Up: (0, -5),
            Qt.Key.Key_Down: (0, 5),
        }[event.key()]
        previous = self.edit_points[self.edit_selected].copy()
        self.edit_undo_stack.append((self.edit_selected, previous))
        frame_h, frame_w = self.edit_frame.shape[:2]
        self.edit_points[self.edit_selected, 0] = np.clip(
            previous[0] + delta[0], 0, frame_w - 1
        )
        self.edit_points[self.edit_selected, 1] = np.clip(
            previous[1] + delta[1], 0, frame_h - 1
        )
        self.recalculate_edit()
        return True

    def recalculate_edit(self):
        if self.edit_points is None or len(self.edit_points) < 4:
            return False
        success, rvec, tvec = cv2.solvePnP(
            self.edit_world_points,
            self.edit_points,
            self.calibration["K"],
            self.calibration["dist"],
            flags=cv2.SOLVEPNP_ITERATIVE,
        )
        if not success:
            QMessageBox.warning(self, "Recalculation Failed", "OpenCV could not calculate a pose from the adjusted points.")
            return False
        self.calibration["rvec"] = rvec
        self.calibration["tvec"] = tvec
        projected, _ = cv2.projectPoints(
            self.edit_world_points, rvec, tvec,
            self.calibration["K"], self.calibration["dist"],
        )
        errors = np.linalg.norm(self.edit_points - projected.reshape(-1, 2), axis=1)
        self.calibration["mean_reprojection_error"] = float(np.mean(errors))
        self._update_reference_comparison()
        self.redraw_edit_frame()
        return True

    def _update_reference_comparison(self):
        if self.reference_calibration is None or self.edit_world_points is None:
            self.reference_projected_points = None
            self.reference_drifts = None
            current_error = float(
                self.calibration.get("mean_reprojection_error", 0.0)
            )
            self.details.setText(
                f"Editing: {self.selected_path.stem} | "
                f"Mean reprojection error: {current_error:.2f} px\n"
                "Drag a white landmark, or use Shift + Arrow keys. "
                "Save Modified Calibration to keep this revision."
            )
            return
        angle_delta = (
            float(self.calibration["init_angle"])
            - float(self.reference_calibration["init_angle"])
        )
        reference_rvec, reference_tvec = calculate_panned_extrinsics(
            angle_delta,
            self.reference_calibration["rvec"],
            self.reference_calibration["tvec"],
        )
        projected, _ = cv2.projectPoints(
            self.edit_world_points,
            reference_rvec,
            reference_tvec,
            self.reference_calibration["K"],
            self.reference_calibration["dist"],
        )
        self.reference_projected_points = projected.reshape(-1, 2)
        self.reference_drifts = np.linalg.norm(
            self.edit_points - self.reference_projected_points, axis=1
        )
        self._update_drift_report(
            self.edit_point_indices,
            self.reference_projected_points,
            self.edit_points,
            self.reference_drifts,
        )
        current_error = float(self.calibration.get("mean_reprojection_error", 0.0))
        reference_error = self.reference_calibration.get("mean_reprojection_error")
        reference_error_text = (
            f"{float(reference_error):.2f} px" if reference_error is not None else "--"
        )
        self.details.setText(
            f"Editing: {self.selected_path.stem} | Reference: {self.reference_path.stem}\n"
            f"Edited reprojection error: {current_error:.2f} px | "
            f"Reference reprojection error: {reference_error_text}\n"
            f"Keypoint drift: mean {np.mean(self.reference_drifts):.2f} px | "
            f"median {np.median(self.reference_drifts):.2f} px | "
            f"max {np.max(self.reference_drifts):.2f} px | "
            f"points {len(self.reference_drifts)}"
        )

    def redraw_edit_frame(self):
        if self.edit_frame is None:
            return
        frame = draw_extrinsic_court(
            self.edit_frame,
            self.calibration["K"], self.calibration["dist"],
            self.calibration["rvec"], self.calibration["tvec"],
            color=(0, 220, 60),
        )
        self.comparison_target_frame = None
        self.comparison_reference_frame = None
        if self.reference_calibration is not None:
            angle_delta = (
                float(self.calibration["init_angle"])
                - float(self.reference_calibration["init_angle"])
            )
            reference_rvec, reference_tvec = calculate_panned_extrinsics(
                angle_delta,
                self.reference_calibration["rvec"],
                self.reference_calibration["tvec"],
            )
            reference_frame = draw_extrinsic_court(
                self.edit_frame,
                self.reference_calibration["K"],
                self.reference_calibration["dist"],
                reference_rvec,
                reference_tvec,
                color=(220, 0, 220),
                thickness=2,
            )
            self.comparison_target_frame = frame.copy()
            self.comparison_reference_frame = reference_frame.copy()
            self.btn_side_by_side.setEnabled(True)
            frame = draw_extrinsic_court(
                frame,
                self.reference_calibration["K"],
                self.reference_calibration["dist"],
                reference_rvec,
                reference_tvec,
                color=(220, 0, 220),
                thickness=2,
            )
        for position, (point_index, point) in enumerate(zip(self.edit_point_indices, self.edit_points)):
            center = tuple(int(value) for value in np.rint(point))
            if self.reference_projected_points is not None:
                reference_point = self.reference_projected_points[position]
                if (
                    not np.isfinite(reference_point).all()
                    or np.max(np.abs(reference_point)) > 1_000_000
                ):
                    reference_point = None
                if reference_point is None:
                    cv2.circle(frame, center, 7, (255, 255, 255), 2)
                    continue
                reference_center = tuple(
                    int(value)
                    for value in np.rint(reference_point)
                )
                cv2.line(frame, reference_center, center, (0, 220, 220), 1, cv2.LINE_AA)
                cv2.drawMarker(
                    frame, reference_center, (220, 0, 220),
                    cv2.MARKER_TILTED_CROSS, 13, 2, cv2.LINE_AA,
                )
            cv2.circle(frame, center, 7, (255, 255, 255), 2)
            if position == self.edit_selected:
                cv2.circle(frame, center, 11, (0, 255, 255), 2)
            cv2.putText(frame, str(point_index), (center[0] + 9, center[1] - 9), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
        self.show_frame(frame)

    def save_modified_calibration(self):
        if not self.editing or not self.recalculate_edit():
            return
        profile_name = self.config.get_active_camera_profile()
        timestamp = datetime.now()
        revision_name = timestamp.strftime("%Y-%m-%d_%H-%M-%S")
        output_dir = self.selected_path.parent
        json_path = output_dir / f"{revision_name}.json"
        suffix = 2
        while json_path.exists():
            json_path = output_dir / f"{revision_name}_{suffix}.json"
            suffix += 1
        revision_name = json_path.stem
        source_path = output_dir / f"{revision_name}_frame.jpg"
        preview_path = output_dir / f"{revision_name}_preview.jpg"

        projected, _ = cv2.projectPoints(
            self.edit_world_points, self.calibration["rvec"], self.calibration["tvec"],
            self.calibration["K"], self.calibration["dist"],
        )
        projected = projected.reshape(-1, 2)
        errors = np.linalg.norm(self.edit_points - projected, axis=1)
        correspondences = []
        for index, world, clicked, result, error in zip(
            self.edit_point_indices, self.edit_world_points, self.edit_points,
            projected, errors,
        ):
            correspondences.append({
                "point_index": int(index),
                "world_point_3d": world.astype(float).tolist(),
                "clicked_pixel_2d": clicked.astype(float).tolist(),
                "projected_pixel_2d": result.astype(float).tolist(),
                "reprojection_error_px": float(error),
            })

        data = deepcopy(self.calibration)
        data.update({
            "K": self.calibration["K"].tolist(),
            "dist": self.calibration["dist"].tolist(),
            "rvec": self.calibration["rvec"].tolist(),
            "tvec": self.calibration["tvec"].tolist(),
            "points_2d": self.edit_points.astype(float).tolist(),
            "points_3d": self.edit_world_points.astype(float).tolist(),
            "point_indices": self.edit_point_indices,
            "projected_points_2d": projected.astype(float).tolist(),
            "reprojection_errors": errors.astype(float).tolist(),
            "mean_reprojection_error": float(np.mean(errors)),
            "point_correspondences": correspondences,
            "camera_profile": profile_name,
            "calibration_name": revision_name,
            "created_at": timestamp.isoformat(),
            "modified": True,
            "modified_from": self.selected_path.as_posix(),
            "modification_note": "Landmark points adjusted from a saved extrinsic calibration.",
            "source_frame": source_path.as_posix(),
            "preview_image": preview_path.as_posix(),
        })
        preview = draw_extrinsic_court(
            self.edit_frame,
            self.calibration["K"], self.calibration["dist"],
            self.calibration["rvec"], self.calibration["tvec"],
        )
        if not cv2.imwrite(str(source_path), self.edit_frame) or not cv2.imwrite(str(preview_path), preview):
            QMessageBox.critical(self, "Save Failed", "The revision images could not be saved.")
            return
        with json_path.open("w", encoding="utf-8") as handle:
            json.dump(data, handle, indent=2)
        metadata = {
            "created_at": timestamp.isoformat(),
            "mean_reprojection_error": float(np.mean(errors)),
            "num_points": len(self.edit_points),
            "init_angle": float(self.calibration["init_angle"]),
            "image_size": data.get("image_size"),
            "intrinsic_source": data.get("intrinsic_source"),
            "source_frame": source_path.as_posix(),
            "preview_image": preview_path.as_posix(),
            "modified": True,
            "modified_from": self.selected_path.as_posix(),
            "modification_note": data["modification_note"],
        }
        if not self.config.register_profile_extrinsic(
            profile_name, revision_name, json_path.as_posix(), metadata
        ):
            QMessageBox.critical(self, "Save Failed", "The camera profile could not be updated.")
            return
        self.editing = False
        self.edit_original_calibration = None
        self.reference_path = None
        self.reference_calibration = None
        self.reference_projected_points = None
        self.reference_drifts = None
        self.comparison_selecting = False
        self.gallery.setEnabled(True)
        self._clear_drift_report()
        self.reload_gallery()
        QMessageBox.information(
            self,
            "Modified Calibration Saved",
            "The adjusted calibration was saved as a new revision and set as active.",
        )

    def start_live_test(self):
        if not self.calibration:
            return
        frame = self.usb.read()
        if frame is None:
            QMessageBox.warning(self, "Camera Unavailable", "Connect the profile camera first.")
            return
        saved = self.calibration.get("image_size")
        if isinstance(saved, list) and len(saved) >= 2 and (frame.shape[1], frame.shape[0]) != (int(saved[0]), int(saved[1])):
            answer = QMessageBox.question(
                self, "Resolution Mismatch",
                f"Calibration: {saved[0]} x {saved[1]}\nLive camera: {frame.shape[1]} x {frame.shape[0]}\n\nContinue?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if answer != QMessageBox.StandardButton.Yes:
                return
        self.live = True
        self.frame_timer.start(33)
        self.query_timer.start()
        self.update_frame()

    def stop_live_test(self):
        self.live = False
        self.frame_timer.stop()
        self.query_timer.stop()

    def update_frame(self):
        if not self.live or not self.calibration:
            return
        frame = self.usb.read()
        if frame is None:
            return
        delta = self.camera_angle - self.calibration["init_angle"]
        rvec, tvec = calculate_panned_extrinsics(delta, self.calibration["rvec"], self.calibration["tvec"])
        frame = draw_extrinsic_court(frame, self.calibration["K"], self.calibration["dist"], rvec, tvec)
        self.show_frame(frame)
        self.details.setText(
            f"{self.selected_path.stem} | Reference: {self.calibration['init_angle']:.2f} deg | Current: {self.camera_angle:.2f} deg | Delta: {delta:+.2f} deg"
        )

    @staticmethod
    def _frame_to_pixmap(frame, width, height):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame_h, frame_w, channels = rgb.shape
        image = QImage(
            rgb.data, frame_w, frame_h, channels * frame_w,
            QImage.Format.Format_RGB888,
        ).copy()
        return QPixmap.fromImage(image).scaled(
            width, height,
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )

    def open_large_preview(self):
        if self.last_display_frame is None:
            return
        dialog = QDialog(self)
        self.large_preview_dialog = dialog
        dialog.setWindowTitle("Large Calibration Preview")
        layout = QVBoxLayout(dialog)
        if self.editing:
            instruction = QLabel(
                "Drag a white landmark to readjust it. Use Shift + Arrow keys "
                "for fine adjustment and Ctrl + Z to undo."
            )
            instruction.setWordWrap(True)
            instruction.setStyleSheet(
                "background:#17202a; color:white; padding:8px; font-weight:bold;"
            )
            layout.addWidget(instruction)
        image_label = QLabel()
        self.large_preview_label = image_label
        image_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        image_label.setStyleSheet("background:black;")
        image_label.setMouseTracking(True)
        image_label.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        if self.editing:
            image_label.setCursor(Qt.CursorShape.CrossCursor)
            image_label.installEventFilter(self)
        geometry = self.screen().availableGeometry()
        width = min(1500, max(900, geometry.width() - 120))
        height = min(900, max(560, geometry.height() - 160))
        dialog.resize(width, height)
        image_label.setMinimumSize(width - 40, height - 140)
        image_label.setPixmap(self._frame_to_pixmap(
            self.last_display_frame, width - 40, height - 140
        ))
        close_button = QPushButton("Close")
        close_button.clicked.connect(dialog.accept)
        layout.addWidget(image_label, 1)
        layout.addWidget(close_button)
        if self.editing:
            image_label.setFocus(Qt.FocusReason.OtherFocusReason)
        dialog.exec()
        self.large_preview_label = None
        self.large_preview_dialog = None

    def open_side_by_side_comparison(self):
        if (
            self.comparison_reference_frame is None
            or self.comparison_target_frame is None
        ):
            return
        dialog = QDialog(self)
        dialog.setWindowTitle("Side-by-Side Calibration Comparison")
        root = QVBoxLayout(dialog)
        images = QHBoxLayout()
        geometry = self.screen().availableGeometry()
        width = min(1800, max(1100, geometry.width() - 80))
        height = min(900, max(600, geometry.height() - 140))
        dialog.resize(width, height)
        image_width = (width - 55) // 2
        image_height = height - 130

        for title, color, frame in (
            (f"Reference: {self.reference_path.stem}", "#d252d2", self.comparison_reference_frame),
            (f"Compared: {self.selected_path.stem}", "#27ae60", self.comparison_target_frame),
        ):
            panel = QWidget()
            panel_layout = QVBoxLayout(panel)
            caption = QLabel(title)
            caption.setAlignment(Qt.AlignmentFlag.AlignCenter)
            caption.setStyleSheet(
                f"color:{color}; font-weight:bold; padding:6px;"
            )
            image_label = QLabel()
            image_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            image_label.setStyleSheet("background:black;")
            image_label.setPixmap(self._frame_to_pixmap(
                frame, image_width, image_height
            ))
            panel_layout.addWidget(caption)
            panel_layout.addWidget(image_label, 1)
            images.addWidget(panel, 1)

        close_button = QPushButton("Close")
        close_button.clicked.connect(dialog.accept)
        root.addLayout(images, 1)
        root.addWidget(close_button)
        dialog.exec()

    def show_frame(self, frame):
        self.last_display_frame = frame.copy()
        self.btn_large_preview.setEnabled(True)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w, channels = rgb.shape
        image = QImage(rgb.data, w, h, channels * w, QImage.Format.Format_RGB888).copy()
        self.preview.setPixmap(QPixmap.fromImage(image).scaled(
            self.preview.size(), Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        ))
        if self.large_preview_label is not None:
            self.large_preview_label.setPixmap(self._frame_to_pixmap(
                frame,
                self.large_preview_label.width(),
                self.large_preview_label.height(),
            ))

    def _send(self, command):
        if not self.visca or not self.visca.camera_ip or not self.visca.port:
            return
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
                sock.sendto(self.visca._prepare(command), (self.visca.camera_ip, self.visca.port))
        except OSError as exc:
            print(f"Saved calibration PTZ send failed: {exc}")

    def stop_pan(self):
        self._send(bytes.fromhex("01 00 00 09 00 00 00 00 81 01 06 01 01 01 01 03 FF"))
        self._send(self.visca.stop())

    def _handle_pan_key_press(self, event):
        if self.editing:
            return False
        if event.isAutoRepeat() or self.keyboard_pan_active:
            return event.key() in (Qt.Key.Key_Left, Qt.Key.Key_Right)
        if event.key() == Qt.Key.Key_Left:
            self.keyboard_pan_active = True
            self._send(self.visca.pan_left(speed="06"))
            return True
        if event.key() == Qt.Key.Key_Right:
            self.keyboard_pan_active = True
            self._send(self.visca.pan_right(speed="06"))
            return True
        return False

    def _handle_pan_key_release(self, event):
        if self.editing:
            return False
        if event.isAutoRepeat():
            return event.key() in (Qt.Key.Key_Left, Qt.Key.Key_Right)
        if event.key() in (Qt.Key.Key_Left, Qt.Key.Key_Right):
            if self.keyboard_pan_active:
                self.keyboard_pan_active = False
                self.stop_pan()
            return True
        return False

    def eventFilter(self, watched, event):
        edit_previews = tuple(
            widget for widget in (
                self.preview,
                self.large_preview_label,
            )
            if widget is not None
        )
        if watched in edit_previews and self.editing:
            if event.type() == QEvent.Type.MouseButtonPress:
                return self._edit_mouse_press(event, watched)
            if event.type() == QEvent.Type.MouseMove:
                return self._edit_mouse_move(event, watched)
            if event.type() == QEvent.Type.MouseButtonRelease:
                return self._edit_mouse_release(event, watched)
        keyboard_widgets = tuple(
            widget for widget in (
                getattr(self, "gallery", None),
                getattr(self, "btn_left", None),
                getattr(self, "btn_center", None),
                getattr(self, "btn_right", None),
                getattr(self, "large_preview_label", None),
            )
            if widget is not None
        )
        if watched in keyboard_widgets:
            if event.type() == QEvent.Type.KeyPress:
                if self._handle_edit_key_press(event):
                    return True
                if self._handle_pan_key_press(event):
                    return True
            if event.type() == QEvent.Type.KeyRelease:
                if self.editing and event.key() in (
                    Qt.Key.Key_Left, Qt.Key.Key_Right,
                    Qt.Key.Key_Up, Qt.Key.Key_Down,
                ):
                    return True
                if self._handle_pan_key_release(event):
                    return True
        return super().eventFilter(watched, event)

    def keyPressEvent(self, event):
        if self._handle_edit_key_press(event):
            event.accept()
            return
        if self._handle_pan_key_press(event):
            event.accept()
            return
        super().keyPressEvent(event)

    def keyReleaseEvent(self, event):
        if self.editing and event.key() in (
            Qt.Key.Key_Left, Qt.Key.Key_Right,
            Qt.Key.Key_Up, Qt.Key.Key_Down,
        ):
            event.accept()
            return
        if self._handle_pan_key_release(event):
            event.accept()
            return
        super().keyReleaseEvent(event)

    def query_position(self):
        if self.visca:
            self._send(self.visca.query_pos())

    def _start_receiver(self):
        if self.receiver is not None:
            return
        settings = self.config.get_visca_config()
        self.receiver = ReceiveWorker(int(settings.get("port", 52381)), settings.get("listen_ip", "0.0.0.0"))
        self.receiver.angle_updated.connect(lambda angle: setattr(self, "camera_angle", float(angle)))
        self.receiver.start()

    def _cleanup(self):
        self.stop_live_test()
        self.keyboard_pan_active = False
        self.stop_pan()
        if self.receiver is not None:
            self.receiver.stop()
            self.receiver = None

    def showEvent(self, event):
        super().showEvent(event)
        self.reload_gallery()
        self._start_receiver()

    def hideEvent(self, event):
        self._cleanup()
        super().hideEvent(event)

    def go_back(self):
        self._cleanup()
        self.go_back_callback()

    def open_controls(self):
        self._cleanup()
        self.go_control_callback()
