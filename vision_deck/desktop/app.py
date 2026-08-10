# Vision Deck is distributed under the AGPL-3.0 license.
"""Native macOS operator console for local YOLO26 inference."""

from __future__ import annotations

import sys
import threading
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PySide6.QtCore import QObject, QSettings, QSize, Qt, QThread, Signal, Slot
from PySide6.QtGui import QColor, QFont, QImage, QPixmap
from PySide6.QtMultimedia import QMediaDevices
from PySide6.QtWidgets import (
    QApplication,
    QButtonGroup,
    QComboBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSplitter,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from vision_deck.engine import TASKS, Prediction, VisionEngine, mps_available

if sys.platform == "darwin":
    from AVFoundation import (
        AVAuthorizationStatusAuthorized,
        AVAuthorizationStatusNotDetermined,
        AVCaptureDevice,
        AVMediaTypeVideo,
    )

TASK_ORDER = ("detect", "segment", "semantic", "depth", "classify", "pose", "obb", "track")
TASK_ICONS = {
    "detect": "◎",
    "segment": "◫",
    "semantic": "▦",
    "depth": "◒",
    "classify": "◇",
    "pose": "♙",
    "obb": "▱",
    "track": "↗",
}
SOURCE_INDEX = {"camera": 0, "file": 1, "cctv": 2}


class VisionWorker(QObject):
    """Reads a persistent local or network stream and analyses each latest frame."""

    prediction_ready = Signal(object)
    message = Signal(str)
    failed = Signal(str)
    finished = Signal()

    def __init__(
        self,
        engine: VisionEngine,
        source: str,
        source_value: int | str,
        task: str,
        acceleration: str,
        imgsz: int,
    ) -> None:
        super().__init__()
        self.engine = engine
        self.source = source
        self.source_value = source_value
        self._settings = {"task": task, "acceleration": acceleration, "imgsz": imgsz}
        self._settings_lock = threading.Lock()
        self._stopped = threading.Event()

    def configure(self, task: str, acceleration: str, imgsz: int) -> None:
        """Apply controls to the next frame without reconnecting a video stream."""
        with self._settings_lock:
            self._settings = {"task": task, "acceleration": acceleration, "imgsz": imgsz}

    def stop(self) -> None:
        """Request a clean worker shutdown from the GUI thread."""
        self._stopped.set()

    def _settings_snapshot(self) -> dict[str, Any]:
        with self._settings_lock:
            return dict(self._settings)

    @Slot()
    def run(self) -> None:
        """Run inference directly from the source without an HTTP or browser hop."""
        try:
            if self.source == "file":
                frame = cv2.imread(str(self.source_value))
                if frame is None:
                    raise ValueError("The selected image could not be opened.")
                self._analyse(frame)
                return

            backend = cv2.CAP_AVFOUNDATION if self.source == "camera" and sys.platform == "darwin" else cv2.CAP_ANY
            capture = cv2.VideoCapture(self.source_value, backend)
            capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            if not capture.isOpened():
                label = "camera" if self.source == "camera" else "CCTV stream"
                raise RuntimeError(f"Could not open the {label}.")

            self.message.emit("Live analysis is running locally on this Mac.")
            misses = 0
            while not self._stopped.is_set():
                ok, frame = capture.read()
                if not ok or frame is None:
                    misses += 1
                    if misses > 30:
                        raise RuntimeError("The video source stopped delivering frames.")
                    continue
                misses = 0
                self._analyse(frame)
        except Exception as error:  # User-visible source and model errors should not terminate the GUI.
            self.failed.emit(str(error))
        finally:
            if "capture" in locals():
                capture.release()
            self.finished.emit()

    def _analyse(self, frame: np.ndarray) -> None:
        settings = self._settings_snapshot()
        prediction = self.engine.predict(frame, **settings)
        self.prediction_ready.emit(prediction)


class StatCard(QFrame):
    """Small high-signal metric card used by the inspector column."""

    def __init__(self, title: str, value: str, accent: str = "#63e6be") -> None:
        super().__init__()
        self.setObjectName("statCard")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 12, 14, 12)
        layout.setSpacing(5)
        title_label = QLabel(title.upper())
        title_label.setObjectName("metricTitle")
        self.value_label = QLabel(value)
        self.value_label.setObjectName("metricValue")
        self.value_label.setStyleSheet(f"color: {accent};")
        layout.addWidget(title_label)
        layout.addWidget(self.value_label)

    def set_value(self, value: str, accent: str | None = None) -> None:
        self.value_label.setText(value)
        if accent:
            self.value_label.setStyleSheet(f"color: {accent};")


class VisionDeckWindow(QMainWindow):
    """A focused desktop workflow for local YOLO26 tasks and video inputs."""

    camera_access_resolved = Signal(bool)

    def __init__(self) -> None:
        super().__init__()
        self.engine = VisionEngine()
        self.settings = QSettings("Vision Deck", "YOLO26")
        self.current_task = self.settings.value("task", "detect", str)
        if self.current_task not in TASKS:
            self.current_task = "detect"
        self.current_source = self.settings.value("source", "camera", str)
        if self.current_source not in SOURCE_INDEX:
            self.current_source = "camera"
        self.current_frame: np.ndarray | None = None
        self.worker: VisionWorker | None = None
        self.worker_thread: QThread | None = None
        self.camera_access_resolved.connect(self._resume_after_camera_access)
        self.running = False

        self.setWindowTitle("Vision Deck — YOLO26")
        self.setMinimumSize(QSize(1080, 720))
        self.resize(1480, 900)
        self._build_ui()
        self._refresh_camera_inputs()
        self._apply_source(self.current_source)
        self._select_task(self.current_task)
        self._show_ready_state()

    def _build_ui(self) -> None:
        root = QWidget()
        root.setObjectName("root")
        self.setCentralWidget(root)
        root_layout = QVBoxLayout(root)
        root_layout.setContentsMargins(0, 0, 0, 0)
        root_layout.setSpacing(0)
        root_layout.addWidget(self._build_header())

        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.setObjectName("workspace")
        splitter.setChildrenCollapsible(False)
        splitter.addWidget(self._build_task_rail())
        splitter.addWidget(self._build_center())
        splitter.addWidget(self._build_inspector())
        splitter.setSizes([240, 860, 330])
        splitter.setStretchFactor(1, 1)
        root_layout.addWidget(splitter, 1)

    def _build_header(self) -> QWidget:
        header = QFrame()
        header.setObjectName("header")
        layout = QHBoxLayout(header)
        layout.setContentsMargins(22, 0, 22, 0)
        layout.setSpacing(12)

        brand = QLabel("VISION DECK")
        brand.setObjectName("brand")
        subtitle = QLabel("LOCAL YOLO26 OPERATOR")
        subtitle.setObjectName("brandSubtitle")
        brand_stack = QVBoxLayout()
        brand_stack.setSpacing(0)
        brand_stack.addWidget(brand)
        brand_stack.addWidget(subtitle)
        layout.addLayout(brand_stack)
        layout.addStretch(1)

        self.hardware_badge = QLabel("●  MPS APPLE GPU" if mps_available() else "●  CPU FALLBACK")
        self.hardware_badge.setObjectName("hardwareBadge")
        layout.addWidget(self.hardware_badge)
        self.connection_badge = QLabel("READY")
        self.connection_badge.setObjectName("connectionBadge")
        layout.addWidget(self.connection_badge)
        return header

    def _build_task_rail(self) -> QWidget:
        rail = QFrame()
        rail.setObjectName("taskRail")
        rail.setMinimumWidth(208)
        rail.setMaximumWidth(270)
        layout = QVBoxLayout(rail)
        layout.setContentsMargins(16, 22, 16, 18)
        layout.setSpacing(8)

        overline = QLabel("ANALYSIS MODE")
        overline.setObjectName("overline")
        layout.addWidget(overline)
        helper = QLabel("Choose one model task. Controls apply to the next frame without restarting your source.")
        helper.setObjectName("sidebarHelp")
        helper.setWordWrap(True)
        layout.addWidget(helper)
        layout.addSpacing(12)

        self.task_buttons = QButtonGroup(self)
        self.task_buttons.setExclusive(True)
        for task in TASK_ORDER:
            button = QPushButton(f"{TASK_ICONS[task]}   {TASKS[task]['label']}")
            button.setCheckable(True)
            button.setProperty("task", task)
            button.setObjectName("taskButton")
            button.setCursor(Qt.CursorShape.PointingHandCursor)
            button.clicked.connect(lambda checked, value=task: checked and self._select_task(value))
            self.task_buttons.addButton(button)
            layout.addWidget(button)

        layout.addStretch(1)
        local_card = QFrame()
        local_card.setObjectName("localCard")
        local_layout = QVBoxLayout(local_card)
        local_layout.setContentsMargins(13, 12, 13, 12)
        local_layout.setSpacing(4)
        local_title = QLabel("PRIVATE BY DESIGN")
        local_title.setObjectName("localTitle")
        local_text = QLabel("Frames and model weights remain on this Mac. No cloud inference.")
        local_text.setObjectName("localText")
        local_text.setWordWrap(True)
        local_layout.addWidget(local_title)
        local_layout.addWidget(local_text)
        layout.addWidget(local_card)
        return rail

    def _build_center(self) -> QWidget:
        center = QWidget()
        center.setObjectName("center")
        layout = QVBoxLayout(center)
        layout.setContentsMargins(22, 22, 22, 18)
        layout.setSpacing(15)

        source_header = QHBoxLayout()
        label_stack = QVBoxLayout()
        label_stack.setSpacing(2)
        title = QLabel("SOURCE")
        title.setObjectName("sectionTitle")
        self.source_hint = QLabel("Use your built-in camera, a local image, or a persistent public CCTV stream.")
        self.source_hint.setObjectName("sectionHint")
        label_stack.addWidget(title)
        label_stack.addWidget(self.source_hint)
        source_header.addLayout(label_stack)
        source_header.addStretch(1)

        self.source_buttons = QButtonGroup(self)
        self.source_buttons.setExclusive(True)
        for source, text in (("camera", "Camera"), ("file", "Image file"), ("cctv", "CCTV URL")):
            button = QPushButton(text)
            button.setObjectName("sourceButton")
            button.setCheckable(True)
            button.setCursor(Qt.CursorShape.PointingHandCursor)
            button.clicked.connect(lambda checked, value=source: checked and self._apply_source(value))
            self.source_buttons.addButton(button)
            source_header.addWidget(button)
        layout.addLayout(source_header)
        layout.addWidget(self._build_source_controls())

        self.preview = QLabel()
        self.preview.setObjectName("preview")
        self.preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.preview.setMinimumHeight(370)
        self.preview.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        layout.addWidget(self.preview, 1)

        controls = QFrame()
        controls.setObjectName("controls")
        controls_layout = QHBoxLayout(controls)
        controls_layout.setContentsMargins(16, 13, 16, 13)
        controls_layout.setSpacing(12)

        self.runtime_combo = QComboBox()
        self.runtime_combo.setObjectName("select")
        self.runtime_combo.addItem("MPS · Apple GPU", "mps")
        self.runtime_combo.addItem("CoreML · Neural Engine", "coreml")
        self.runtime_combo.currentIndexChanged.connect(self._on_controls_changed)
        controls_layout.addWidget(self._field("ACCELERATION", self.runtime_combo))

        self.size_combo = QComboBox()
        self.size_combo.setObjectName("select")
        self.size_combo.addItem("Fast · 416 px", 416)
        self.size_combo.addItem("Balanced · 640 px", 640)
        self.size_combo.addItem("Detailed · 960 px", 960)
        self.size_combo.setCurrentIndex(1)
        self.size_combo.currentIndexChanged.connect(self._on_controls_changed)
        controls_layout.addWidget(self._field("QUALITY", self.size_combo))
        controls_layout.addStretch(1)

        self.run_button = QPushButton("Start live analysis")
        self.run_button.setObjectName("primaryButton")
        self.run_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.run_button.clicked.connect(self._toggle_run)
        controls_layout.addWidget(self.run_button)
        layout.addWidget(controls)

        self.status_line = QLabel("Ready. Choose a source, then start local analysis.")
        self.status_line.setObjectName("statusLine")
        self.status_line.setWordWrap(True)
        layout.addWidget(self.status_line)
        return center

    def _build_source_controls(self) -> QWidget:
        self.source_stack = QStackedWidget()
        self.source_stack.setObjectName("sourceStack")

        camera_page = QWidget()
        camera_layout = QHBoxLayout(camera_page)
        camera_layout.setContentsMargins(0, 0, 0, 0)
        camera_layout.setSpacing(10)
        self.camera_combo = QComboBox()
        self.camera_combo.setObjectName("sourceInput")
        camera_layout.addWidget(self._field("CAMERA", self.camera_combo), 1)
        camera_note = QLabel("Allow Vision Deck to use the camera when macOS asks. You can change this later in Privacy & Security.")
        camera_note.setObjectName("fieldNote")
        camera_note.setWordWrap(True)
        camera_note.setMaximumWidth(280)
        camera_layout.addWidget(camera_note)
        self.source_stack.addWidget(camera_page)

        file_page = QWidget()
        file_layout = QHBoxLayout(file_page)
        file_layout.setContentsMargins(0, 0, 0, 0)
        file_layout.setSpacing(10)
        self.file_path = QLineEdit()
        self.file_path.setObjectName("sourceInput")
        self.file_path.setPlaceholderText("Choose a JPEG, PNG, HEIC, or other OpenCV-readable image")
        file_layout.addWidget(self._field("IMAGE", self.file_path), 1)
        browse = QPushButton("Browse…")
        browse.setObjectName("secondaryButton")
        browse.clicked.connect(self._choose_file)
        file_layout.addWidget(browse)
        self.source_stack.addWidget(file_page)

        cctv_page = QWidget()
        cctv_layout = QHBoxLayout(cctv_page)
        cctv_layout.setContentsMargins(0, 0, 0, 0)
        self.cctv_url = QLineEdit(self.settings.value("cctv_url", "", str))
        self.cctv_url.setObjectName("sourceInput")
        self.cctv_url.setPlaceholderText("rtsp://, rtsps://, http:// or https:// public stream")
        self.cctv_url.editingFinished.connect(self._save_cctv_url)
        cctv_layout.addWidget(self._field("STREAM URL", self.cctv_url), 1)
        self.source_stack.addWidget(cctv_page)
        return self.source_stack

    def _build_inspector(self) -> QWidget:
        panel = QFrame()
        panel.setObjectName("inspector")
        panel.setMinimumWidth(268)
        panel.setMaximumWidth(390)
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(18, 22, 18, 18)
        layout.setSpacing(12)

        label = QLabel("SESSION")
        label.setObjectName("overline")
        self.task_heading = QLabel("Detection")
        self.task_heading.setObjectName("inspectorHeading")
        self.runtime_detail = QLabel("Waiting for the first local frame")
        self.runtime_detail.setObjectName("sectionHint")
        self.runtime_detail.setWordWrap(True)
        layout.addWidget(label)
        layout.addWidget(self.task_heading)
        layout.addWidget(self.runtime_detail)
        layout.addSpacing(4)

        metrics = QGridLayout()
        metrics.setSpacing(9)
        self.latency_card = StatCard("Latency", "—")
        self.fps_card = StatCard("Effective FPS", "—", "#8bb7ff")
        self.input_card = StatCard("Input", "Ready", "#f9c96e")
        self.state_card = StatCard("State", "Idle", "#c5b7ff")
        metrics.addWidget(self.latency_card, 0, 0)
        metrics.addWidget(self.fps_card, 0, 1)
        metrics.addWidget(self.input_card, 1, 0)
        metrics.addWidget(self.state_card, 1, 1)
        layout.addLayout(metrics)

        results_label = QLabel("LATEST RESULTS")
        results_label.setObjectName("overline")
        layout.addSpacing(7)
        layout.addWidget(results_label)
        self.results_empty = QLabel("Run an analysis to see the most confident objects and classes here.")
        self.results_empty.setObjectName("emptyResults")
        self.results_empty.setWordWrap(True)
        layout.addWidget(self.results_empty)
        self.results_scroll = QScrollArea()
        self.results_scroll.setObjectName("resultScroll")
        self.results_scroll.setWidgetResizable(True)
        self.results_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.results_content = QWidget()
        self.results_layout = QVBoxLayout(self.results_content)
        self.results_layout.setContentsMargins(0, 0, 0, 0)
        self.results_layout.setSpacing(7)
        self.results_layout.addStretch(1)
        self.results_scroll.setWidget(self.results_content)
        self.results_scroll.hide()
        layout.addWidget(self.results_scroll, 1)

        footer = QLabel(f"Models: {self.engine.weights_dir}")
        footer.setObjectName("footer")
        footer.setWordWrap(True)
        layout.addWidget(footer)
        return panel

    @staticmethod
    def _field(label: str, control: QWidget) -> QWidget:
        container = QWidget()
        layout = QVBoxLayout(container)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(5)
        caption = QLabel(label)
        caption.setObjectName("fieldLabel")
        layout.addWidget(caption)
        layout.addWidget(control)
        return container

    def _show_ready_state(self) -> None:
        self.preview.clear()
        self.preview.setText("LOCAL VISION, READY WHEN YOU ARE\n\nChoose a source and press Start live analysis")

    def _refresh_camera_inputs(self) -> None:
        self.camera_combo.clear()
        for device in QMediaDevices.videoInputs():
            self.camera_combo.addItem(device.description(), device)
        if not self.camera_combo.count():
            self.camera_combo.addItem("No camera detected", None)
            self.camera_combo.setEnabled(False)
            self.status_line.setText("macOS did not report a camera device. Check System Settings, then reopen the app.")

    def _apply_source(self, source: str) -> None:
        if self.running:
            self._stop_worker("Source changed. Ready for a new stream.")
        self.current_source = source
        self.settings.setValue("source", source)
        self.source_stack.setCurrentIndex(SOURCE_INDEX[source])
        button_names = {"camera": "Camera", "file": "Image file", "cctv": "CCTV URL"}
        for button in self.source_buttons.buttons():
            button.setChecked(button.text() == button_names[source])
        self.input_card.set_value({"camera": "Camera", "file": "Image", "cctv": "CCTV"}[source], "#f9c96e")
        if source == "file":
            self.run_button.setText("Analyze image")
        elif source == "cctv":
            self.run_button.setText("Start CCTV analysis")
        else:
            self.run_button.setText("Start live analysis")
        self.status_line.setText("Source selected. Start when you are ready.")

    def _select_task(self, task: str) -> None:
        self.current_task = task
        self.settings.setValue("task", task)
        for button in self.task_buttons.buttons():
            if button.property("task") == task:
                button.setChecked(True)
        self.task_heading.setText(TASKS[task]["label"])
        if task != "detect" and self.runtime_combo.currentData() == "coreml":
            self.runtime_combo.setCurrentIndex(0)
            self.status_line.setText("CoreML is currently exported for Detection only; MPS is selected for this task.")
        self._on_controls_changed()

    def _choose_file(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Choose an image for local analysis",
            str(Path.home()),
            "Images (*.jpg *.jpeg *.png *.bmp *.tif *.tiff *.webp *.heic);;All files (*)",
        )
        if path:
            self.file_path.setText(path)
            self.status_line.setText("Image selected. Press Analyze image to run it locally.")

    def _save_cctv_url(self) -> None:
        self.settings.setValue("cctv_url", self.cctv_url.text().strip())

    def _on_controls_changed(self) -> None:
        if self.current_task != "detect" and self.runtime_combo.currentData() == "coreml":
            self.runtime_combo.setCurrentIndex(0)
            return
        if self.runtime_combo.currentData() == "coreml" and not self.engine.coreml_available:
            self.runtime_combo.setCurrentIndex(0)
            self.status_line.setText("CoreML detection export is not installed; MPS remains available.")
            return
        if self.worker:
            self.worker.configure(self.current_task, str(self.runtime_combo.currentData()), int(self.size_combo.currentData()))
        runtime = "CoreML / Neural Engine" if self.runtime_combo.currentData() == "coreml" else "MPS / Apple GPU"
        self.runtime_detail.setText(f"{runtime} · {self.size_combo.currentData()} px input")

    def _toggle_run(self) -> None:
        if self.running:
            self._stop_worker("Analysis paused. The latest annotated frame is kept on screen.")
            return
        self._start_worker()

    def _start_worker(self) -> None:
        if self.current_source == "camera" and not self._ensure_camera_access():
            return

        source_value: int | str
        if self.current_source == "camera":
            source_value = 0
        elif self.current_source == "file":
            source_value = self.file_path.text().strip()
            if not source_value:
                self._choose_file()
                source_value = self.file_path.text().strip()
                if not source_value:
                    return
        else:
            source_value = self.cctv_url.text().strip()
            if not source_value.startswith(("rtsp://", "rtsps://", "http://", "https://")):
                self.status_line.setText("Enter a public RTSP, RTSPs, HTTP, or HTTPS CCTV URL first.")
                self.status_line.setStyleSheet("color: #ff9a9a;")
                return
            self._save_cctv_url()

        self.status_line.setStyleSheet("")
        self.connection_badge.setText("STARTING")
        self.state_card.set_value("Loading", "#f9c96e")
        self.run_button.setText("Stop analysis")
        self.run_button.setProperty("running", True)
        self.run_button.style().unpolish(self.run_button)
        self.run_button.style().polish(self.run_button)
        self.running = True

        self.worker_thread = QThread(self)
        self.worker = VisionWorker(
            self.engine,
            self.current_source,
            source_value,
            self.current_task,
            str(self.runtime_combo.currentData()),
            int(self.size_combo.currentData()),
        )
        self.worker.moveToThread(self.worker_thread)
        self.worker_thread.started.connect(self.worker.run)
        self.worker.prediction_ready.connect(self._show_prediction)
        self.worker.message.connect(self._show_message)
        self.worker.failed.connect(self._show_error)
        self.worker.finished.connect(self.worker_thread.quit)
        self.worker.finished.connect(self.worker.deleteLater)
        self.worker_thread.finished.connect(self._worker_finished)
        self.worker_thread.start()

    def _ensure_camera_access(self) -> bool:
        """Request native macOS camera access before OpenCV opens the capture device."""
        if sys.platform != "darwin":
            return True
        status = AVCaptureDevice.authorizationStatusForMediaType_(AVMediaTypeVideo)
        if status == AVAuthorizationStatusAuthorized:
            return True
        if status == AVAuthorizationStatusNotDetermined:
            self.status_line.setText("Requesting macOS camera access…")
            AVCaptureDevice.requestAccessForMediaType_completionHandler_(
                AVMediaTypeVideo, lambda granted: self.camera_access_resolved.emit(bool(granted))
            )
            return False
        self._show_camera_access_error()
        return False

    @Slot(bool)
    def _resume_after_camera_access(self, granted: bool) -> None:
        """Continue only after macOS has resolved the user-facing permission prompt."""
        if granted:
            self._start_worker()
        else:
            self._show_camera_access_error()

    def _show_camera_access_error(self) -> None:
        """Keep the permission failure actionable without attempting to open the device."""
        self.status_line.setText("Camera access is off. Enable Vision Deck in System Settings → Privacy & Security → Camera.")
        self.status_line.setStyleSheet("color: #ff9a9a;")
        self.connection_badge.setText("CHECK INPUT")
        self.state_card.set_value("Stopped", "#ff9a9a")

    def _stop_worker(self, message: str) -> None:
        if self.worker:
            self.worker.stop()
        self.running = False
        self.connection_badge.setText("READY")
        self.state_card.set_value("Idle", "#c5b7ff")
        self.run_button.setProperty("running", False)
        self.run_button.style().unpolish(self.run_button)
        self.run_button.style().polish(self.run_button)
        if self.current_source == "file":
            self.run_button.setText("Analyze image")
        elif self.current_source == "cctv":
            self.run_button.setText("Start CCTV analysis")
        else:
            self.run_button.setText("Start live analysis")
        self.status_line.setText(message)

    @Slot(object)
    def _show_prediction(self, prediction: Prediction) -> None:
        self.current_frame = prediction.frame
        self._render_current_frame()
        latency = prediction.latency_ms
        self.latency_card.set_value(f"{latency:.0f} ms")
        self.fps_card.set_value(f"{1000 / max(latency, 1):.1f}")
        self.state_card.set_value("Live" if self.current_source != "file" else "Complete", "#63e6be")
        self.runtime_detail.setText(f"{prediction.runtime} · {self.size_combo.currentData()} px input")
        self.connection_badge.setText("LIVE" if self.current_source != "file" else "READY")
        self.status_line.setText("Inference runs directly in this desktop app — no browser or HTTP hop.")
        self._show_results(prediction.results)

    @Slot(str)
    def _show_message(self, message: str) -> None:
        self.status_line.setText(message)

    @Slot(str)
    def _show_error(self, message: str) -> None:
        self.status_line.setText(message)
        self.status_line.setStyleSheet("color: #ff9a9a;")
        self.connection_badge.setText("CHECK INPUT")
        self.state_card.set_value("Stopped", "#ff9a9a")

    @Slot()
    def _worker_finished(self) -> None:
        self.worker = None
        if self.worker_thread:
            self.worker_thread.deleteLater()
        self.worker_thread = None
        was_file = self.current_source == "file"
        self.running = False
        self.run_button.setProperty("running", False)
        self.run_button.style().unpolish(self.run_button)
        self.run_button.style().polish(self.run_button)
        if was_file:
            self.run_button.setText("Analyze image")
            self.connection_badge.setText("READY")
        elif self.connection_badge.text() != "CHECK INPUT":
            self.connection_badge.setText("READY")
            self.run_button.setText("Start CCTV analysis" if self.current_source == "cctv" else "Start live analysis")

    def _show_results(self, results: list[dict[str, Any]]) -> None:
        while self.results_layout.count():
            item = self.results_layout.takeAt(0)
            if item.widget():
                item.widget().deleteLater()
        for result in results:
            row = QFrame()
            row.setObjectName("resultRow")
            row_layout = QHBoxLayout(row)
            row_layout.setContentsMargins(11, 9, 11, 9)
            name = QLabel(str(result["label"]))
            name.setObjectName("resultName")
            confidence = QLabel(f"{float(result['confidence']) * 100:.0f}%")
            confidence.setObjectName("resultConfidence")
            row_layout.addWidget(name)
            row_layout.addStretch(1)
            row_layout.addWidget(confidence)
            self.results_layout.addWidget(row)
        self.results_layout.addStretch(1)
        self.results_empty.hide()
        self.results_scroll.show()

    def _render_current_frame(self) -> None:
        if self.current_frame is None or self.current_frame.size == 0:
            return
        rgb = cv2.cvtColor(self.current_frame, cv2.COLOR_BGR2RGB)
        height, width, channels = rgb.shape
        image = QImage(rgb.data, width, height, channels * width, QImage.Format.Format_RGB888).copy()
        pixmap = QPixmap.fromImage(image)
        available = self.preview.contentsRect().size() - QSize(28, 28)
        self.preview.setPixmap(pixmap.scaled(available, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation))

    def resizeEvent(self, event: Any) -> None:
        super().resizeEvent(event)
        self._render_current_frame()

    def closeEvent(self, event: Any) -> None:
        self._stop_worker("Closing Vision Deck.")
        if self.worker_thread and self.worker_thread.isRunning():
            self.worker_thread.quit()
            self.worker_thread.wait(1800)
        event.accept()


def apply_theme(app: QApplication) -> None:
    """Apply a restrained dark visual system designed for prolonged monitoring."""
    app.setFont(QFont("SF Pro Display", 13))
    app.setStyleSheet(
        """
        * { font-family: 'SF Pro Display', 'Helvetica Neue', sans-serif; }
        QMainWindow, QWidget#root { background: #071014; color: #ebf3f0; }
        QFrame#header { min-height: 66px; max-height: 66px; background: #0a1519; border-bottom: 1px solid #193137; }
        QLabel#brand { color: #f3fbf7; font-size: 17px; font-weight: 800; letter-spacing: 2px; }
        QLabel#brandSubtitle, QLabel#overline, QLabel#fieldLabel, QLabel#metricTitle { color: #789198; font-size: 10px; font-weight: 700; letter-spacing: 1.2px; }
        QLabel#hardwareBadge, QLabel#connectionBadge { background: #102329; color: #73e7be; border: 1px solid #24464a; border-radius: 12px; padding: 6px 10px; font-size: 10px; font-weight: 800; letter-spacing: .8px; }
        QLabel#connectionBadge { color: #b8c9ca; }
        QSplitter::handle { background: #14282e; width: 1px; }
        QFrame#taskRail { background: #0a1519; border-right: 1px solid #173036; }
        QFrame#inspector { background: #0a1519; border-left: 1px solid #173036; }
        QLabel#sidebarHelp, QLabel#sectionHint, QLabel#fieldNote, QLabel#footer { color: #92a8ad; font-size: 11px; line-height: 1.35em; }
        QLabel#sectionTitle { color: #eff8f4; font-size: 15px; font-weight: 750; letter-spacing: .8px; }
        QLabel#inspectorHeading { color: #eff8f4; font-size: 22px; font-weight: 750; }
        QPushButton#taskButton { color: #bdd0d2; background: transparent; border: 1px solid transparent; border-radius: 9px; min-height: 35px; padding: 0 11px; text-align: left; font-size: 12px; }
        QPushButton#taskButton:hover { background: #102329; color: #ecfaf3; }
        QPushButton#taskButton:checked { background: #173339; border-color: #2e6e68; color: #79ebc0; font-weight: 700; }
        QFrame#localCard { background: #0f2024; border: 1px solid #1d3b41; border-radius: 10px; }
        QLabel#localTitle { color: #7cebc2; font-size: 10px; font-weight: 800; letter-spacing: 1px; }
        QLabel#localText { color: #a6babc; font-size: 11px; line-height: 1.3em; }
        QPushButton#sourceButton { background: #101e22; color: #a9bfc0; border: 1px solid #244149; border-radius: 8px; min-height: 31px; padding: 0 11px; font-size: 11px; }
        QPushButton#sourceButton:hover, QPushButton#sourceButton:checked { background: #1b3b3f; border-color: #55b899; color: #ecfff5; font-weight: 700; }
        QComboBox#sourceInput, QLineEdit#sourceInput, QComboBox#select { background: #0d1b20; color: #eaf5f1; border: 1px solid #254048; border-radius: 8px; min-height: 34px; padding: 0 10px; font-size: 12px; }
        QLineEdit#sourceInput:focus, QComboBox#select:focus { border-color: #53c99f; }
        QComboBox::drop-down { border: 0; width: 24px; }
        QComboBox QAbstractItemView { background: #122329; color: #eaf5f1; border: 1px solid #2b5158; selection-background-color: #255248; }
        QFrame#preview { background: #050b0e; border: 1px solid #1e3c43; border-radius: 13px; }
        QLabel#preview { color: #71868a; font-size: 13px; font-weight: 650; letter-spacing: .8px; }
        QFrame#controls { background: #0c1a1e; border: 1px solid #1b353b; border-radius: 11px; }
        QPushButton#primaryButton { background: #72e6ba; color: #092018; border: 0; border-radius: 8px; min-height: 38px; padding: 0 17px; font-size: 12px; font-weight: 800; }
        QPushButton#primaryButton:hover { background: #9bf2d0; }
        QPushButton#primaryButton[running='true'] { background: #f3ae77; color: #30180c; }
        QPushButton#secondaryButton { background: #183137; color: #dff3ed; border: 1px solid #37636b; border-radius: 8px; min-height: 34px; padding: 0 13px; font-size: 12px; font-weight: 650; }
        QPushButton#secondaryButton:hover { background: #24464c; }
        QLabel#statusLine { color: #9bb0b2; font-size: 11px; padding: 0 3px; }
        QFrame#statCard { background: #0f2024; border: 1px solid #1c3b42; border-radius: 9px; }
        QLabel#metricValue { font-size: 18px; font-weight: 750; }
        QLabel#emptyResults { color: #80979b; background: #0d1b20; border: 1px dashed #244249; border-radius: 9px; padding: 14px; font-size: 11px; }
        QScrollArea#resultScroll { background: transparent; border: 0; }
        QScrollArea#resultScroll QWidget { background: transparent; }
        QFrame#resultRow { background: #102127; border: 1px solid #1f4047; border-radius: 8px; }
        QLabel#resultName { color: #dcefeb; font-size: 12px; font-weight: 650; }
        QLabel#resultConfidence { color: #7debc2; font-size: 12px; font-weight: 800; }
        """
    )


def main() -> int:
    """Launch Vision Deck as a native macOS application."""
    app = QApplication(sys.argv)
    app.setApplicationName("Vision Deck")
    app.setOrganizationName("Vision Deck")
    apply_theme(app)
    window = VisionDeckWindow()
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
