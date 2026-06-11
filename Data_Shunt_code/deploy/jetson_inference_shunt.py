#!/usr/bin/env python3
from __future__ import annotations

import argparse
import base64
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import time
from typing import Iterable, List, Optional

import cv2
import numpy as np


COCO_CLASSES = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train",
    "truck", "boat", "traffic light", "fire hydrant", "stop sign",
    "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep",
    "cow", "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella",
    "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard",
    "sports ball", "kite", "baseball bat", "baseball glove", "skateboard",
    "surfboard", "tennis racket", "bottle", "wine glass", "cup", "fork",
    "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair",
    "couch", "potted plant", "bed", "dining table", "toilet", "tv",
    "laptop", "mouse", "remote", "keyboard", "cell phone", "microwave",
    "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase",
    "scissors", "teddy bear", "hair drier", "toothbrush",
]


@dataclass
class DetectionResult:
    label: str
    class_id: int
    confidence: float
    left: float
    top: float
    right: float
    bottom: float
    width: float
    height: float
    center_x: float
    center_y: float
    source: str


@dataclass
class ShuntResult:
    decision_type: str
    latency_ms: float
    detection: Optional[DetectionResult]
    detections1: List[DetectionResult]
    detections2: List[DetectionResult]
    stage1_report: dict
    stage2_report: dict
    consistent: bool
    stage: str
    used_cloud_model: bool = False
    cloud_pending: bool = False
    cloud_url: Optional[str] = None
    fallback_sequential: bool = True

    def to_dict(self) -> dict:
        return {
            "decision_type": self.decision_type,
            "stage": self.stage,
            "latency_ms": self.latency_ms,
            "detection": asdict(self.detection) if self.detection else None,
            "stage1_report": self.stage1_report,
            "stage2_report": self.stage2_report,
            "detections1": [asdict(item) for item in self.detections1],
            "detections2": [asdict(item) for item in self.detections2],
            "consistent": self.consistent,
            "used_cloud_model": self.used_cloud_model,
            "cloud_pending": self.cloud_pending,
            "cloud_url": self.cloud_url,
            "fallback_sequential": self.fallback_sequential,
        }


class JetsonDataShuntInfer:
    """Two-stage edge Data-Shunt wrapper with a reserved cloud fallback."""

    def __init__(
        self,
        model_path: str = "/home/nvidia/data-shunt/models/yolov8n_fp16.engine",
        model2_path: str = "/home/nvidia/data-shunt/models/yolov8n_2_fp16.engine",
        threshold: float = 0.50,
        stage2_threshold: Optional[float] = None,
        candidate_threshold: float = 0.001,
        top_k: int = 5,
        cloud_url: Optional[str] = None,
        cloud_timeout: float = 10.0,
        class_labels: Optional[Iterable[str]] = None,
    ):
        from ultralytics import YOLO

        self.model_path = model_path
        self.model2_path = model2_path
        self.threshold = threshold
        self.stage2_threshold = threshold if stage2_threshold is None else stage2_threshold
        self.candidate_threshold = candidate_threshold
        self.top_k = top_k
        self.cloud_url = cloud_url
        self.cloud_timeout = cloud_timeout
        self.labels = list(class_labels) if class_labels else COCO_CLASSES
        self.yolo1 = YOLO(model_path, task="detect")
        self.yolo2 = YOLO(model2_path, task="detect")
        self._load_model_labels(self.yolo1)

    def predict_cv2(
        self,
        bgr_image: np.ndarray,
        top_k: Optional[int] = None,
        consistency_threshold: Optional[float] = None,
        bbox_iou_threshold: Optional[float] = None,
    ) -> dict:
        result = self.predict_result(
            bgr_image,
            top_k=top_k,
        )
        predictions = []
        if result.detection is not None:
            predictions.append(
                {
                    "label": result.detection.label,
                    "class_id": result.detection.class_id,
                    "probability": result.detection.confidence,
                    "source": result.detection.source,
                }
            )
        return {
            **result.to_dict(),
            "used_large_model": result.used_cloud_model,
            "large_model_location": "cloud" if result.used_cloud_model else "none",
            "predictions": predictions,
        }

    def predict_result(
        self,
        bgr_image: np.ndarray,
        top_k: Optional[int] = None,
        consistency_threshold: Optional[float] = None,
        bbox_iou_threshold: Optional[float] = None,
    ) -> ShuntResult:
        start = time.time()
        top_k = top_k or self.top_k

        detections1 = self._detect_once(
            self.yolo1,
            bgr_image,
            source="model_1",
            conf=self.candidate_threshold,
        )[:top_k]
        best1 = self._best(detections1)
        stage1_report = self._stage_report("model_1", best1, self.threshold)
        if best1 is not None and best1.confidence >= self.threshold:
            return self._format_result(
                start,
                "STAGE1_LOCAL",
                "STAGE1_LOCAL",
                best1,
                detections1,
                [],
                stage1_report,
                self._not_run_report("model_2", self.stage2_threshold),
                consistent=True,
            )

        detections2 = self._detect_once(
            self.yolo2,
            bgr_image,
            source="model_2",
            conf=self.candidate_threshold,
        )[:top_k]
        best2 = self._best(detections2)
        stage2_report = self._stage_report("model_2", best2, self.stage2_threshold)
        if best2 is not None and best2.confidence >= self.stage2_threshold:
            return self._format_result(
                start,
                "STAGE2_LOCAL",
                "STAGE2_LOCAL",
                best2,
                detections1,
                detections2,
                stage1_report,
                stage2_report,
                consistent=True,
            )

        cloud_detection = self._predict_cloud_placeholder(bgr_image, detections1, detections2)
        if cloud_detection is not None:
            return self._format_result(
                start,
                "CLOUD",
                "CLOUD",
                cloud_detection,
                detections1,
                detections2,
                stage1_report,
                stage2_report,
                consistent=True,
                used_cloud_model=True,
            )

        return self._format_result(
            start,
            "CLOUD_PENDING",
            "CLOUD_PENDING",
            best2 or best1,
            detections1,
            detections2,
            stage1_report,
            stage2_report,
            consistent=False,
            cloud_pending=True,
        )

    def _format_result(
        self,
        start: float,
        decision_type: str,
        stage: str,
        detection: Optional[DetectionResult],
        detections1: List[DetectionResult],
        detections2: List[DetectionResult],
        stage1_report: dict,
        stage2_report: dict,
        consistent: bool,
        used_cloud_model: bool = False,
        cloud_pending: bool = False,
    ) -> ShuntResult:
        return ShuntResult(
            decision_type=decision_type,
            latency_ms=round((time.time() - start) * 1000.0, 3),
            detection=detection,
            detections1=detections1,
            detections2=detections2,
            stage1_report=stage1_report,
            stage2_report=stage2_report,
            consistent=consistent,
            stage=stage,
            used_cloud_model=used_cloud_model,
            cloud_pending=cloud_pending,
            cloud_url=self.cloud_url,
        )

    def predict_cuda(
        self,
        cuda_image,
        width: int,
        height: int,
        top_k: Optional[int] = None,
        consistency_threshold: Optional[float] = None,
        bbox_iou_threshold: Optional[float] = None,
    ) -> ShuntResult:
        import jetson_utils

        np_rgba = jetson_utils.cudaToNumpy(cuda_image)
        bgr_image = cv2.cvtColor(np_rgba, cv2.COLOR_RGBA2BGR)
        return self.predict_result(
            bgr_image,
            top_k=top_k,
            consistency_threshold=consistency_threshold,
            bbox_iou_threshold=bbox_iou_threshold,
        )

    def annotate(self, bgr_image: np.ndarray, result: ShuntResult) -> np.ndarray:
        image = bgr_image.copy()
        color = (0, 200, 0) if result.consistent else (0, 0, 255)

        if result.detection is not None:
            det = result.detection
            pt1 = (int(det.left), int(det.top))
            pt2 = (int(det.right), int(det.bottom))
            cv2.rectangle(image, pt1, pt2, color, 2)
            cv2.putText(
                image,
                f"{det.label} {det.confidence:.2f}",
                (max(0, pt1[0]), max(25, pt1[1] - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                color,
                2,
            )

        cv2.putText(
            image,
            f"{result.decision_type} {result.latency_ms:.1f}ms",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            color,
            2,
        )
        return image

    def _load_model_labels(self, model):
        names = getattr(model, "names", None)
        if isinstance(names, dict):
            self.labels = [names[index] for index in sorted(names)]
        elif isinstance(names, list):
            self.labels = names

    def _detect_once(
        self,
        model,
        bgr_image: np.ndarray,
        source: str,
        conf: float,
    ) -> List[DetectionResult]:
        results = model.predict(source=bgr_image, conf=conf, verbose=False)
        if not results:
            return []

        boxes = getattr(results[0], "boxes", None)
        if boxes is None or len(boxes) == 0:
            return []

        xyxy = boxes.xyxy.detach().cpu().numpy()
        confs = boxes.conf.detach().cpu().numpy()
        classes = boxes.cls.detach().cpu().numpy()

        converted = []
        for box, confidence, class_id_value in zip(xyxy, confs, classes):
            class_id = int(class_id_value)
            left, top, right, bottom = [float(item) for item in box]
            converted.append(
                DetectionResult(
                    label=self._label(class_id),
                    class_id=class_id,
                    confidence=float(confidence),
                    left=left,
                    top=top,
                    right=right,
                    bottom=bottom,
                    width=max(0.0, right - left),
                    height=max(0.0, bottom - top),
                    center_x=(left + right) / 2.0,
                    center_y=(top + bottom) / 2.0,
                    source=source,
                )
            )
        converted.sort(key=lambda item: item.confidence, reverse=True)
        return converted

    @staticmethod
    def _best(detections: List[DetectionResult]) -> Optional[DetectionResult]:
        if not detections:
            return None
        return max(detections, key=lambda item: item.confidence)

    @staticmethod
    def _stage_report(
        model_name: str,
        best: Optional[DetectionResult],
        threshold: float,
    ) -> dict:
        confidence = best.confidence if best is not None else 0.0
        passed = best is not None and confidence >= threshold
        if best is None:
            reason = "NO_DETECTION"
        elif passed:
            reason = "PASS"
        else:
            reason = "LOW_CONFIDENCE"
        return {
            "model": model_name,
            "threshold": threshold,
            "best_confidence": confidence,
            "passed": passed,
            "reason": reason,
            "best_label": best.label if best else None,
            "best_class_id": best.class_id if best else None,
        }

    @staticmethod
    def _not_run_report(model_name: str, threshold: float) -> dict:
        return {
            "model": model_name,
            "threshold": threshold,
            "best_confidence": None,
            "passed": None,
            "reason": "NOT_RUN_STAGE1_PASSED",
            "best_label": None,
            "best_class_id": None,
        }

    def _predict_cloud_placeholder(
        self,
        bgr_image: np.ndarray,
        detections1: List[DetectionResult],
        detections2: List[DetectionResult],
    ) -> Optional[DetectionResult]:
        if not self.cloud_url:
            return None

        import requests

        ok, buffer = cv2.imencode(".jpg", bgr_image)
        if not ok:
            raise RuntimeError("failed to encode image for cloud request")

        payload = {
            "image_base64": base64.b64encode(buffer.tobytes()).decode("ascii"),
            "stage1_detections": [asdict(item) for item in detections1],
            "stage2_detections": [asdict(item) for item in detections2],
        }
        response = requests.post(self.cloud_url, json=payload, timeout=self.cloud_timeout)
        response.raise_for_status()
        data = response.json()
        item = data.get("detection")
        if not item:
            return None

        return DetectionResult(
            label=str(item.get("label", item.get("class_id", "cloud"))),
            class_id=int(item.get("class_id", -1)),
            confidence=float(item.get("confidence", item.get("probability", 0.0))),
            left=float(item.get("left", 0.0)),
            top=float(item.get("top", 0.0)),
            right=float(item.get("right", 0.0)),
            bottom=float(item.get("bottom", 0.0)),
            width=float(item.get("width", 0.0)),
            height=float(item.get("height", 0.0)),
            center_x=float(item.get("center_x", 0.0)),
            center_y=float(item.get("center_y", 0.0)),
            source="cloud",
        )

    def _label(self, class_id: int) -> str:
        if 0 <= class_id < len(self.labels):
            return self.labels[class_id]
        return str(class_id)

    @staticmethod
    def _decide(
        detections1: List[DetectionResult],
        detections2: List[DetectionResult],
        consistency_threshold: float,
        bbox_iou_threshold: float,
    ) -> Tuple[Optional[DetectionResult], str]:
        det1 = detections1[0] if detections1 else None
        det2 = detections2[0] if detections2 else None

        if det1 is None and det2 is None:
            return None, "CONSISTENT"
        if det1 is None or det2 is None:
            return max((item for item in (det1, det2) if item), key=lambda item: item.confidence), "INCONSISTENT"
        if det1.class_id != det2.class_id:
            return max((det1, det2), key=lambda item: item.confidence), "INCONSISTENT"

        confidence_gap = abs(det1.confidence - det2.confidence)
        bbox_iou = JetsonDataShuntInfer._bbox_iou(det1, det2)
        if confidence_gap <= (1.0 - consistency_threshold) and bbox_iou >= bbox_iou_threshold:
            return det1, "CONSISTENT"
        return max((det1, det2), key=lambda item: item.confidence), "INCONSISTENT"

    @staticmethod
    def _bbox_iou(first: DetectionResult, second: DetectionResult) -> float:
        left = max(first.left, second.left)
        top = max(first.top, second.top)
        right = min(first.right, second.right)
        bottom = min(first.bottom, second.bottom)

        inter_width = max(0.0, right - left)
        inter_height = max(0.0, bottom - top)
        intersection = inter_width * inter_height
        first_area = max(0.0, first.right - first.left) * max(0.0, first.bottom - first.top)
        second_area = max(0.0, second.right - second.left) * max(0.0, second.bottom - second.top)
        union = first_area + second_area - intersection
        if union <= 0.0:
            return 0.0
        return intersection / union


def control_car(detection: Optional[DetectionResult], decision_type: str):
    if decision_type != "CONSISTENT":
        print("INCONSISTENT sample detected: stop or slow down")
        return
    if detection is None:
        print("No obstacle detected: keep moving")
        return
    if detection.label == "person":
        print("Person detected: slow down")
    elif detection.label in {"car", "bus", "truck", "bicycle", "motorcycle"}:
        print("Vehicle detected: keep distance")
    else:
        print(f"{detection.label} detected: continue with caution")


def _camera_loop(args):
    _prepare_output_paths(args)
    show_windows = args.output.lower() not in {"none", "null", "off"}

    if args.camera_test:
        _camera_test_loop(args, show_windows)
        return

    if args.once:
        print("Data Shunt YOLOv8 TensorRT single-capture mode")
        print(f"camera={args.input}")
        if args.repeat:
            _repeat_capture_loop(args, show_windows)
            return

        camera = _open_cv_camera(args)
        try:
            bgr_image = _capture_one_frame(camera, args, show_windows)
        finally:
            camera.release()
            if show_windows:
                cv2.destroyAllWindows()

        print("Camera released. Loading YOLO model for inference...")
        infer = JetsonDataShuntInfer(
            model_path=args.model1,
            model2_path=args.model2,
            threshold=args.threshold,
            stage2_threshold=args.stage2_threshold,
            candidate_threshold=args.candidate_threshold,
            top_k=args.top_k,
            cloud_url=args.cloud_url or None,
            cloud_timeout=args.cloud_timeout,
        )
        print(f"model1={args.model1}, model2={args.model2}, threshold={args.threshold}")
        result = infer.predict_result(bgr_image)
        _handle_result_frame(infer, bgr_image, result, args, show_windows)
        return

    infer = JetsonDataShuntInfer(
        model_path=args.model1,
        model2_path=args.model2,
        threshold=args.threshold,
        top_k=args.top_k,
        stage2_threshold=args.stage2_threshold,
        candidate_threshold=args.candidate_threshold,
        cloud_url=args.cloud_url or None,
        cloud_timeout=args.cloud_timeout,
    )
    camera = _open_cv_camera(args)

    print("Data Shunt YOLOv8 TensorRT system started")
    print(f"model1={args.model1}, model2={args.model2}, threshold={args.threshold}")
    print(f"camera={args.input}")

    try:
        if args.once:
            bgr_image = _capture_one_frame(camera, args, show_windows)
            result = infer.predict_result(bgr_image)
            _handle_result_frame(infer, bgr_image, result, args, show_windows)
            return

        while True:
            ok, bgr_image = camera.read()
            if not ok or bgr_image is None:
                print("Warning: failed to read frame from camera")
                continue
            result = infer.predict_result(bgr_image)
            should_quit = _handle_result_frame(infer, bgr_image, result, args, show_windows)
            if should_quit:
                break
    finally:
        camera.release()
        if show_windows:
            cv2.destroyAllWindows()


def _repeat_capture_loop(args, show_windows: bool):
    capture_count = 0
    while True:
        camera = _open_cv_camera(args)
        try:
            bgr_image = _capture_one_frame(camera, args, show_windows)
        except RuntimeError as exc:
            camera.release()
            if show_windows:
                cv2.destroyAllWindows()
            if "cancelled by user" in str(exc):
                print("Capture loop stopped.")
                return
            raise
        finally:
            camera.release()

        if show_windows:
            cv2.destroyAllWindows()

        print("Camera released. Loading YOLO model for inference...")
        infer = JetsonDataShuntInfer(
            model_path=args.model1,
            model2_path=args.model2,
            threshold=args.threshold,
            top_k=args.top_k,
            stage2_threshold=args.stage2_threshold,
            candidate_threshold=args.candidate_threshold,
            cloud_url=args.cloud_url or None,
            cloud_timeout=args.cloud_timeout,
        )

        _prepare_output_paths(args, reset=True)
        result = infer.predict_result(bgr_image)
        _handle_result_frame(infer, bgr_image, result, args, show_windows)
        capture_count += 1
        print(f"Completed capture #{capture_count}. Press Q/Esc in preview to stop.")


def _camera_test_loop(args, show_windows: bool):
    print("Camera test mode: YOLO will not be loaded.")
    print(f"camera={args.input}")
    camera = _open_cv_camera(args)
    frames = 0
    try:
        while True:
            ok, frame = camera.read()
            if not ok or frame is None:
                print("Warning: failed to read frame from camera")
                frames += 1
                if frames >= args.max_capture_failures:
                    raise RuntimeError("camera opened but no frames were received")
                continue
            frames = 0

            if show_windows:
                cv2.imshow("CSI Camera Test", frame)
                key_code = cv2.waitKey(10) & 0xFF
                if key_code in (27, ord("q")):
                    break
            else:
                print(f"Captured frame: {frame.shape[1]}x{frame.shape[0]}")
                break
    finally:
        camera.release()
        if show_windows:
            cv2.destroyAllWindows()


def _handle_result_frame(
    infer: JetsonDataShuntInfer,
    bgr_image: np.ndarray,
    result: ShuntResult,
    args,
    show_windows: bool,
) -> bool:
    if args.control:
        control_car(result.detection, result.decision_type)
    if args.print_json:
        print(json.dumps(result.to_dict(), ensure_ascii=False))

    annotated_bgr = infer.annotate(bgr_image, result)
    if args.save_frame:
        cv2.imwrite(args.save_frame, bgr_image)
    if args.save_annotated:
        cv2.imwrite(args.save_annotated, annotated_bgr)
    if args.save_json:
        with open(args.save_json, "w", encoding="utf-8") as handle:
            json.dump(result.to_dict(), handle, ensure_ascii=False, indent=2)

    if show_windows:
        cv2.imshow("Data Shunt Capture Result", annotated_bgr)
        if args.once:
            print("Result window is open. Press any key in the image window to exit.")
            cv2.waitKey(0)
        else:
            key_code = cv2.waitKey(1) & 0xFF
            if key_code in (27, ord("q")):
                return True
    return False


def _prepare_output_paths(args, reset: bool = False):
    if not args.auto_save:
        return

    if reset:
        args.save_frame = ""
        args.save_annotated = ""
        args.save_json = ""

    script_dir = Path(__file__).resolve().parent
    picture_dir = Path(args.picture_dir) if args.picture_dir else script_dir / "picture"
    output_dir = Path(args.output_dir) if args.output_dir else script_dir / "output"
    picture_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    timestamp = time.strftime("%Y%m%d_%H%M%S")
    millis = int((time.time() % 1.0) * 1000)
    stem = f"{timestamp}_{millis:03d}"

    if not args.save_frame:
        args.save_frame = str(picture_dir / f"{stem}_capture.jpg")
    if not args.save_annotated:
        args.save_annotated = str(output_dir / f"{stem}_result.jpg")
    if not args.save_json:
        args.save_json = str(output_dir / f"{stem}_result.json")


def _capture_one_frame(camera, args, show_windows: bool) -> np.ndarray:
    for _ in range(args.warmup_frames):
        camera.read()

    if args.preview and show_windows:
        print("Camera preview is open. Press Enter/Space/C to capture, or Q/Esc to quit.")
        failed_reads = 0
        while True:
            ok, frame = camera.read()
            if not ok or frame is None:
                failed_reads += 1
                if failed_reads >= args.max_capture_failures:
                    raise RuntimeError(
                        "camera opened but no frames were received; check CSI pipeline, "
                        "nvargus-daemon, or camera mode"
                    )
                continue
            failed_reads = 0
            cv2.imshow("CSI Camera Preview", frame)
            key_code = cv2.waitKey(10) & 0xFF
            if key_code in (10, 13, 32, ord("c")):
                return frame
            if key_code in (27, ord("q")):
                raise RuntimeError("capture cancelled by user")

    if args.wait_enter:
        input("Press Enter to capture one frame and run inference...")

    ok, frame = camera.read()
    if not ok or frame is None:
        raise RuntimeError("failed to capture a frame from camera")
    return frame


def _open_cv_camera(args):
    if args.camera_pipeline:
        pipeline = args.camera_pipeline
        print(pipeline)
        camera = cv2.VideoCapture(pipeline, cv2.CAP_GSTREAMER)
    elif args.input.startswith("csi://"):
        sensor_id = int(args.input.replace("csi://", "") or "0")
        pipeline = gstreamer_pipeline(
            sensor_id=sensor_id,
            capture_width=args.capture_width,
            capture_height=args.capture_height,
            display_width=args.display_width,
            display_height=args.display_height,
            framerate=args.camera_fps,
            flip_method=args.camera_flip,
        )
        print(pipeline)
        camera = cv2.VideoCapture(pipeline, cv2.CAP_GSTREAMER)
    else:
        camera = cv2.VideoCapture(args.input)

    if not camera.isOpened():
        raise RuntimeError(f"unable to open camera: {args.input}")
    return camera


def gstreamer_pipeline(
    sensor_id: int = 0,
    capture_width: int = 1920,
    capture_height: int = 1080,
    display_width: int = 960,
    display_height: int = 540,
    framerate: int = 30,
    flip_method: int = 0,
) -> str:
    return (
        "nvarguscamerasrc sensor-id=%d ! "
        "video/x-raw(memory:NVMM), width=(int)%d, height=(int)%d, framerate=(fraction)%d/1 ! "
        "nvvidconv flip-method=%d ! "
        "video/x-raw, width=(int)%d, height=(int)%d, format=(string)BGRx ! "
        "videoconvert ! "
        "video/x-raw, format=(string)BGR ! appsink"
        % (
            sensor_id,
            capture_width,
            capture_height,
            framerate,
            flip_method,
            display_width,
            display_height,
        )
    )


def _parse_args():
    parser = argparse.ArgumentParser(
        description="Run two-stage edge Data Shunt with YOLOv8 on Jetson."
    )
    parser.add_argument("--model", default="")
    parser.add_argument("--model1", default="/home/nvidia/data-shunt/models/yolov8n_fp16.engine")
    parser.add_argument("--model2", default="/home/nvidia/data-shunt/models/yolov8n_2_fp16.engine")
    parser.add_argument("--threshold", type=float, default=0.50)
    parser.add_argument("--stage2-threshold", type=float, default=None)
    parser.add_argument("--candidate-threshold", type=float, default=0.001)
    parser.add_argument("--cloud-url", default="")
    parser.add_argument("--cloud-timeout", type=float, default=10.0)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--input", default="csi://0")
    parser.add_argument("--output", default="display://0")
    parser.add_argument("--capture-width", type=int, default=1920)
    parser.add_argument("--capture-height", type=int, default=1080)
    parser.add_argument("--display-width", type=int, default=960)
    parser.add_argument("--display-height", type=int, default=540)
    parser.add_argument("--camera-fps", type=int, default=30)
    parser.add_argument("--camera-flip", type=int, default=0)
    parser.add_argument("--camera-pipeline", default="")
    parser.add_argument("--print-json", action="store_true")
    parser.add_argument("--control", action="store_true")
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--repeat", action="store_true")
    parser.add_argument("--wait-enter", action="store_true")
    parser.add_argument("--preview", action="store_true")
    parser.add_argument("--camera-test", action="store_true")
    parser.add_argument("--warmup-frames", type=int, default=5)
    parser.add_argument("--max-capture-failures", type=int, default=120)
    parser.add_argument("--save-frame", default="")
    parser.add_argument("--save-annotated", default="")
    parser.add_argument("--save-json", default="")
    parser.add_argument("--auto-save", action="store_true")
    parser.add_argument("--picture-dir", default="")
    parser.add_argument("--output-dir", default="")
    args = parser.parse_args()
    if args.model:
        args.model1 = args.model
    return args


def main():
    _camera_loop(_parse_args())


if __name__ == "__main__":
    main()
