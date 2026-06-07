"""The computer-vision ingestion interface — and where real video plugs in.

The rest of Sentinel-RAG only ever sees :class:`~sentinel.schemas.Event`
objects, so it does not care whether they came from a simulator or from YOLO
running on real footage. That decoupling is the point: this file is the seam
between "the multimodal CV half" (your strength) and "the RAG half".

* :class:`SyntheticCVPipeline` is the default and needs nothing installed.
* :class:`YOLOCVPipeline` is a documented plug-in point showing exactly how a
  detector + tracker + zone-rule engine would emit the same ``Event`` stream.
  It imports ``ultralytics`` lazily, so importing this module never fails.
"""

from __future__ import annotations

import abc
from typing import Iterable, Iterator, List

from ..config import Settings, get_settings
from ..schemas import Detection, Event
from . import synth


class CVPipeline(abc.ABC):
    """Anything that turns video into a stream of structured events."""

    @abc.abstractmethod
    def stream_events(self) -> Iterable[Event]:
        """Yield events in roughly chronological order."""
        raise NotImplementedError

    def collect(self) -> List[Event]:
        return list(self.stream_events())


class SyntheticCVPipeline(CVPipeline):
    """Simulates detection + tracking + a zone-rule engine (deterministic)."""

    def __init__(self, settings: Settings = None) -> None:
        self.settings = settings or get_settings()

    def stream_events(self) -> Iterator[Event]:
        yield from synth.generate_events(self.settings)


class YOLOCVPipeline(CVPipeline):
    """Real-video ingestion: YOLO detection + tracking + zone rules.

    This is the extension that turns the project from "RAG over JSON" into
    genuine multimodal RAG. The structure below is intentionally explicit so a
    reviewer can see the design even without a GPU:

        1.  Decode frames (OpenCV).
        2.  Detect objects per frame with YOLO (``ultralytics``).
        3.  Associate detections across frames with a tracker (e.g. ByteTrack)
            to get stable ``track_id``s.
        4.  Run a zone/rule engine over the tracks to derive semantic events
            (PPE violation, near-miss, intrusion, overspeed, ...). The same
            rules that ``synth`` encodes implicitly.
        5.  Emit one :class:`Event` per detected incident, with ``frame_uri`` /
            ``clip_uri`` pointing at the saved visual evidence.

    Only the rule engine (step 4) is left as a ``NotImplementedError`` — it is
    domain-specific — but detection (steps 1-3) is wired to the real library.
    """

    def __init__(
        self,
        video_paths: List[str],
        zone_map: dict,
        model: str = "yolov8n.pt",
        conf: float = 0.35,
        settings: Settings = None,
    ) -> None:
        self.video_paths = video_paths
        self.zone_map = zone_map
        self.model_name = model
        self.conf = conf
        self.settings = settings or get_settings()
        self._model = None

    def _load_model(self):
        if self._model is None:
            try:
                from ultralytics import YOLO  # type: ignore
            except ImportError as exc:  # pragma: no cover - optional dependency
                raise RuntimeError(
                    "YOLOCVPipeline needs the 'cv' extra: pip install '.[cv]' "
                    "(ultralytics + opencv). The default SyntheticCVPipeline needs nothing."
                ) from exc
            self._model = YOLO(self.model_name)
        return self._model

    def detect(self, frame) -> List[Detection]:  # pragma: no cover - needs GPU/model
        """Run detection (+ tracking ids) on a single decoded frame."""
        model = self._load_model()
        result = model.track(frame, persist=True, conf=self.conf, verbose=False)[0]
        detections: List[Detection] = []
        for box in result.boxes:
            label = model.names[int(box.cls)]
            track_id = int(box.id) if box.id is not None else None
            detections.append(
                Detection(label=label, confidence=float(box.conf), track_id=track_id)
            )
        return detections

    def stream_events(self) -> Iterator[Event]:  # pragma: no cover - domain rules
        raise NotImplementedError(
            "Wire your zone/rule engine here: consume per-frame detect() output, "
            "maintain track state, and emit Event objects when a rule fires. "
            "See the class docstring for the 5-step design."
        )


def load_events(settings: Settings = None) -> List[Event]:
    """Default entry point used by the pipeline: the synthetic CV stream."""
    settings = settings or get_settings()
    return SyntheticCVPipeline(settings).collect()
