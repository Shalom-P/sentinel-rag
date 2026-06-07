"""Ingestion: turn video into structured, retrievable events.

``synth`` simulates a detection+tracking+rules pipeline so the whole system runs
without GPUs or video files. ``cv_pipeline`` defines the interface a *real* CV
pipeline implements (and includes a YOLO plug-in point). ``chunking`` turns
events into the natural-language + metadata units that get indexed.
"""

from __future__ import annotations
