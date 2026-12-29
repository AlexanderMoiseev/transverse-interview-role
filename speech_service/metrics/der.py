from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

from pyannote.core import Annotation, Segment
from pyannote.metrics.diarization import DiarizationErrorRate

from speech_service.models import ClusteredSegment


def annotation_from_segments(segments: Iterable[ClusteredSegment], uri: str = "session") -> Annotation:
    annotation = Annotation(uri=uri)
    for index, item in enumerate(segments):
        if item.end > item.start:
            annotation[Segment(item.start, item.end), f"track-{index}"] = item.speaker
    return annotation.support()


def score_der(reference: Annotation, hypothesis: Annotation, uem: Any = None) -> dict[str, float]:
    metric = DiarizationErrorRate(collar=0.25, skip_overlap=False)
    components = metric.compute_components(reference.support(), hypothesis.support(), uem=uem)
    denominator = float(components["total"])
    if denominator <= 0:
        raise ValueError("no evaluable reference speech after applying the collar")
    return {
        "der": float(metric.compute_metric(components)),
        "false_alarm": float(components["false alarm"]) / denominator,
        "missed_detection": float(components["missed detection"]) / denominator,
        "speaker_confusion": float(components["confusion"]) / denominator,
        "reference_speech_sec": denominator,
        "false_alarm_sec": float(components["false alarm"]),
        "missed_detection_sec": float(components["missed detection"]),
        "speaker_confusion_sec": float(components["confusion"]),
    }


def score_roles(reference: Annotation, hypothesis: Annotation, reference_roles: Mapping[str, str],
                predicted_roles: Mapping[str, str], uem: Any = None) -> dict[str, Any]:
    """Condition on correctly attributed reference speech with DER's optimal mapping."""
    metric = DiarizationErrorRate(collar=0.25, skip_overlap=False)
    ref, hyp = metric.uemify(reference.support(), hypothesis.support(), uem=uem, collar=0.25, skip_overlap=False)
    mapping = metric.optimal_mapping(ref, hyp)
    roles = ("interviewer", "candidate")
    if set(reference_roles) != set(reference.labels()) or sorted(reference_roles.values()) != sorted(roles):
        raise ValueError("reference_roles must identify the two reference speakers")
    counts = {role: {"tp": 0, "fp": 0, "fn": 0} for role in roles}
    role_eval_sec = role_correct_sec = 0.0
    matched_reference = set()
    for hypothesis_label in hypothesis.labels():
        predicted = predicted_roles.get(hypothesis_label)
        reference_label = mapping.get(hypothesis_label)
        actual = reference_roles.get(reference_label)
        if actual is not None:
            matched_reference.add(reference_label)
            duration = ref.label_timeline(reference_label).support().crop(
                hyp.label_timeline(hypothesis_label).support(), mode="intersection"
            ).duration()
            role_eval_sec += duration
            if actual == predicted:
                role_correct_sec += duration
        if actual == predicted and actual in counts:
            counts[actual]["tp"] += 1
        else:
            if actual in counts:
                counts[actual]["fn"] += 1
            if predicted in counts:
                counts[predicted]["fp"] += 1
    for label in set(reference_roles) - matched_reference:
        counts[reference_roles[label]]["fn"] += 1
    return {
        "role_eval_sec": float(role_eval_sec),
        "role_correct_sec": float(role_correct_sec),
        "role_mapping_correct": all(counts[role]["tp"] == 1 and counts[role]["fp"] == 0 for role in roles),
        "role_identity_counts": counts,
        "conditional_role_accuracy": role_correct_sec / role_eval_sec if role_eval_sec else None,
    }
