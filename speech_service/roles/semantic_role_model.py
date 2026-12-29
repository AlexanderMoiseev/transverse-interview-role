"""Optional English text-aware role attribution with BART MNLI."""
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
import re
from typing import Any, Mapping, Sequence

from speech_service.models import ClusteredSegment
from speech_service.roles.panel_role_model import rank_candidate_hypotheses
from speech_service.roles.weighted_role_model import (
    DEFAULT_SHORT_TURN_THRESHOLD_SEC,
    DEFAULT_TURN_MERGE_GAP_SEC,
    FEATURE_DIRECTIONS,
    _merge_adjacent_turns,
    compute_role_features,
    effective_role_weights,
    interviewer_score,
)

BART_MODEL = "facebook/bart-large-mnli"
BART_REVISION = "d7645e127eaf1aefc7862fd59a17a5aa8558b8ce"
DIALOG_ACT_LABELS = {
    "question": "asks a question",
    "information_request": "requests information from another speaker",
    "statement": "describes their experience or provides information",
    "comment": "comments on a statement",
    "acknowledgement": "acknowledges another speaker",
    "conversation_management": "changes the topic or manages the interview",
}
ANSWER_LABELS = (
    "provides an answer to speaker 1",
    "asks speaker 1 another question",
    "does not answer speaker 1",
)
_INFORMATION_REQUEST = re.compile(
    r"(?:^|[.!?]\s+)(?:(?:so|well|and|now|please|okay|ok)[,\s]+)*"
    r"(?:(?:could|can|would|will) you\s+)?"
    r"(?:tell me|tell us|explain to me|describe|walk me through|walk us through|"
    r"give me an example|give us an example)\b",
    re.IGNORECASE,
)
_ACKNOWLEDGEMENTS = {"okay", "ok", "right", "uh huh", "mm hmm", "i see", "got it",
                     "thank you", "thanks", "great", "wow", "interesting"}


@dataclass(frozen=True)
class TextTurn:
    start: float
    end: float
    speaker: str
    text: str
    aligned_turns: int = 1


class BartDialogueClassifier:
    def __init__(self, batch_size: int = 8):
        from transformers import pipeline

        self.classifier = pipeline(
            "zero-shot-classification", model=BART_MODEL, revision=BART_REVISION, device=-1
        )
        self.batch_size = batch_size

    def classify(self, texts: Sequence[str], labels: Sequence[str],
                 hypothesis_template: str) -> list[dict[str, float]]:
        if not texts:
            return []
        predictions = self.classifier(
            list(texts), candidate_labels=list(labels), hypothesis_template=hypothesis_template,
            multi_label=False, batch_size=self.batch_size,
        )
        return [dict(zip(row["labels"], map(float, row["scores"]))) for row in predictions]


def align_transcript_to_turns(segments: Sequence[ClusteredSegment], transcript: Mapping[str, Any]) -> list[TextTurn]:
    """Assign each timestamped Whisper word to its uniquely best-overlapping speaker turn."""
    turns = _merge_adjacent_turns(segments)
    word_groups: list[list[str]] = [[] for _ in turns]
    words = [word for chunk in transcript.get("segments", []) for word in chunk.get("words", [])]
    if not words and (str(transcript.get("text", "")).strip() or
                      any(str(chunk.get("text", "")).strip() for chunk in transcript.get("segments", []))):
        raise ValueError("semantic roles require Whisper word timestamps; use word_timestamps=True")

    active: list[int] = []
    next_turn = 0
    for word in sorted(words, key=lambda item: (item["start"], item["end"])):
        start, end = float(word["start"]), float(word["end"])
        text = str(word["word"]).strip()
        if not text or not isfinite(start) or not isfinite(end) or end <= start:
            continue
        while next_turn < len(turns) and turns[next_turn].start < end:
            active.append(next_turn)
            next_turn += 1
        active = [index for index in active if turns[index].end > start]
        overlaps = [max(0., min(end, turns[index].end) - max(start, turns[index].start)) for index in active]
        if not overlaps or max(overlaps) <= 0.0:
            continue
        best = max(overlaps)
        winners = [index for index, overlap in zip(active, overlaps) if abs(overlap - best) <= 1e-8]
        # Do not assign words to two speakers when their activity is ambiguous.
        if len(winners) == 1 and best >= 0.5 * (end - start):
            word_groups[winners[0]].append(text)

    # Restore sentences split by a short within-speaker pause. Consecutive
    # text-bearing turns must be from the same speaker to be merged.
    text_turns: list[TextTurn] = []
    for turn, group in zip(turns, word_groups):
        if not group:
            continue
        text_turn = TextTurn(turn.start, turn.end, turn.speaker, " ".join(group))
        if (text_turns and text_turns[-1].speaker == text_turn.speaker
                and text_turn.start - text_turns[-1].end <= 0.75):
            previous = text_turns[-1]
            text_turns[-1] = TextTurn(previous.start, text_turn.end, text_turn.speaker,
                                      previous.text + " " + text_turn.text,
                                      previous.aligned_turns + text_turn.aligned_turns)
        else:
            text_turns.append(text_turn)
    return text_turns


def compute_dialogue_features(
    turns: Sequence[TextTurn], classifier: BartDialogueClassifier,
    confidence_threshold: float = 0.5, max_response_gap_sec: float = 15.0,
) -> dict[str, dict[str, Any]]:
    """Classify sentences in order, allowing a turn to contain both answer and question."""
    sentences = []
    for turn_index, turn in enumerate(turns):
        sentences.extend((turn_index, text.strip()) for text in re.split(r"(?<=[.!?])\s+", turn.text.strip())
                         if text.strip())
    classifications = classifier.classify(
        [text for _, text in sentences], tuple(DIALOG_ACT_LABELS.values()), "The speaker {}."
    )
    acts = []
    for (_, text), scores in zip(sentences, classifications):
        best = max(DIALOG_ACT_LABELS, key=lambda act: scores[DIALOG_ACT_LABELS[act]])
        confidence = scores[DIALOG_ACT_LABELS[best]]
        act = best if confidence >= confidence_threshold else "uncertain"
        # ASR punctuation and explicit requests provide additional evidence
        # when a turn contains several sentences or an uncertain NLI label.
        if act not in ("question", "information_request"):
            if act != "conversation_management" and _INFORMATION_REQUEST.search(text):
                act = "information_request"
            elif text.endswith("?") and len(re.findall(r"\b\w+\b", text)) >= 3:
                act = "question"
        acts.append(act)
    questions = {index for index, act in enumerate(acts) if act in ("question", "information_request")}

    # A reply must follow a question from a different speaker before a new question.
    pairs: list[tuple[int, int]] = []
    pending_question = None
    for index, (turn_index, text) in enumerate(sentences):
        turn = turns[turn_index]
        if index in questions:
            pending_question = index
            continue
        if pending_question is None:
            continue
        question = turns[sentences[pending_question][0]]
        if turn.start - question.end > max_response_gap_sec:
            pending_question = None
        elif (turn.speaker != question.speaker
              and " ".join(re.findall(r"\b\w+\b", text.lower())) not in _ACKNOWLEDGEMENTS):
            pairs.append((pending_question, index))

    reply_contexts = [f"Speaker 1: {sentences[question][1]}\nSpeaker 2: {sentences[reply][1]}" for question, reply in pairs]
    reply_scores = classifier.classify(reply_contexts, ANSWER_LABELS, "The second speaker {}.")
    answers: set[int] = set()
    answered_questions: set[int] = set()
    exchanges: dict[str, dict[str, int]] = {}
    for (question, reply), scores in zip(pairs, reply_scores):
        if question not in answered_questions and scores[ANSWER_LABELS[0]] >= confidence_threshold:
            answers.add(reply)
            answered_questions.add(question)
            acts[reply] = "answer"
            asker = turns[sentences[question][0]].speaker
            respondent = turns[sentences[reply][0]].speaker
            outgoing = exchanges.setdefault(asker, {})
            outgoing[respondent] = outgoing.get(respondent, 0) + 1

    features = {}
    for speaker in sorted({turn.speaker for turn in turns}):
        own_turns = [index for index, turn in enumerate(turns) if turn.speaker == speaker]
        own_sentences = [index for index, (parent, _) in enumerate(sentences) if turns[parent].speaker == speaker]
        question_count = len({sentences[index][0] for index in own_sentences if index in questions})
        answer_count = len({sentences[index][0] for index in own_sentences if index in answers})
        act_counts = {act: sum(acts[index] == act for index in own_sentences)
                      for act in (*DIALOG_ACT_LABELS, "answer", "uncertain")}
        features[speaker] = {
            "classified_turns": len(own_turns),
            "classified_acts": len(own_sentences),
            "aligned_turns": sum(turns[index].aligned_turns for index in own_turns),
            "question_count": question_count,
            "answer_count": answer_count,
            "question_ratio": question_count / len(own_turns),
            "answer_ratio": answer_count / len(own_turns),
            "confirmed_questions_to": exchanges.get(speaker, {}),
            "dialogue_act_counts": act_counts,
            "dialogue_act_ratios": {act: count / len(own_sentences) if own_sentences else 0.0
                                    for act, count in act_counts.items()},
        }
    return features


def assign_semantic_roles(
    segments: Sequence[ClusteredSegment], transcript: Mapping[str, Any],
    weights: Mapping[str, float] | None = None, semantic_weight: float = 1.0,
    classifier: BartDialogueClassifier | None = None,
    short_turn_threshold_sec: float = DEFAULT_SHORT_TURN_THRESHOLD_SEC,
    turn_merge_gap_sec: float = DEFAULT_TURN_MERGE_GAP_SEC,
    *,
    recording_context: str = "full",
) -> dict[str, Any]:
    """Combine bounded structural evidence with directed question/answer evidence."""
    if not isfinite(semantic_weight) or semantic_weight < 0:
        raise ValueError("semantic weight must be finite and non-negative")
    if weights is None:
        weights = {name: 1.0 for name in FEATURE_DIRECTIONS}
    weights = effective_role_weights(weights, recording_context)
    features = compute_role_features(segments, short_turn_threshold_sec, turn_merge_gap_sec)
    turns = align_transcript_to_turns(segments, transcript)
    semantic_features = compute_dialogue_features(turns, classifier or BartDialogueClassifier()) if turns else {}
    for label, evidence in semantic_features.items():
        evidence["turn_coverage"] = min(1.0, evidence["aligned_turns"] / features[label].turn_count)
        evidence["classified_turn_fraction"] = min(
            1.0, evidence["classified_turns"] / features[label].turn_count
        )
    structural_weight_sum = sum(weights.values())

    def pair_score(interviewer: str, candidate: str) -> float:
        structural_score = interviewer_score(features[interviewer], features[candidate], weights)
        structural_score = structural_score / structural_weight_sum if structural_weight_sum else 0.0
        if interviewer not in semantic_features or candidate not in semantic_features:
            return structural_score

        a, b = semantic_features[interviewer], semantic_features[candidate]
        # Sparse text and heavily merged turns offer fewer independent
        # dialogue acts. Full semantic weight requires distinct classified
        # text for at least half of each speaker's acoustic turns.
        coverage = min(1.0, 2.0 * min(a["classified_turn_fraction"], b["classified_turn_fraction"]))
        question_count = a["question_count"] + b["question_count"]
        answer_count = a["answer_count"] + b["answer_count"]
        forward = a["confirmed_questions_to"].get(candidate, 0)
        reverse = b["confirmed_questions_to"].get(interviewer, 0)
        confirmed_exchanges = forward + reverse
        if question_count == 1 and not answer_count and not confirmed_exchanges:
            # A lone unanswered question is too weak to change the structural decision.
            return structural_score
        total_a = max(features[interviewer].turn_count, a["classified_turns"])
        total_b = max(features[candidate].turn_count, b["classified_turns"])

        # A rate near zero should not become a maximal difference just
        # because the other speaker has no detected acts.
        def rate_difference(first: float, second: float) -> float:
            return (first - second) / max(0.25, first + second)

        # Count a matched question and reply as a stronger directional cue
        # than either dialogue act considered in isolation.
        signals = []
        if question_count:
            signals.append(rate_difference(a["question_count"] / total_a, b["question_count"] / total_b))
        if answer_count:
            signals.append(rate_difference(b["answer_count"] / total_b, a["answer_count"] / total_a))
        if confirmed_exchanges:
            direction = (forward - reverse) / confirmed_exchanges
            # A balanced transcript is needed to infer direction from exchanges.
            signals.extend((direction * coverage, direction * coverage))
        if not signals:
            return structural_score

        # A few isolated questions provide weaker evidence than a dialogue
        # with repeated question-and-answer exchanges.
        observations = question_count + answer_count
        reliability = observations / (observations + 2.0)
        semantic_score = sum(signals) / len(signals)
        return structural_score + semantic_weight * reliability * coverage * semantic_score

    roles, candidate_scores = rank_candidate_hypotheses(features, pair_score, recording_context=recording_context)
    ranked_scores = sorted(candidate_scores.values(), reverse=True)
    return {"roles": roles, "candidate_scores": candidate_scores,
            "score_margin": ranked_scores[0] - ranked_scores[1],
            "structural_features": {label: value.as_dict() for label, value in features.items()},
            "semantic_features": semantic_features,
            "semantic_weight": semantic_weight,
            "recording_context": recording_context,
            "effective_role_weights": weights,
            "turn_merge_gap_sec": turn_merge_gap_sec,
            "short_turn_threshold_sec": short_turn_threshold_sec}
