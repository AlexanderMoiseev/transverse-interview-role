from types import SimpleNamespace
import sys

import pytest

from speech_service.models import ClusteredSegment as S
from speech_service.roles.semantic_role_model import (
    ANSWER_LABELS, BART_MODEL, BART_REVISION, DIALOG_ACT_LABELS, BartDialogueClassifier,
    TextTurn, align_transcript_to_turns, assign_semantic_roles, compute_dialogue_features,
)
from speech_service.roles.weighted_role_model import FEATURE_DIRECTIONS, assign_weighted_roles


class FakeDialogueClassifier:
    """Deterministic fixture for the text classifier boundary, without downloading model weights."""

    def classify(self, texts, labels, hypothesis_template):
        rows = []
        for text in texts:
            if labels == tuple(DIALOG_ACT_LABELS.values()):
                act = "statement"
                for prefix, category in (("What", "question"), ("Tell", "information_request"),
                                         ("Okay", "acknowledgement"), ("Interesting", "comment"),
                                         ("Let's move", "conversation_management")):
                    if text.startswith(prefix):
                        act = category
                        break
                selected = DIALOG_ACT_LABELS[act]
            else:
                assert labels == ANSWER_LABELS
                selected = labels[0] if "Speaker 2: I worked" in text else labels[2]
            rows.append({label: 0.9 if label == selected else 0.05 for label in labels})
        return rows


def test_word_alignment_excludes_ambiguous_overlap():
    segments = [S(0, 2, "A"), S(1, 3, "B")]
    transcript = {"segments": [{"words": [
        {"start": 0.1, "end": 0.5, "word": "Hello"},
        {"start": 1.2, "end": 1.4, "word": "ambiguous"},
        {"start": 2.2, "end": 2.5, "word": "Thanks"},
    ]}]}
    assert [(turn.speaker, turn.text) for turn in align_transcript_to_turns(segments, transcript)] == [
        ("A", "Hello"), ("B", "Thanks")
    ]
    with pytest.raises(ValueError, match="word timestamps"):
        align_transcript_to_turns(segments, {"text": "Hello"})


def test_alignment_restores_question_split_by_a_short_pause():
    segments = [S(0, 1, "A"), S(1.3, 2, "A"), S(2.2, 4, "B")]
    transcript = {"segments": [{"words": [
        {"start": 0.1, "end": 0.8, "word": "Could you"},
        {"start": 1.4, "end": 1.9, "word": "explain why?"},
        {"start": 2.3, "end": 3.8, "word": "I worked on it"},
        {"start": 4.0, "end": 5.0, "word": "unassigned"},
    ]}]}
    turns = align_transcript_to_turns(segments, transcript)
    assert [(turn.speaker, turn.text) for turn in turns] == [
        ("A", "Could you explain why?"), ("B", "I worked on it")
    ]


def test_contextual_answers_require_a_preceding_question_and_relevant_reply():
    turns = [TextTurn(0, 1, "A", "What did you do?"), TextTurn(1.1, 2, "B", "Okay"),
             TextTurn(2.1, 5, "C", "I worked on Python"), TextTurn(5.1, 6, "C", "I worked on Java"),
             TextTurn(6.1, 7, "B", "Tell me about your team"), TextTurn(7.1, 9, "C", "I worked with a team"),
             TextTurn(30, 32, "C", "I worked on another project")]
    features = compute_dialogue_features(turns, FakeDialogueClassifier())
    assert features["A"]["question_count"] == 1
    assert features["B"]["question_count"] == 1
    assert features["B"]["answer_count"] == 0
    assert features["B"]["dialogue_act_counts"]["information_request"] == 1
    assert features["B"]["dialogue_act_counts"]["acknowledgement"] == 1
    assert features["C"]["answer_count"] == 2
    assert features["C"]["answer_ratio"] == 0.5
    assert features["A"]["confirmed_questions_to"] == {"C": 1}
    assert features["B"]["confirmed_questions_to"] == {"C": 1}


def semantic_fixture():
    segments = [S(0, 2, "A"), S(2.1, 9, "C"), S(9.1, 11, "B"), S(11.1, 20, "C")]
    texts = ["What is your experience?", "I worked on Python", "Tell me about your team", "I worked with five people"]
    transcript = {"segments": [{"words": [
        {"start": segment.start, "end": segment.end, "word": text}
        for segment, text in zip(segments, texts)
    ]}]}
    return segments, transcript


def test_semantic_questions_and_answers_can_select_the_candidate_independently():
    segments, transcript = semantic_fixture()
    weights = dict.fromkeys(FEATURE_DIRECTIONS, 0.0)
    result = assign_semantic_roles(segments, transcript, weights, classifier=FakeDialogueClassifier())
    assert result["roles"] == {"A": "interviewer", "B": "interviewer", "C": "candidate"}
    assert result["candidate_scores"]["C"] > result["candidate_scores"]["A"]
    assert result["semantic_features"]["C"]["answer_ratio"] == 1.0
    assert result["semantic_features"]["A"]["question_ratio"] == 1.0


def test_repeated_question_answer_direction_can_override_first_speaker_bias():
    segments = [S(0, 2, "C"), S(2.2, 4.2, "I"), S(4.4, 6.4, "C"),
                S(6.6, 8.6, "I"), S(8.8, 10.8, "C"), S(11, 13, "I")]
    texts = ["Hello, good morning", "Could you describe your role?",
             "I worked on Python", "Could you explain the project?",
             "I worked with five people", "Interesting approach"]
    transcript = {"segments": [{"words": [
        {"start": segment.start, "end": segment.end, "word": text}
        for segment, text in zip(segments, texts)
    ]}]}
    weights = dict.fromkeys(FEATURE_DIRECTIONS, 1.0)
    assert assign_weighted_roles(segments, weights)[0]["C"] == "interviewer"
    result = assign_semantic_roles(segments, transcript, weights, classifier=FakeDialogueClassifier())
    assert result["roles"] == {"I": "interviewer", "C": "candidate"}
    assert result["semantic_features"]["I"]["confirmed_questions_to"] == {"C": 2}


def test_semantic_model_uses_structure_when_transcript_has_no_question_evidence():
    segments = [S(0, 1, "A"), S(1.2, 5, "B"), S(5.2, 6, "A")]
    transcript = {"segments": [{"words": [
        {"start": segment.start, "end": segment.end, "word": "Okay"}
        for segment in segments
    ]}]}
    weights = dict.fromkeys(FEATURE_DIRECTIONS, 1.0)
    result = assign_semantic_roles(segments, transcript, weights, classifier=FakeDialogueClassifier())
    assert result["roles"] == assign_weighted_roles(segments, weights)[0]


def test_nearly_simultaneous_opening_has_less_weight_with_dialogue_evidence():
    segments = [S(0, 0.1, "C"), S(0.2, 1.2, "I"), S(1.3, 2.3, "C")]
    transcript = {"segments": [{"words": [
        {"start": s.start, "end": s.end, "word": text}
        for s, text in zip(segments, ["Hello", "What did you do?", "I worked on Python"])
    ]}]}
    weights = dict.fromkeys(FEATURE_DIRECTIONS, 0.0)
    weights["first_turn_position"] = 1.0
    result = assign_semantic_roles(segments, transcript, weights, classifier=FakeDialogueClassifier(),
                                   short_turn_threshold_sec=2.0)
    assert result["roles"]["I"] == "interviewer"
    assert result["score_margin"] > 0
    disabled = assign_semantic_roles(segments, transcript, weights, semantic_weight=0.0,
                                     classifier=FakeDialogueClassifier())
    assert disabled["roles"] == assign_weighted_roles(segments, weights)[0]


def test_sparse_text_evidence_cannot_override_consistent_structure():
    segments = [S(index * 1.2, index * 1.2 + 1, "I" if index % 2 == 0 else "C")
                for index in range(20)]
    transcript = {"segments": [{"words": [
        {"start": segments[index].start, "end": segments[index].end, "word": text}
        for index, text in [(1, "What did you do?"), (2, "I worked on Python")]
    ]}]}
    weights = dict.fromkeys(FEATURE_DIRECTIONS, 1.0)
    result = assign_semantic_roles(segments, transcript, weights, classifier=FakeDialogueClassifier(),
                                   short_turn_threshold_sec=2.0)
    assert result["semantic_features"]["I"]["classified_turn_fraction"] == 0.1
    assert result["semantic_features"]["C"]["classified_turn_fraction"] == 0.1
    assert result["roles"] == assign_weighted_roles(segments, weights)[0]


@pytest.mark.parametrize("turn_count", [8, 200])
def test_single_unanswered_question_does_not_change_role_scores(turn_count):
    segments = [S(index * 1.2, index * 1.2 + 1, "I" if index % 2 == 0 else "C")
                for index in range(turn_count)]
    words = [
        {"start": s.start, "end": s.end, "word": "Does that make sense?" if index == turn_count - 1 else "Okay"}
        for index, s in enumerate(segments)
    ]
    weights = dict.fromkeys(FEATURE_DIRECTIONS, 1.0)
    classifier = FakeDialogueClassifier()
    with_question = assign_semantic_roles(segments, {"segments": [{"words": words}]}, weights,
                                          classifier=classifier)
    words[-1]["word"] = "Okay"
    without_question = assign_semantic_roles(segments, {"segments": [{"words": words}]}, weights,
                                             classifier=classifier)
    assert with_question["semantic_features"]["C"]["question_count"] == 1
    assert with_question["roles"] == assign_weighted_roles(segments, weights)[0]
    assert with_question["candidate_scores"] == without_question["candidate_scores"]


def test_balanced_confirmed_exchanges_are_independent_of_sentence_count():
    segments = [S(index * 1.2, index * 1.2 + 1, "I" if index % 2 == 0 else "C")
                for index in range(80)]

    def score(answer):
        texts = ["What did you do?", "I worked on Python. What did you do?", answer, "Okay"] * 20
        words = [{"start": s.start, "end": s.end, "word": text} for s, text in zip(segments, texts)]
        return assign_semantic_roles(segments, {"segments": [{"words": words}]},
                                     classifier=FakeDialogueClassifier())

    commas = score("I worked on Java, then I switched teams, later I moved")
    periods = score("I worked on Java. Then I switched teams. Later I moved")
    for result in (commas, periods):
        assert result["semantic_features"]["I"]["confirmed_questions_to"] == {"C": 20}
        assert result["semantic_features"]["C"]["confirmed_questions_to"] == {"I": 20}
    assert commas["semantic_features"]["I"]["classified_acts"] < periods["semantic_features"]["I"]["classified_acts"]
    assert commas["candidate_scores"] == periods["candidate_scores"]
    assert commas["roles"] == periods["roles"]


def test_turn_with_answer_and_return_question_keeps_both_dialogue_acts():
    turns = [TextTurn(0, 1, "I", "What did you work on?"),
             TextTurn(1.2, 5, "C", "I worked on Python for five years. What technologies do you use?"),
             TextTurn(5.2, 8, "I", "I worked with Python too.")]
    features = compute_dialogue_features(turns, FakeDialogueClassifier())
    assert features["C"]["answer_count"] == 1
    assert features["C"]["question_count"] == 1
    assert features["I"]["confirmed_questions_to"] == {"C": 1}
    assert features["C"]["confirmed_questions_to"] == {"I": 1}

def test_dialogue_act_statistics_include_comment_and_conversation_management():
    turns = [TextTurn(0, 1, "A", "Interesting approach"),
             TextTurn(1.1, 2, "B", "Okay"),
             TextTurn(2.1, 4, "A", "Let's move to the next topic")]
    features = compute_dialogue_features(turns, FakeDialogueClassifier())
    assert features["A"]["dialogue_act_counts"]["comment"] == 1
    assert features["A"]["dialogue_act_ratios"]["conversation_management"] == 0.5
    assert features["B"]["dialogue_act_counts"]["acknowledgement"] == 1
    assert features["A"]["answer_count"] == 0


def test_bart_adapter_passes_model_revision_to_transformers(monkeypatch):
    def fake_pipeline(task, **kwargs):
        assert task == "zero-shot-classification"
        assert kwargs == {"model": BART_MODEL, "revision": BART_REVISION, "device": -1}

        def classify(texts, **options):
            assert options["multi_label"] is False
            labels = list(DIALOG_ACT_LABELS.values())
            assert options["candidate_labels"] == labels
            return [{"labels": labels, "scores": [0.8] + [0.04] * 5} for _ in texts]

        return classify

    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(pipeline=fake_pipeline))
    scores = BartDialogueClassifier().classify(["What?"], tuple(DIALOG_ACT_LABELS.values()), "The speaker {}.")
    assert scores[0][DIALOG_ACT_LABELS["question"]] == 0.8
