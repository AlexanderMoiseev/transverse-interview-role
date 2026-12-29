from speech_service.models import ClusteredSegment
from speech_service.roles.first_speaker import assign_first_speaker_roles
from speech_service.roles.panel_role_model import assign_panel_roles
from speech_service.roles.weighted_role_model import FEATURE_DIRECTIONS, assign_weighted_roles


def test_positive_calibration_grid_retains_all_structural_features():
    from speech_service.roles.tuning import RoleCalibrationExample, select_role_weights

    examples = [
        RoleCalibrationExample((1, -0.6, 0, 0, 0, 0), True, False),
        RoleCalibrationExample((-0.6, 1, 0, 0, 0, 0), False, True),
    ]
    weights = select_role_weights(examples, (1.0, 2.0, 3.0))
    assert set(weights) == set(FEATURE_DIRECTIONS)
    assert all(weight > 0 for weight in weights.values())
    assert weights["speech_share"] == 2 * weights["turn_count"]


def sample_segments():
    return [
        ClusteredSegment(0.0, 1.0, "SPEAKER_00"),
        ClusteredSegment(1.2, 6.0, "SPEAKER_01"),
        ClusteredSegment(6.2, 7.1, "SPEAKER_00"),
        ClusteredSegment(7.4, 13.0, "SPEAKER_01"),
        ClusteredSegment(13.2, 14.0, "SPEAKER_00"),
    ]


def test_first_speaker_role_heuristic():
    roles = assign_first_speaker_roles(sample_segments())
    assert roles["SPEAKER_00"] == "interviewer"
    assert roles["SPEAKER_01"] == "candidate"


def test_weighted_role_model_accepts_external_weights():
    weights = {
        "speech_share": 2.0,
        "turn_count": 1.0,
        "median_turn_duration": 1.0,
        "short_turn_ratio": 2.0,
        "mean_reaction_time": 1.0,
        "first_turn_position": 1.0,
    }
    roles, score, _ = assign_weighted_roles(sample_segments(), weights)
    assert roles["SPEAKER_00"] == "interviewer"
    assert score > 0


def test_excerpt_ignores_first_entry_without_mutating_full_interview_weights():
    from speech_service.roles.weighted_role_model import effective_role_weights

    weights = dict.fromkeys(FEATURE_DIRECTIONS, 1.0)
    weights["first_turn_position"] = 10.0
    segments = [ClusteredSegment(0, 8, "guest"), ClusteredSegment(9, 10, "host"),
                ClusteredSegment(11, 19, "guest"), ClusteredSegment(20, 21, "host")]
    full_roles, _, _ = assign_weighted_roles(segments, weights)
    excerpt_roles, _, _ = assign_weighted_roles(segments, weights, recording_context="excerpt")
    assert full_roles["guest"] == "interviewer"
    assert excerpt_roles["host"] == "interviewer"
    assert effective_role_weights(weights, "excerpt") == {**weights, "first_turn_position": 0.0}
    assert weights["first_turn_position"] == 10.0


def test_excerpt_score_tie_does_not_use_first_speaker():
    weights = dict.fromkeys(FEATURE_DIRECTIONS, 0.0)
    weights["first_turn_position"] = 3.0
    for first, second in [("B", "A"), ("A", "B")]:
        segments = [ClusteredSegment(0, 1, first), ClusteredSegment(2, 3, second)]
        roles, score, _ = assign_weighted_roles(segments, weights, recording_context="excerpt")
        assert roles["A"] == "interviewer"
        assert score == 0.0


def test_overlapping_fragments_of_same_speaker_are_counted_once():
    from speech_service.roles.weighted_role_model import compute_role_features

    features = compute_role_features([
        ClusteredSegment(0, 4, "A"), ClusteredSegment(2, 3, "B", overlap=True),
        ClusteredSegment(3, 6, "A"),
    ])
    assert features["A"].speech_share == 6 / 7
    assert features["A"].turn_count == 1
    assert features["A"].median_turn_duration == 6


def test_short_pauses_merge_turns_without_inventing_speech():
    from speech_service.roles.weighted_role_model import compute_role_features

    segments = [ClusteredSegment(0, 1, "A"), ClusteredSegment(1.02, 2, "A"),
                ClusteredSegment(2.02, 3, "A"), ClusteredSegment(4, 5, "B")]
    features = compute_role_features(segments, short_turn_threshold_sec=2)
    assert features["A"].turn_count == 1
    assert features["A"].median_turn_duration == 3
    assert features["A"].short_turn_ratio == 0
    assert abs(features["A"].speech_share - 2.96 / 3.96) < 1e-9
    # Another speaker occupies the brief gap, so the turn has changed.
    segments.append(ClusteredSegment(1, 1.02, "B"))
    assert compute_role_features(segments)["A"].turn_count == 2
    assert compute_role_features(segments, turn_merge_gap_sec=0)["A"].turn_count == 3


def test_role_score_is_invariant_to_leading_silence():
    weights = dict.fromkeys(FEATURE_DIRECTIONS, 1.0)
    original = sample_segments()
    shifted = [ClusteredSegment(s.start + 60, s.end + 60, s.speaker) for s in original]
    roles, score, _ = assign_weighted_roles(original, weights)
    shifted_roles, shifted_score, _ = assign_weighted_roles(shifted, weights)
    assert roles == shifted_roles
    assert abs(score - shifted_score) < 1e-9

def test_short_turn_threshold_defaults_to_three_seconds_and_median_is_unchanged():
    from speech_service.roles.weighted_role_model import compute_role_features

    segments = [ClusteredSegment(0, 2.5, "A"), ClusteredSegment(2.6, 5, "B"),
                ClusteredSegment(6, 9, "A")]
    default = compute_role_features(segments)
    two_seconds = compute_role_features(segments, short_turn_threshold_sec=2.0)
    assert default["A"].short_turn_ratio == 0.5
    assert two_seconds["A"].short_turn_ratio == 0.0
    assert default["A"].median_turn_duration == two_seconds["A"].median_turn_duration == 2.75


def panel_segments():
    return [
        ClusteredSegment(0.0, 10.0, "SPEAKER_02"),
        ClusteredSegment(10.1, 11.0, "SPEAKER_00"),
        ClusteredSegment(11.1, 22.0, "SPEAKER_02"),
        ClusteredSegment(22.1, 23.0, "SPEAKER_01"),
        ClusteredSegment(23.1, 35.0, "SPEAKER_02"),
        ClusteredSegment(35.1, 36.0, "SPEAKER_00"),
        ClusteredSegment(36.1, 47.0, "SPEAKER_02"),
        ClusteredSegment(47.1, 48.0, "SPEAKER_01"),
    ]


def test_panel_roles_rank_every_speaker_and_choose_one_candidate():
    roles, scores, features = assign_panel_roles(panel_segments())
    assert set(scores) == set(features) == set(roles)
    assert roles == {"SPEAKER_00": "interviewer", "SPEAKER_01": "interviewer", "SPEAKER_02": "candidate"}
    assert scores["SPEAKER_02"] == max(scores.values())


def test_panel_roles_accept_explicit_weights_and_break_ties_by_first_turn():
    weights = dict.fromkeys(FEATURE_DIRECTIONS, 0.0)
    roles, scores, _ = assign_panel_roles(panel_segments(), weights)
    assert set(scores.values()) == {0.0}
    assert roles["SPEAKER_01"] == "candidate"
    assert list(roles.values()).count("candidate") == 1


def test_panel_and_semantic_structural_scores_respect_excerpt_context():
    from speech_service.roles.semantic_role_model import assign_semantic_roles

    weights = dict.fromkeys(FEATURE_DIRECTIONS, 1.0)
    weights["first_turn_position"] = 10.0
    segments = panel_segments()
    expected = assign_panel_roles(segments, {**weights, "first_turn_position": 0.0})[0]
    assert assign_panel_roles(segments, weights, recording_context="excerpt")[0] == expected
    result = assign_semantic_roles(segments, {"segments": []}, weights, recording_context="excerpt")
    assert result["roles"] == expected
    assert result["effective_role_weights"]["first_turn_position"] == 0.0
