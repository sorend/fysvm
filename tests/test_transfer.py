import json
from dataclasses import replace

import numpy as np
import pytest
from sklearn.exceptions import NotFittedError
from sklearn.svm import LinearSVC

from fysvm import FuzzyRuleSVM, RuleEdit, apply_rule_edit, fit_rule_edits


@pytest.fixture
def source_sample():
    X = np.linspace(-2.0, 2.0, 81)[:, None]
    y = np.where(X[:, 0] >= 0.0, "valid", "invalid")
    source = FuzzyRuleSVM(
        C=50.0, penalty="l2", max_rule_length=1, random_state=0
    ).fit(X, y)
    return source, X, y


def test_identity_replays_source_margins_and_string_class_order(source_sample):
    source, X, y = source_sample
    result = fit_rule_edits(
        source, X, y, max_partition_shift=0.0, max_weight_change=0.0
    )
    restored = RuleEdit.from_dict(json.loads(json.dumps(result.edit.to_dict())))
    revised = apply_rule_edit(source, restored)

    assert restored == result.edit
    assert restored.family == "identity"
    np.testing.assert_array_equal(revised.classes_, source.classes_)
    np.testing.assert_array_equal(revised.decision_function(X), source.decision_function(X))
    np.testing.assert_array_equal(revised.predict(X), source.predict(X))
    assert result.family_objectives == {
        "identity": result.objective,
        "partition": None,
        "weight": None,
        "mixed": None,
    }


def test_partition_recovers_translation_from_separate_paired_observations(source_sample):
    source, X, _ = source_sample
    shift = 0.55
    paired_source = np.linspace(-1.6, 1.6, 41)[:, None]
    paired_target = paired_source + shift
    X_target = X[::4] + shift
    y_target = source.predict(X[::4])
    result = fit_rule_edits(
        source,
        X_target,
        y_target,
        paired_source=paired_source,
        paired_target=paired_target,
        max_partition_shift=0.8,
        max_weight_change=0.0,
        alignment_weight=30.0,
        edit_penalty=0.0,
    )

    assert result.edit.family == "partition"
    assert result.edit.feature_index == 0
    assert result.edit.partition_shift == pytest.approx(shift, abs=0.035)
    np.testing.assert_allclose(
        result.new_anchors, np.asarray(result.old_anchors) + result.edit.partition_shift
    )
    reference = source.transform(paired_source)[:, source.active_rule_indices_]
    transferred = result.estimator.transform(paired_target)[:, source.active_rule_indices_]
    assert result.alignment_loss == pytest.approx(np.mean((transferred - reference) ** 2))
    assert result.alignment_loss < 1e-3
    assert result.objective == pytest.approx(result.hinge_loss + 30.0 * result.alignment_loss)
    assert result.objective < result.family_objectives["identity"]
    assert result.alternative_objective == result.family_objectives["identity"]
    np.testing.assert_allclose(
        result.estimator.decision_function(paired_target),
        source.decision_function(paired_source),
        atol=0.2,
    )



@pytest.mark.parametrize(("shift", "family"), [(0.0, "weight"), (0.55, "mixed")])
def test_fit_recovers_the_rule_responsible_for_changed_consequents(source_sample, shift, family):
    source, _, _ = source_sample
    X = np.linspace(-3.0, 3.0, 121)[:, None]
    rule_index = next(
        index
        for index, rule in enumerate(source.rules_)
        if rule.conditions[0].term == "medium"
    )
    edited_margins = source.decision_function(X) + 5.0 * source.transform(X)[:, rule_index]
    confident = np.abs(edited_margins) >= 1.2
    X_target = X[confident] + shift
    y_target = np.where(edited_margins[confident] >= 0.0, "valid", "invalid")
    paired_source = np.linspace(-1.6, 1.6, 41)[:, None]
    result = fit_rule_edits(
        source,
        X_target,
        y_target,
        paired_source=paired_source,
        paired_target=paired_source + shift,
        max_partition_shift=0.8 if shift else 0.0,
        max_weight_change=5.0,
        alignment_weight=30.0,
    )

    assert result.edit.family == family
    assert result.edit.partition_shift == pytest.approx(shift, abs=0.075)
    assert result.edit.rule_index == rule_index
    assert 0.0 < result.edit.weight_change <= 5.0
    assert result.old_weight == source.coef_[rule_index]
    assert result.new_weight == pytest.approx(result.old_weight + result.edit.weight_change)
    assert result.family_edits[family] == result.edit
    assert result.objective < result.family_objectives["identity"]
    assert result.runner_up_edit != result.edit
    assert result.runner_up_objective >= result.objective
    np.testing.assert_array_equal(result.estimator.predict(X_target), y_target)


def test_exact_objective_tie_flags_ambiguity_and_prefers_identity(source_sample):
    source, _, _ = source_sample
    X_target = np.array([[-10.0], [10.0]])
    result = fit_rule_edits(
        source,
        X_target,
        source.predict(X_target),
        max_partition_shift=0.0,
        max_weight_change=0.1,
        edit_penalty=0.0,
        ambiguity_tolerance=0.0,
    )

    assert result.edit.family == "identity"
    assert result.runner_up_edit.family == "weight"
    assert result.runner_up_objective == result.objective == 0.0
    assert result.ambiguous


def test_replayed_mixed_edit_uses_shared_partition_and_original_feature_index():
    rng = np.random.default_rng(42)
    X = rng.uniform(-2.0, 2.0, size=(160, 3))
    y = np.where(X[:, 2] + 0.8 * X[:, 1] > 0.0, "valid", "invalid")
    source = FuzzyRuleSVM(
        C=12.0,
        penalty="l2",
        and_operator="product",
        max_rule_length=2,
        feature_screening="anova",
        screen_top_k=2,
        random_state=0,
    ).fit(X, y)
    np.testing.assert_array_equal(source.selected_feature_indices_, [1, 2])
    identity = fit_rule_edits(
        source, X, y, max_partition_shift=0.0, max_weight_change=0.0
    ).edit
    rule_index = next(
        index
        for index, rule in enumerate(source.rules_)
        if rule.length == 2 and any(condition.feature == 1 for condition in rule.conditions)
    )
    original_margins = source.decision_function(X)
    original_activations = source.transform(X)
    original_coef = source.coef_.copy()
    shifted_X = X.copy()
    shifted_X[:, 2] -= 0.4
    expected_activations = source.transform(shifted_X)
    assert np.count_nonzero(np.any(expected_activations != original_activations, axis=0)) > 1

    edit = replace(
        identity, feature_index=2, partition_shift=0.4,
        rule_index=rule_index, weight_change=0.6,
    )
    restored = RuleEdit.from_dict(json.loads(json.dumps(edit.to_dict())))
    revised = apply_rule_edit(source, restored)

    expected_coef = original_coef.copy()
    expected_coef[rule_index] += 0.6
    expected_margins = expected_activations @ expected_coef + source.intercept_
    assert restored.family == "mixed"
    np.testing.assert_allclose(revised.transform(X), expected_activations, atol=1e-14)
    np.testing.assert_allclose(revised.decision_function(X), expected_margins, atol=1e-14)
    np.testing.assert_array_equal(source.decision_function(X), original_margins)
    np.testing.assert_array_equal(source.coef_, original_coef)

    another_source = FuzzyRuleSVM(penalty="l2", random_state=0).fit(X, y)
    with pytest.raises(ValueError, match="source|fingerprint"):
        apply_rule_edit(another_source, restored)


@pytest.mark.parametrize(
    ("case", "message"),
    [
        ("width", "features"),
        ("nan", "NaN|finite"),
        ("unknown", "labels|classes"),
        ("negative", "max_partition_shift"),
        ("unpaired", "paired"),
        ("misaligned", "paired"),
    ],
)
def test_fit_rejects_invalid_transfer_inputs(source_sample, case, message):
    source, X, y = source_sample
    arguments = dict(max_partition_shift=0.0, max_weight_change=0.0)
    if case == "width":
        X = np.column_stack((X, X))
    elif case == "nan":
        X = X.copy()
        X[0, 0] = np.nan
    elif case == "unknown":
        y = np.array(["unknown"] * y.size)
    elif case == "negative":
        arguments["max_partition_shift"] = -0.5
    elif case == "unpaired":
        arguments["paired_source"] = X
    elif case == "misaligned":
        arguments.update(paired_source=X[:-1], paired_target=X)
    with pytest.raises(ValueError, match=message):
        fit_rule_edits(source, X, y, **arguments)


def test_fit_requires_a_fitted_native_rule_model(source_sample):
    _, X, y = source_sample
    with pytest.raises(NotFittedError):
        fit_rule_edits(
            FuzzyRuleSVM(), X, y, max_partition_shift=0.0, max_weight_change=0.0
        )
    linear = LinearSVC().fit(X, y)
    with pytest.raises(TypeError, match="FuzzyRuleSVM|SparseMaxMarginFuzzyRuleMachine"):
        fit_rule_edits(linear, X, y, max_partition_shift=0.0, max_weight_change=0.0)
