"""Adapt a binary classifier after an instrument starts reading too high."""

import json

import numpy as np

from fysvm import FuzzyRuleSVM, RuleEdit, apply_rule_edit, fit_rule_edits

rng = np.random.default_rng(42)
training = rng.uniform(-1, 1, (240, 2))
labels = np.where(training[:, 0] > 0, "high", "low")
source = FuzzyRuleSVM(
    penalty="l1",
    max_rule_length=1,
    feature_names=["signal", "reference"],
    random_state=42,
).fit(training, labels)

# These independent sets represent paired reference, labeled adaptation and test rows.
reference, adaptation, test = np.split(rng.uniform(-1, 1, (240, 2)), 3)
offset = np.array([0.3, 0.0])
result = fit_rule_edits(
    source,
    adaptation + offset,
    source.predict(adaptation),
    paired_source=reference,
    paired_target=reference + offset,
    max_partition_shift=[0.6, 0.2],
    max_weight_change=0.2,
    edit_penalty=0.015,
)

record = json.dumps(result.edit.to_dict())
print("Saved edit:", record)
print("Family objectives:", result.family_objectives)
print("Ambiguous:", result.ambiguous)

replayed = apply_rule_edit(source, RuleEdit.from_dict(json.loads(record)))
np.testing.assert_allclose(
    replayed.decision_function(test + offset),
    result.estimator.decision_function(test + offset),
)
truth = source.predict(test)
print("Frozen accuracy:", np.mean(source.predict(test + offset) == truth))
print("Revised accuracy:", np.mean(replayed.predict(test + offset) == truth))
