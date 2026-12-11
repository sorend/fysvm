"""Fit and replay bounded edits to a fitted binary fuzzy rule SVM."""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass
from hashlib import sha256
import json
from numbers import Integral, Real
from typing import Any, Literal

import numpy as np
from sklearn.utils.validation import check_array, check_is_fitted

from .rule_svm import FuzzyRuleSVM

EditFamily = Literal["identity", "partition", "weight", "mixed"]
_FAMILIES: tuple[EditFamily, ...] = ("identity", "partition", "weight", "mixed")


def _edit_family(feature_index: int | None, rule_index: int | None) -> EditFamily:
    if feature_index is not None:
        return "partition" if rule_index is None else "mixed"
    return "identity" if rule_index is None else "weight"


def _finite_real(value: Any, name: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a finite real number.")
    try:
        result = float(value)
    except OverflowError as error:
        raise ValueError(f"{name} must be a finite real number.") from error
    if not np.isfinite(result):
        raise ValueError(f"{name} must be a finite real number.")
    return result


def _nonnegative(value: Any, name: str) -> float:
    result = _finite_real(value, name)
    if result < 0:
        raise ValueError(f"{name} must be non-negative.")
    return result


@dataclass(frozen=True)
class RuleEdit:
    """One optional partition translation and one optional rule weight change.

    `feature_index` indexes the original model input columns, including screened
    columns. `rule_index` indexes the fitted model's `rules_`. A positive
    `partition_shift` moves the entire partition toward larger input values.
    `weight_change` is added to the native coefficient. An absent component
    has a None index and a zero change. The fingerprint binds these positional
    edits to the source model state used for fitting.
    """

    source_fingerprint: str
    feature_index: int | None = None
    partition_shift: float = 0.0
    rule_index: int | None = None
    weight_change: float = 0.0

    def __post_init__(self) -> None:
        if (
            not isinstance(self.source_fingerprint, str)
            or len(self.source_fingerprint) != 64
            or any(character not in "0123456789abcdef" for character in self.source_fingerprint)
        ):
            raise ValueError("source_fingerprint must be a lowercase SHA-256 digest.")
        for index_field, change_field in (
            ("feature_index", "partition_shift"),
            ("rule_index", "weight_change"),
        ):
            index = getattr(self, index_field)
            change = _finite_real(getattr(self, change_field), change_field)
            if index is not None:
                if isinstance(index, (bool, np.bool_)) or not isinstance(index, Integral) or index < 0:
                    raise ValueError(f"{index_field} must be a non-negative integer or None.")
                object.__setattr__(self, index_field, int(index))
            if (index is None) != (change == 0):
                raise ValueError(f"{index_field} and a nonzero {change_field} must be supplied together.")
            object.__setattr__(self, change_field, change)

    @property
    def family(self) -> EditFamily:
        """Return the combination of components present in this edit."""
        return _edit_family(self.feature_index, self.rule_index)

    def to_dict(self) -> dict[str, Any]:
        """Return a versioned, JSON-compatible representation."""
        return {
            "version": 1,
            "source_fingerprint": self.source_fingerprint,
            "feature_index": self.feature_index,
            "partition_shift": self.partition_shift,
            "rule_index": self.rule_index,
            "weight_change": self.weight_change,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> RuleEdit:
        """Load a versioned edit and validate its structure."""
        if not isinstance(payload, Mapping):
            raise ValueError("RuleEdit payload must be a mapping.")
        fields = {
            "source_fingerprint",
            "feature_index",
            "partition_shift",
            "rule_index",
            "weight_change",
        }
        version = payload.get("version")
        if type(version) is not int or version != 1 or set(payload) != fields | {"version"}:
            raise ValueError("Invalid RuleEdit payload or unsupported version.")
        return cls(**{name: payload[name] for name in fields})


def _check_source(source: FuzzyRuleSVM) -> None:
    if type(source) is not FuzzyRuleSVM:
        raise TypeError("source must be a fitted FuzzyRuleSVM.")
    check_is_fitted(
        source,
        ["classes_", "n_features_in_", "selected_feature_indices_", "partitions_",
         "rules_", "coef_", "intercept_", "active_rule_indices_", "feature_names_in_"],
    )
    if len(source.classes_) != 2:
        raise ValueError("source must have exactly two fitted classes.")


def _anchors(source: FuzzyRuleSVM, feature_slot: int) -> tuple[float, float, float]:
    partition = source.partitions_[feature_slot]
    return (partition.low, partition.medium, partition.high)


def _fingerprint(source: FuzzyRuleSVM) -> str:
    # Include fitted prediction state and the metadata needed to interpret an edit.
    state = {
        "version": 1,
        "classes": [source.classes_.dtype.str, repr(source.classes_.tolist())],
        "input_features": source.n_features_in_,
        "feature_indices": source.selected_feature_indices_.tolist(),
        "feature_names": [str(name) for name in source.feature_names_in_],
        "anchors": [_anchors(source, slot) for slot in range(len(source.partitions_))],
        "and_operator": source.and_operator,
        "softmin_temperature": float(source.softmin_temperature),
        "rules": [
            [(condition.feature, condition.term) for condition in rule.conditions]
            for rule in source.rules_
        ],
        "coefficients": source.coef_.tolist(),
        "intercept": source.intercept_,
        "active_rule_indices": source.active_rule_indices_.tolist(),
    }
    encoded = json.dumps(state, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return sha256(encoded.encode("utf-8")).hexdigest()


def _feature_slots(source: FuzzyRuleSVM) -> dict[int, int]:
    return {int(column): slot for slot, column in enumerate(source.selected_feature_indices_)}


def _input_array(X: Any, name: str, feature_count: int) -> np.ndarray:
    try:
        array = check_array(X, dtype=np.float64)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must be a nonempty finite numeric matrix. {error}") from error
    if array.shape[1] != feature_count:
        raise ValueError(f"{name} has {array.shape[1]} features, but source expects {feature_count}.")
    return array


def _shift_feature(X: np.ndarray, feature: int | None, shift: float) -> np.ndarray:
    if feature is None:
        return X
    shifted = X.copy()
    with np.errstate(over="ignore"):
        shifted[:, feature] -= shift
    if np.any(~np.isfinite(shifted[:, feature])):
        raise ValueError("The partition shift produces non-finite input values.")
    return shifted


class RevisedFuzzyRuleSVM:
    """A fitted binary predictor that replays an edit on an independent source snapshot.

    `classes_` uses the source class order and `n_features_in_` is the original
    input width. Transform accepts original input columns and returns all
    fitted rule activations, in source order, under the revised partition.
    """

    def __init__(self, source: FuzzyRuleSVM, edit: RuleEdit) -> None:
        _check_source(source)
        if not isinstance(edit, RuleEdit):
            raise TypeError("edit must be a RuleEdit.")
        if edit.source_fingerprint != _fingerprint(source):
            raise ValueError("The edit's source fingerprint does not match the fitted source model.")
        if edit.feature_index is not None:
            slots = _feature_slots(source)
            if edit.feature_index not in slots:
                raise ValueError("The edit's feature_index is not a selected source feature.")
            shifted_anchors = (
                anchor + edit.partition_shift
                for anchor in _anchors(source, slots[edit.feature_index])
            )
            if not all(np.isfinite(anchor) for anchor in shifted_anchors):
                raise ValueError("The partition shift produces non-finite anchors.")
        if edit.rule_index is not None:
            if edit.rule_index not in source.active_rule_indices_:
                raise ValueError("The edit's rule_index is not an active source rule.")
            if not np.isfinite(float(source.coef_[edit.rule_index]) + edit.weight_change):
                raise ValueError("The weight change produces a non-finite coefficient.")
        self._source = deepcopy(source)
        self._edit = edit
        self.n_features_in_ = source.n_features_in_

    @property
    def edit(self) -> RuleEdit:
        """Return the replayed edit."""
        return self._edit

    @property
    def classes_(self) -> np.ndarray:
        """Return fitted classes in source order."""
        return self._source.classes_.copy()

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Return the revised fuzzy-rule activations for X."""
        if self.edit.feature_index is None:
            return self._source.transform(X)
        data = _input_array(X, "X", self.n_features_in_)
        return self._source.transform(_shift_feature(data, self.edit.feature_index, self.edit.partition_shift))

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        """Return signed margins using the fixed source intercept."""
        activations = self.transform(X)
        margins = activations @ self._source.coef_ + self._source.intercept_
        if self.edit.rule_index is not None:
            margins += self.edit.weight_change * activations[:, self.edit.rule_index]
        return margins

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict labels using the source convention for zero margins."""
        labels = self._source.classes_
        return np.where(self.decision_function(X) >= 0.0, labels[1], labels[0])


def apply_rule_edit(source: FuzzyRuleSVM, edit: RuleEdit) -> RevisedFuzzyRuleSVM:
    """Validate and replay a fitted edit without modifying the source model."""
    return RevisedFuzzyRuleSVM(source, edit)


@dataclass(frozen=True)
class RuleEditFit:
    """Result of the bounded search, including ambiguity within and across families.

    `objective` is the selected candidate's total penalized score. `hinge_loss`
    and `alignment_loss` are its unweighted score components. The mappings
    `family_edits` and `family_objectives` contain the best edit and score for
    each family (None when unavailable). `alternative_objective` is the best
    score outside the selected family. `runner_up_edit` and
    `runner_up_objective` may come from any family and are None when there is
    only one candidate. `ambiguous` uses the absolute gap to this runner-up.

    `feature_name` and `old_anchors`/`new_anchors` describe a partition edit.
    `rule_description` and `old_weight`/`new_weight` describe a weight edit.
    The descriptions and values are None for absent components.
    """

    edit: RuleEdit
    estimator: RevisedFuzzyRuleSVM
    objective: float
    hinge_loss: float
    alignment_loss: float
    family_edits: dict[EditFamily, RuleEdit | None]
    family_objectives: dict[EditFamily, float | None]
    alternative_objective: float | None
    runner_up_edit: RuleEdit | None
    runner_up_objective: float | None
    ambiguous: bool
    feature_name: str | None
    old_anchors: tuple[float, float, float] | None
    new_anchors: tuple[float, float, float] | None
    rule_description: str | None
    old_weight: float | None
    new_weight: float | None


def _partition_bounds(value: Any, feature_count: int) -> np.ndarray:
    bounds = np.asarray(value, dtype=object)
    if bounds.ndim == 0:
        return np.full(feature_count, _nonnegative(bounds.item(), "max_partition_shift"))
    if bounds.shape != (feature_count,):
        raise ValueError("max_partition_shift must be a scalar or one bound per input feature.")
    return np.array([_nonnegative(bound, "max_partition_shift") for bound in bounds])


def _partition_menu(
    source: FuzzyRuleSVM,
    paired_source: np.ndarray,
    paired_target: np.ndarray,
    bounds: np.ndarray,
) -> list[tuple[int | None, float]]:
    menu: list[tuple[int | None, float]] = [(None, 0.0)]
    relevant_slots = {
        condition.feature
        for rule_index in source.active_rule_indices_
        for condition in source.rules_[rule_index].conditions
    }
    for feature, slot in sorted(_feature_slots(source).items()):
        if slot not in relevant_slots or bounds[feature] == 0:
            continue
        with np.errstate(over="ignore", invalid="ignore"):
            displacement = float(np.median(paired_target[:, feature] - paired_source[:, feature]))
        if not np.isfinite(displacement):
            raise ValueError("Paired feature displacement must be finite.")
        limit = float(bounds[feature])
        anchors = _anchors(source, slot)
        seen = {anchors}
        for factor in (0.5, 1.0, 1.5):
            shift = float(np.clip(factor * displacement, -limit, limit))
            shifted_anchors = tuple(anchor + shift for anchor in anchors)
            if shifted_anchors not in seen and all(np.isfinite(anchor) for anchor in shifted_anchors):
                menu.append((feature, shift))
                seen.add(shifted_anchors)
    return menu


def _weight_menu(source: FuzzyRuleSVM, limit: float) -> list[tuple[int | None, float]]:
    menu: list[tuple[int | None, float]] = [(None, 0.0)]
    if limit == 0:
        return menu
    for index in source.active_rule_indices_:
        weight = float(source.coef_[index])
        seen = {weight}
        for step in (-limit, -0.5 * limit, 0.5 * limit, limit):
            changed = weight + step
            if np.isfinite(changed) and changed not in seen:
                menu.append((int(index), step))
                seen.add(changed)
    return menu


@dataclass(frozen=True)
class _Candidate:
    feature_index: int | None
    partition_shift: float
    rule_index: int | None
    weight_change: float
    objective: float
    hinge_loss: float
    alignment_loss: float

    @property
    def rank(self) -> tuple[float, int]:
        changes = int(self.feature_index is not None) + int(self.rule_index is not None)
        return self.objective, changes

    def to_edit(self, fingerprint: str) -> RuleEdit:
        return RuleEdit(
            fingerprint, self.feature_index, self.partition_shift,
            self.rule_index, self.weight_change,
        )


def fit_rule_edits(
    source: FuzzyRuleSVM,
    X_target: np.ndarray,
    y_target: np.ndarray,
    *,
    paired_source: np.ndarray | None = None,
    paired_target: np.ndarray | None = None,
    max_partition_shift: float | np.ndarray,
    max_weight_change: float,
    edit_penalty: float = 0.01,
    alignment_weight: float = 1.0,
    ambiguity_tolerance: float = 1e-8,
) -> RuleEditFit:
    """Fit bounded partition and weight edits to a fitted binary FuzzyRuleSVM.

    Labeled target rows and row-aligned source/target pairs may be separate.
    Every matrix must use the source model's original feature order and units.
    Both paired matrices may be omitted when all partition bounds are zero,
    in which case the paired alignment loss is zero. `y_target` uses the
    fitted source labels and may contain a single class.

    Search at most one partition and one source-active rule coefficient, with
    the identity candidate always present. Partition candidates use 0.5, 1,
    and 1.5 times the median paired target-minus-source displacement on a
    feature used by a source-active rule. Each translation is clipped to the
    supplied nonnegative scalar or per-input-feature bound. Weight candidates
    use plus or minus half and all of the nonnegative `max_weight_change`.

    Minimize mean squared hinge loss on labeled target rows plus
    `alignment_weight` times the mean squared activation discrepancy across
    paired rows and source-active rules (zero if there are no active rules),
    plus `edit_penalty` for each changed component. Exact objective ties favor
    fewer changed components and then the first candidate in feature/rule
    index and grid order. The absolute `ambiguity_tolerance` measures how
    close the best competing candidate is, including competitors from the
    same family. These diagnostics describe this candidate search.
    """
    _check_source(source)
    feature_count = source.n_features_in_
    target = _input_array(X_target, "X_target", feature_count)
    labels = np.asarray(y_target, dtype=object)
    if labels.shape != (target.shape[0],):
        raise ValueError("y_target must contain one label per X_target row in a 1D array.")
    positive = labels == source.classes_[1]
    negative = labels == source.classes_[0]
    if not np.all(positive | negative):
        raise ValueError("y_target contains labels absent from the fitted source classes.")
    signed = np.where(positive, 1.0, -1.0)

    bounds = _partition_bounds(max_partition_shift, feature_count)
    weight_limit = _nonnegative(max_weight_change, "max_weight_change")
    penalty = _nonnegative(edit_penalty, "edit_penalty")
    alignment = _nonnegative(alignment_weight, "alignment_weight")
    tolerance = _nonnegative(ambiguity_tolerance, "ambiguity_tolerance")

    fingerprint = _fingerprint(source)
    active = source.active_rule_indices_
    if (paired_source is None) != (paired_target is None):
        raise ValueError("Provide both paired_source and paired_target together.")
    if paired_source is None:
        if np.any(bounds):
            raise ValueError("Partition edits require paired_source and paired_target.")
        reference = pair_target = None
        partitions = [(None, 0.0)]
    else:
        pair_source = _input_array(paired_source, "paired_source", feature_count)
        pair_target = _input_array(paired_target, "paired_target", feature_count)
        if pair_source.shape != pair_target.shape:
            raise ValueError("paired_source and paired_target must have the same number of rows.")
        reference = source.transform(pair_source)[:, active] if active.size else None
        partitions = _partition_menu(source, pair_source, pair_target, bounds)
    weights = _weight_menu(source, weight_limit)
    best_by_family: dict[EditFamily, _Candidate] = {}
    best = runner_up = None

    for feature, shift in partitions:
        activations = source.transform(_shift_feature(target, feature, shift))
        base_margins = activations @ source.coef_ + source.intercept_
        if reference is None or pair_target is None:
            alignment_loss = 0.0
        else:
            paired_activations = source.transform(_shift_feature(pair_target, feature, shift))[:, active]
            alignment_loss = float(np.mean((paired_activations - reference) ** 2))
        for rule, step in weights:
            margins = base_margins if rule is None else base_margins + step * activations[:, rule]
            with np.errstate(over="ignore"):
                hinge_loss = float(np.mean(np.maximum(0.0, 1.0 - signed * margins) ** 2))
            changes = int(feature is not None) + int(rule is not None)
            objective = hinge_loss + alignment * alignment_loss + penalty * changes
            if not np.isfinite(objective):
                raise ValueError("The edit objective overflowed. Use smaller edit bounds or penalties.")
            candidate = _Candidate(feature, shift, rule, step, objective, hinge_loss, alignment_loss)
            family = _edit_family(feature, rule)
            if family not in best_by_family or candidate.rank < best_by_family[family].rank:
                best_by_family[family] = candidate
            if best is None or candidate.rank < best.rank:
                best, runner_up = candidate, best
            elif runner_up is None or candidate.rank < runner_up.rank:
                runner_up = candidate

    assert best is not None  # The identity candidate is always available.
    edit = best.to_edit(fingerprint)
    feature_name = old_anchors = new_anchors = rule_description = old_weight = new_weight = None
    if edit.feature_index is not None:
        slot = _feature_slots(source)[edit.feature_index]
        feature_name = str(source.feature_names_in_[slot])
        old_anchors = _anchors(source, slot)
        low, medium, high = old_anchors
        new_anchors = (low + edit.partition_shift, medium + edit.partition_shift, high + edit.partition_shift)
    if edit.rule_index is not None:
        rule_description = source.rule_to_string(source.rules_[edit.rule_index])
        old_weight = float(source.coef_[edit.rule_index])
        new_weight = old_weight + edit.weight_change
    return RuleEditFit(
        edit=edit,
        estimator=apply_rule_edit(source, edit),
        objective=best.objective,
        hinge_loss=best.hinge_loss,
        alignment_loss=best.alignment_loss,
        family_edits={
            family: best_by_family[family].to_edit(fingerprint) if family in best_by_family else None
            for family in _FAMILIES
        },
        family_objectives={
            family: best_by_family[family].objective if family in best_by_family else None for family in _FAMILIES
        },
        alternative_objective=min(
            (candidate.objective for family, candidate in best_by_family.items() if family != edit.family),
            default=None,
        ),
        runner_up_edit=runner_up.to_edit(fingerprint) if runner_up is not None else None,
        runner_up_objective=runner_up.objective if runner_up is not None else None,
        ambiguous=runner_up is not None and runner_up.objective - best.objective <= tolerance,
        feature_name=feature_name,
        old_anchors=old_anchors,
        new_anchors=new_anchors,
        rule_description=rule_description,
        old_weight=old_weight,
        new_weight=new_weight,
    )
