# fysvm

[![GitHub Release](https://img.shields.io/github/v/release/sorend/fysvm)](https://github.com/sorend/fysvm/releases)
[![Build Status](https://img.shields.io/github/actions/workflow/status/sorend/fysvm/build.yml?branch=main)](https://github.com/sorend/fysvm/actions/workflows/build.yml)
[![codecov](https://codecov.io/gh/sorend/fysvm/branch/main/graph/badge.svg)](https://codecov.io/gh/sorend/fysvm)

Intrinsically interpretable fuzzy SVM-style classifiers built on scikit-learn.

`fysvm` trains linear max-margin classifiers over fuzzy rule activations instead
of raw feature coordinates. Every learned dimension is a human-readable
linguistic rule such as:

```
IF glucose is high AND bmi is high THEN positive
```

Two classifiers are provided:

- **`FuzzyRuleSVM`** — trains in raw rule activation space; fast and interpretable.
- **`CSRQClassifier`** — trains in the canonical quotient space; solves the
  parameterisation-invariance problem described below.

## Installation

```bash
uv pip install fysvm
```

`CSRQClassifier` requires `sympy` for exact rational arithmetic, which is
included in the default dependencies. The optional Variant B atomic norm
classifier (`QuotientAtomicFuzzySVM`) additionally requires `osqp`:

```bash
uv pip install "fysvm[csrq-atomic]"
```

Requires Python ≥ 3.14.

## Quickstart: `FuzzyRuleSVM`

```python
from fysvm import FuzzyRuleSVM
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split

data = load_breast_cancer()
X_train, X_test, y_train, y_test = train_test_split(
    data.data, data.target, test_size=0.3, random_state=0
)

clf = FuzzyRuleSVM(
    max_rule_length=2,
    max_rules=128,
    penalty="l1",
    feature_names=data.feature_names,
    random_state=0,
)
clf.fit(X_train, y_train)

print(clf.score(X_test, y_test))
```

## How `FuzzyRuleSVM` works

The estimator has three stages:

**1. Fuzzy concepts.** Each numeric feature is summarized by three linguistic
terms — `low`, `medium`, `high` — defined by triangular membership functions
anchored at data quantiles. Every sample gets a membership score in [0, 1] for
each concept.

**2. Rule generation.** All conjunctions of up to `max_rule_length` concepts are
enumerated as candidate rules (e.g. `glucose is high AND bmi is high`).
Candidates are scored by discriminative power and coverage; the top `max_rules`
are kept.

**3. Max-margin learning.** Each sample is mapped to a firing-strength vector
`φ(x) ∈ [0, 1]^K` where entry `k` is the fuzzy AND of the concepts in rule `k`.
A sparse linear SVM is trained on this activation space:

```
f(x) = Σ_k β_k · φ_k(x) + b
```

## Explaining `FuzzyRuleSVM` predictions

Because the decision function is a weighted sum of fuzzy rule firings,
explanations *are* the model computation — no proxy, no approximation.

### Per-sample explanation

```python
explanation = clf.explain(X_test[:1])[0]
```

Returns the bias, the net margin, and the top-contributing rules sorted by
absolute contribution. Each rule has:
- `rule` — a human-readable string like `IF feature is low THEN class_A`
- `firing` — how strongly the sample matches the rule antecedent in [0, 1]
- `weight` — the learned SVM coefficient `β_k`
- `contribution` — `firing × weight`, the rule's impact on the margin

Contributions sum with the bias to the predicted margin:

```python
assert abs(explanation["margin"]
           - (explanation["bias"] + explanation["net_rule_contribution"])) < 1e-12
```

### Directional certificates

A directional certificate gives the fewest available linguistic conditions
under which increasing a feature is guaranteed to raise or lower the fitted
margin. Using the quickstart data and split, we ask when increasing worst
radius from its low anchor to its medium anchor raises the margin.

```python
from fysvm import DirectionalExplainer, FuzzyRuleSVM

clf = FuzzyRuleSVM(
    and_operator="product",
    max_rule_length=2,
    max_rules=128,
    feature_names=data.feature_names,
    random_state=0,
).fit(X_train, y_train)

explainer = DirectionalExplainer(clf)
feature = list(data.feature_names).index("worst radius")
result = explainer.explain(X_test[0], feature=feature, transition=0)
start, end = result.segment
print(f"{result.feature_name}: {float(start):g} -> {float(end):g}")
print(f"Status: {result.status}, direction: {result.direction:+d}")
if result.bound is not None:
    print(f"Minimum signed margin change (rounded): {float(result.bound):.4f}")
for condition in result.conditions:
    print(f"Condition: {condition.name} is {condition.term}")
```

Example output:

```text
worst radius: 10.8265 -> 14.915
Status: certified, direction: +1
Minimum signed margin change (rounded): 0.2685
Condition: worst perimeter is medium
```

In this fit, “medium” worst perimeter spans approximately 83.38 to 137.26.
Throughout that interval, increasing worst radius between the two anchors
raises the margin for the benign class, whatever values the other features
take. The smallest increase for the full move is about 0.2685 margin units.
Dropping the perimeter condition loses the guarantee.

Use the original feature index and input units. Transition `0` moves from low
to medium and `1` from medium to high. Use `explainer.explain_case(X_test[0])`
to query both transitions of every fitted feature. The explainer requires unary
or pairwise product rules and three strictly ordered anchors per fitted feature.

Each condition uses the case's strongest fitted term and the closed interval
where its membership is at least 0.5. A `None` endpoint denotes an unbounded side.
`certified` gives a direction (`+1` or `-1`) for the margin of `clf.classes_[1]`
and an exact positive bound on the magnitude of the full anchor-to-anchor
change. An empty certified context holds for every background. `zero` means
the case effect is within tolerance (default `1e-9`), and `unresolved` means the
available conditions cannot certify the case's direction. The guarantee applies
to the fitted piecewise-linear score over the Cartesian product of the
conditioning intervals and unrestricted features.

### Global rule inspection

```python
for item in clf.support_rules():
    print(item["rule"], item["weight"])
```

Returns rules with non-zero coefficients, sorted by absolute weight.

### Fuzzy concept membership

```python
concepts = clf.concept_memberships(X_test[:1])[0]
# {"glucose": {"low": 0.0, "medium": 0.3, "high": 0.7}, ...}
```

### Fuzzy margin violations

```python
violations = clf.fuzzy_violations(X_test, y_test)
# Each item: {"slack": 0.42, "memberships": {"cleanly_classified": 0.58,
#             "borderline": 0.42, "strong_violation": 0.0}}
```

---

## Adapting a fitted rule classifier to a new instrument

`fit_rule_edits` searches for a small correction to a fitted binary
`FuzzyRuleSVM`. It can translate the low, medium and high anchors of one active
feature together, change one active rule's weight, do both, or leave the model
unchanged. A positive partition shift moves the anchors toward higher readings.

```python
from fysvm import fit_rule_edits

result = fit_rule_edits(
    source,
    X_target_labeled,
    y_target,
    paired_source=X_reference_on_source,
    paired_target=X_reference_on_target,
    max_partition_shift=0.4,
    max_weight_change=0.2,
    edit_penalty=0.01,
)
predictions = result.estimator.predict(X_target_test)
print(result.edit.to_dict())
print(result.family_objectives)
```

Pair the reference rows by specimen ID before calling the function. Every array
must use the original feature order and the same preprocessing fitted on source
data. The paired rows need no labels, and the labeled target rows may be
collected separately. Keep the final test rows separate from both. The partition
bound is in the numeric units seen by the estimator and may be specified per
input feature. Weight bounds are in margin units. For a weight-only fit, set
`max_partition_shift=0` and omit both paired matrices.

The objective adds mean squared hinge loss on target labels, mean squared
disagreement between paired active rule firings, and a penalty for each edit.
`alignment_weight` sets the contribution of the paired agreement term. Setting
it to zero scores candidates using target labels and the penalty. The paired
measurements still define the candidate translations. The fit reports the best
candidate and objective in each available family. `ambiguous` flags a runner-up
within `ambiguity_tolerance` of the selected objective. Treat these as fit scores.
Choose the edit penalty against a tolerable rate of false edits on known unchanged
runs when you have such data. Compare held-out predictions with the unchanged
classifier and with the calibration you would ordinarily use.

Use `apply_rule_edit(source, result.edit)` to replay the same revision. The source
estimator stays intact, and the saved edit document can be restored with
`RuleEdit.from_dict`. A translation can correct a sensor offset. The selected
edit alone does not establish a physical cause.

[Run the instrument transfer example](examples/transfer_rule_edits.py).

## The parameterisation problem

`FuzzyRuleSVM` trains in raw rule activation space with a coefficient-space
norm. This norm is not invariant to the algebraic structure of the rule basis.

When the product t-norm is used with strict triangular anchors, the partition
satisfies two pointwise identities:

```
L_j(x) + M_j(x) + H_j(x) = 1    (Ruspini identity)
L_j(x) · H_j(x) = 0              (orthogonality)
```

These identities generate a polynomial ideal that makes many rule dictionaries
*semantically equivalent*: they span the same hypothesis space. Replacing a
`medium` atom with its equivalent low/high expansion, permuting the rule
ordering, or rescaling atom weights are all parameterisations of the same
function space. Yet the L2 penalty changes with each such reparameterisation,
and the trained model typically changes with it.

**In practice:** two analysts designing semantically equivalent rule grammars
independently — one using explicit `medium` atoms, the other using `low`/`high`
expansions — obtain different trained models under `FuzzyRuleSVM`, even though
their hypothesis spaces are identical. This is a reproducibility and
interpretability artefact.

`CSRQClassifier` eliminates this artefact.

---

## Quickstart: `CSRQClassifier`

```python
from fysvm import CSRQClassifier
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split

data = load_breast_cancer()
X_train, X_test, y_train, y_test = train_test_split(
    data.data, data.target, test_size=0.3, random_state=0
)

clf = CSRQClassifier(
    C=1.0,
    max_rule_length=2,
    feature_names=data.feature_names,
)
clf.fit(X_train, y_train)

print(clf.score(X_test, y_test))
```

## How `CSRQClassifier` works

`CSRQClassifier` constructs the **canonical quotient space** `Q_{d,r}`
explicitly before training. Medium terms are eliminated by exact algebraic
substitution — `M_j → 1 - L_j - H_j` — so the canonical basis contains only
`low` and `high` monomials. Its dimension is:

```
D_{d,r} = Σ_{l=0}^{r} C(d,l) · 2^l
```

strictly smaller than the full grammar size `N_{d,r} = Σ C(d,l) · 3^l`.

A positive-definite degree-weighted metric `G = diag(p_q²)` on this basis
yields a **unique ideal minimiser** that is independent of the rule dictionary
used to construct the training data. Two training modes are available:

- **`complete`** (default) — trains over all `D` canonical coordinates.
  Fully dictionary-invariant: any rule dictionary produces the same solution.
- **`dictionary`** — trains over the exact RREF subspace of a supplied rule
  dictionary. Invariant across all dictionaries with the same semantic span.

Every fitted model is accompanied by an exact certificate `A_D · γ = c`
verified in rational arithmetic, enabling independent audit of semantic
consistency.

## Explaining `CSRQClassifier` predictions

```python
explanation = clf.explain(X_test[:1])[0]
print(explanation["prediction"])
print(explanation["margin"])

for rule in explanation["top_rules"]:
    print(f"{rule['monomial']:40s}  weight={rule['weight']:+.4f}  firing={rule['firing']:.3f}")
```

### Global support rules

```python
for item in clf.support_rules():
    print(item["rule"], item["weight"])
```

### Decoding back to the original grammar

The canonical basis eliminates `medium` atoms for training invariance, but
you can decode the canonical coefficients back to original rule weights at
any time:

```python
decoded = clf.decode(method="minimum_l2")
for atom, weight in zip(decoded["atoms"], decoded["weights"]):
    print(f"{atom}  →  {weight:+.4f}")
```

### Exporting a reproducibility artifact

```python
artifact = clf.export_artifact(X_val=X_test)
# artifact.semantic_equality_certificate.max_abs_residual is the
# exact rational certificate residual (should be 0)
print(artifact.optimization_report.n_iter)
print(artifact.semantic_equality_certificate.is_certified)
```

---

## Dictionary mode: preserving hand-crafted grammars

If you have domain-specific rules that you want to keep intact (including
`medium` atoms), supply them explicitly and use `dictionary` mode:

```python
from fysvm import CSRQClassifier
from fysvm.quotient import RuleAtom
from fysvm.rule_svm import FuzzyRule, RuleCondition

atoms = (
    RuleAtom(FuzzyRule((RuleCondition(0, "high"), RuleCondition(1, "high"))), scale=1.0, cost=1.0),
    RuleAtom(FuzzyRule((RuleCondition(0, "low"),)), scale=1.0, cost=1.0),
    RuleAtom(FuzzyRule((RuleCondition(1, "medium"),)), scale=1.0, cost=1.0),
)

clf = CSRQClassifier(
    semantic_space="dictionary",
    rule_dictionary=atoms,
)
clf.fit(X_train, y_train)
```

The training problem is invariant across any other dictionary that spans the
same semantic subspace (same RREF row space).

---

## API Reference

### `FuzzyRuleSVM` (aliased as `SparseMaxMarginFuzzyRuleMachine`)

| Parameter | Default | Description |
|-----------|---------|-------------|
| `C` | `1.0` | Inverse regularization strength |
| `penalty` | `"l1"` | `"l1"` or `"l2"` SVM penalty |
| `max_rule_length` | `2` | Max conjuncts per rule (≤ n_features) |
| `max_rules` | `256` | Max candidate rules kept |
| `min_rule_coverage` | `0.02` | Minimum fuzzy support for a candidate |
| `and_operator` | `"min"` | `"min"`, `"product"`, or `"softmin"` |
| `feature_names` | `None` | Column names for readable rule strings |
| `class_weight` | `None` | `"balanced"` or dict for imbalanced classes |

### `CSRQClassifier`

| Parameter | Default | Description |
|-----------|---------|-------------|
| `C` | `1.0` | SVM regularization strength |
| `max_rule_length` | `2` | Max degree of canonical monomials |
| `degree_penalty` | `1.0` | Weight increment per extra degree above 1 (η) |
| `intercept_penalty` | `1.0` | Regularization weight for the intercept (p₀ > 0) |
| `semantic_space` | `"complete"` | `"complete"` or `"dictionary"` |
| `rule_dictionary` | `None` | `tuple[RuleAtom, ...]` for dictionary mode |
| `partition_quantiles` | `(0.25, 0.5, 0.75)` | Quantiles for fuzzy partition anchors |
| `feature_names` | `None` | Column names for readable rule strings |
| `class_weight` | `None` | `"balanced"` or dict for imbalanced classes |

See the docstrings for the full parameter list.

## Example notebooks

See the [`examples/`](examples/) directory:

- [`basic_usage.py`](examples/basic_usage.py) — fit, predict, evaluate
- [`explain_predictions.py`](examples/explain_predictions.py) — detailed explanation walkthrough

## Citations

If you use `FuzzyRuleSVM` in published work, please cite:

```bibtex
@article{davidsen2026fuzzy,
  author  = {Davidsen, S. Atmakuri and Padmavathamma, M.},
  title   = {Faithful regularised classification over linguistic fuzzy rule activations},
  journal = {Iranian Journal of Fuzzy Systems},
  volume  = {24},
  number  = {1},
  pages   = {167--187},
  year    = {2027},
  doi     = {10.22111/ijfs.2026.56189.10009},
  url     = {https://doi.org/10.22111/ijfs.2026.56189.10009},
}
```

If you use directional certificates, please also cite:

```bibtex
@unpublished{davidsen2026directional,
  author = {Davidsen, S. A. and Kumari, S. Surya},
  title  = {Shortest Linguistic Conditions for Guaranteed Directions in Fuzzy Rule Classifiers},
  year   = {2026},
  note   = {Under review}
}
```

If you use `CSRQClassifier`, please also cite:

```bibtex
@misc{davidsen2026csrq,
  author = {Davidsen, S. A. and Padmavathamma, M.},
  title  = {Quotient-Invariant Max-Margin Training for Product Fuzzy Rule Classifiers},
  year   = {2026},
  note   = {Accepted}
}
```

If you use `fit_rule_edit`, please also cite:

```bibtex
@misc{davidsen2026recoveringedits,
  author = {Davidsen, S. A. and Sreedevi, E.},
  title  = {Did the Word Change or Did the Rule Change? Recovering Edits in Linguistic Fuzzy Classifiers},
  year   = {2026},
  note   = {Submitted}
}
```
