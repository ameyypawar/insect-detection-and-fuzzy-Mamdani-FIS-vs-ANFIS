"""Mamdani Fuzzy Inference System classifier (One-vs-Rest)."""
import numpy as np
from sklearn.feature_selection import f_classif
from sklearn.cluster import KMeans
import warnings

try:
    import skfuzzy as fuzz
    from skfuzzy import control as ctrl
    HAS_SKFUZZY = True
except ImportError:
    HAS_SKFUZZY = False
    warnings.warn("scikit-fuzzy not available. Using manual fuzzy implementation.")


# ── Manual fuzzy primitives (fallback if skfuzzy fails) ───────────────


def _trimf(x, abc):
    """Triangular membership function."""
    a, b, c = abc
    y = np.zeros_like(x, dtype=np.float64)
    if b > a:
        mask = (x >= a) & (x <= b)
        y[mask] = (x[mask] - a) / (b - a)
    if c > b:
        mask = (x >= b) & (x <= c)
        y[mask] = (c - x[mask]) / (c - b)
    y[x == b] = 1.0
    return y


def _centroid(x, mf):
    """Centroid defuzzification."""
    total = np.sum(x * mf)
    area = np.sum(mf)
    if area < 1e-10:
        return 0.0
    return total / area


class FuzzyClassifierManual:
    """Manual Mamdani FIS when skfuzzy is unavailable."""

    def __init__(self, n_top_features=5, n_rules=10):
        self.n_top_features = n_top_features
        self.n_rules = n_rules
        self.classifiers = {}

    def fit(self, X_train, y_train, n_classes):
        print("  Training Mamdani FIS (manual implementation)...")
        for c in range(n_classes):
            y_bin = (y_train == c).astype(int)
            # Feature selection
            f_scores, _ = f_classif(X_train, y_bin)
            f_scores = np.nan_to_num(f_scores)
            top_idx = np.argsort(f_scores)[-self.n_top_features:]
            X_sel = X_train[:, top_idx]
            pos_data = X_sel[y_bin == 1]

            # MF parameters from percentiles
            mf_params = []
            for j in range(self.n_top_features):
                col = X_sel[:, j]
                lo, med, hi = np.percentile(col, [25, 50, 75])
                mn, mx = col.min(), col.max()
                margin = (mx - mn) * 0.1
                mf_params.append({
                    "range": (mn - margin, mx + margin),
                    "low": (mn - margin, mn - margin, med),
                    "medium": (lo, med, hi),
                    "high": (med, mx + margin, mx + margin),
                })

            # Rules from K-means on positive samples
            n_rules = min(self.n_rules, max(2, len(pos_data)))
            km = KMeans(n_clusters=n_rules, random_state=42, n_init=10)
            km.fit(pos_data)
            centers = km.cluster_centers_

            rules = []
            for center in centers:
                rule = []
                for j in range(self.n_top_features):
                    val = center[j]
                    p = mf_params[j]
                    # Which MF has highest membership?
                    x_pt = np.array([val])
                    memberships = {
                        "low": _trimf(x_pt, p["low"])[0],
                        "medium": _trimf(x_pt, p["medium"])[0],
                        "high": _trimf(x_pt, p["high"])[0],
                    }
                    best = max(memberships, key=memberships.get)
                    rule.append(best)
                rules.append(rule)

            self.classifiers[c] = {
                "top_idx": top_idx,
                "mf_params": mf_params,
                "rules": rules,
            }
            if (c + 1) % 5 == 0:
                print(f"    Trained {c + 1}/{n_classes} FIS")
        print(f"  All {n_classes} FIS trained.")

    def _evaluate_single(self, x, cls_info):
        """Evaluate one FIS for a single sample. Returns score 0-1."""
        top_idx = cls_info["top_idx"]
        mf_params = cls_info["mf_params"]
        rules = cls_info["rules"]
        x_sel = x[top_idx]

        max_strength = 0.0
        for rule in rules:
            strength = 1.0
            for j, mf_name in enumerate(rule):
                val = np.array([x_sel[j]])
                p = mf_params[j]
                membership = _trimf(val, p[mf_name])[0]
                strength *= membership
            max_strength = max(max_strength, strength)
        return max_strength

    def predict(self, X_test):
        predictions = []
        for x in X_test:
            scores = []
            for c in sorted(self.classifiers.keys()):
                score = self._evaluate_single(x, self.classifiers[c])
                scores.append(score)
            predictions.append(np.argmax(scores))
        return np.array(predictions)


class FuzzyClassifierSkfuzzy:
    """Mamdani FIS using scikit-fuzzy (One-vs-Rest)."""

    def __init__(self, n_top_features=5, n_rules=10):
        self.n_top_features = n_top_features
        self.n_rules = n_rules
        self.classifiers = {}

    def fit(self, X_train, y_train, n_classes):
        print("  Training Mamdani FIS (scikit-fuzzy)...")
        for c in range(n_classes):
            y_bin = (y_train == c).astype(int)
            f_scores, _ = f_classif(X_train, y_bin)
            f_scores = np.nan_to_num(f_scores)
            top_idx = np.argsort(f_scores)[-self.n_top_features:]
            X_sel = X_train[:, top_idx]
            pos_data = X_sel[y_bin == 1]

            # Create fuzzy variables
            antecedents = []
            for j in range(self.n_top_features):
                col = X_sel[:, j]
                mn, mx = col.min(), col.max()
                margin = (mx - mn) * 0.1
                universe = np.linspace(mn - margin, mx + margin, 500)
                ant = ctrl.Antecedent(universe, f"feat_{c}_{j}")
                lo, med, hi = np.percentile(col, [25, 50, 75])
                ant["low"] = fuzz.trimf(universe, [mn - margin, mn - margin, med])
                ant["medium"] = fuzz.trimf(universe, [lo, med, hi])
                ant["high"] = fuzz.trimf(universe, [med, mx + margin, mx + margin])
                antecedents.append(ant)

            # Output variable
            out_universe = np.linspace(0, 1, 500)
            consequent = ctrl.Consequent(out_universe, f"score_{c}")
            consequent["low"] = fuzz.trimf(out_universe, [0, 0, 0.5])
            consequent["medium"] = fuzz.trimf(out_universe, [0.25, 0.5, 0.75])
            consequent["high"] = fuzz.trimf(out_universe, [0.5, 1, 1])

            # Rules from K-means
            n_rules = min(self.n_rules, max(2, len(pos_data)))
            km = KMeans(n_clusters=n_rules, random_state=42, n_init=10)
            km.fit(pos_data)

            rules = []
            for center in km.cluster_centers_:
                conditions = []
                for j in range(self.n_top_features):
                    val = center[j]
                    universe = antecedents[j].universe
                    memberships = {
                        "low": fuzz.interp_membership(universe, antecedents[j]["low"].mf, val),
                        "medium": fuzz.interp_membership(universe, antecedents[j]["medium"].mf, val),
                        "high": fuzz.interp_membership(universe, antecedents[j]["high"].mf, val),
                    }
                    best = max(memberships, key=memberships.get)
                    conditions.append(antecedents[j][best])
                combined = conditions[0]
                for cond in conditions[1:]:
                    combined = combined & cond
                rules.append(ctrl.Rule(combined, consequent["high"]))

            if not rules:
                rules.append(ctrl.Rule(antecedents[0]["medium"], consequent["low"]))

            try:
                control_sys = ctrl.ControlSystem(rules)
                sim = ctrl.ControlSystemSimulation(control_sys)
                self.classifiers[c] = {
                    "top_idx": top_idx,
                    "antecedents": antecedents,
                    "sim": sim,
                }
            except Exception as e:
                # Fallback: store None, will score 0 during prediction
                self.classifiers[c] = None
                print(f"    Warning: FIS for class {c} failed: {e}")

            if (c + 1) % 5 == 0:
                print(f"    Trained {c + 1}/{n_classes} FIS")
        print(f"  All {n_classes} FIS trained.")

    def predict(self, X_test):
        predictions = []
        for x in X_test:
            scores = []
            for c in sorted(self.classifiers.keys()):
                info = self.classifiers[c]
                if info is None:
                    scores.append(0.0)
                    continue
                sim = info["sim"]
                top_idx = info["top_idx"]
                try:
                    for j in range(self.n_top_features):
                        ant = info["antecedents"][j]
                        val = float(x[top_idx[j]])
                        val = np.clip(val, ant.universe.min(), ant.universe.max())
                        sim.input[ant.label] = val
                    sim.compute()
                    score = list(sim.output.values())[0]
                    scores.append(score)
                except Exception:
                    scores.append(0.0)
            predictions.append(np.argmax(scores))
        return np.array(predictions)


def create_fuzzy_classifier(n_top_features=5, n_rules=10):
    """Factory: returns the best available fuzzy classifier."""
    if HAS_SKFUZZY:
        return FuzzyClassifierSkfuzzy(n_top_features, n_rules)
    return FuzzyClassifierManual(n_top_features, n_rules)
