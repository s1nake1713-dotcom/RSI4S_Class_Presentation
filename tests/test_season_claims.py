"""The reviewer should distinguish a recorded operation from a proposed one."""
import unittest

from research.season_claims import audit


CODE = """def contest(X, y, w, Q):
    from xgboost import XGBClassifier
    model = XGBClassifier(random_state=42)
    model.fit(X, y)
    return model.predict_proba(Q)[:, 1]
"""


def fit(name="XGBClassifier", weighted=False, **params):
    return dict(name=name, method="fit", params=params, sample_weight=weighted, line=4)


class ImplementationEvidence(unittest.TestCase):
    def test_loss_claim_cannot_be_confirmed_by_a_default_fit(self):
        proposal = ("Implementation: Use a custom alignment function based on event weights, "
                    "then apply XGBoost with a custom loss function.")
        report = audit(proposal, CODE, [fit(objective="binary:logistic")])
        self.assertEqual(report["status"], "mismatch")
        self.assertIn("custom loss", report["summary"])
        self.assertEqual(audit(proposal, CODE, [])["status"], "unverified")

    def test_dead_code_and_initialization_are_not_evidence(self):
        code = CODE.replace("    model.fit", "    if False: model = Ridge()\n    model.fit")
        trace = [dict(fit("Ridge"), method="__init__"), fit()]
        self.assertEqual(audit("Fit Ridge.", code, trace)["status"], "mismatch")
        self.assertEqual(audit("Fit Ridge.", code, trace[:1])["status"], "unverified")

    def test_fit_settings(self):
        intent = "Use XGBClassifier with a custom objective and pass sample weights."
        trace = [fit(weighted=True, objective="<callable>")]
        code = CODE.replace("random_state=42", "objective=my_loss").replace(
            "fit(X, y)", "fit(X, y, sample_weight=w)")
        self.assertEqual(audit(intent, code, trace)["status"], "supported")
        trace[0]["sample_weight"] = False
        self.assertEqual(audit(intent, code, trace)["status"], "mismatch")

    def test_prior_failure_negation_metrics_and_examples_do_not_imply_new_claims(self):
        for msg in ["Use weighted significance as the metric.",
                    "We will not use a custom loss.", "Consider Ridge or Lasso.",
                    "Previous Ridge failed. Implementation: Rank the events.",
                    "Expected metric direction: improve using sample weights.",
                    "Use a good model (e.g. Ridge).", "Use sample_weight=None."]:
            self.assertEqual(audit(msg, CODE, [fit()])["status"], "unverified", msg)

    def test_parameters_and_partial_coverage(self):
        trace = [fit("Ridge", alpha=.1, fit_intercept=False)]
        proposal = "Implementation: use Ridge(alpha=1e-1, fit_intercept=False)."
        self.assertEqual(audit(proposal, "", trace)["status"], "supported")
        self.assertEqual(audit("Use Ridge(alpha=0.4)", "", trace)["status"], "mismatch")
        self.assertEqual(audit("Use Ridge(max_iter=50)", "", trace)["status"], "unverified")

    def test_handwritten_loss_cannot_be_ruled_out_by_fit_alone(self):
        code = "def contest(X, y, w, Q):\n    return train_manually(X, y, Q)"
        self.assertEqual(audit("Use a custom loss", code, [fit()])["status"], "unverified")


if __name__ == "__main__":
    unittest.main()
