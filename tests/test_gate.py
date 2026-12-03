"""The CI gate must go red when the verifier is broken. These tests break it on purpose."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from receipts import evaluate
from receipts.llm import FakeProvider
from receipts.pipeline import RAG
from receipts.verify import Claim, Verdict

THRESHOLDS = json.loads(evaluate.THRESHOLDS.read_text(encoding="utf-8"))
CASES = evaluate.load_cases()


class SloppyModel(FakeProvider):
    """Behaves like a real LLM on a bad day: adds one confident, made-up claim per answer."""

    name = "sloppy"

    def draft(self, question, hits):
        draft = super().draft(question, hits)
        if not draft.abstained:
            made_up = "Python guarantees this runs in constant time on every platform."
            draft.claims.append(Claim(made_up, hits[0].chunk.id, made_up))
        return draft


def accept_everything(claim, retrieved):
    return Verdict(claim, True, "ok")


def reject_everything(claim, retrieved):
    return Verdict(claim, False, "broken")


def gate(provider) -> list[str]:
    report = evaluate.run_eval(RAG(provider=provider), CASES)
    return evaluate.check_gate(report["metrics"], THRESHOLDS)


class Gate(unittest.TestCase):
    def test_dataset_shape(self):
        kinds = [c.kind for c in CASES]
        self.assertTrue(30 <= len(CASES) <= 50)
        self.assertEqual(set(kinds), {"answerable", "unanswerable", "trap"})

    def test_current_build_passes(self):
        self.assertEqual(gate(FakeProvider()), [])

    def test_healthy_verifier_filters_a_sloppy_model(self):
        self.assertEqual(gate(SloppyModel()), [])

    def test_verifier_that_accepts_everything_turns_ci_red(self):
        with mock.patch("receipts.verify.verify_claim", accept_everything):
            failures = gate(SloppyModel())
        self.assertTrue(any(f.startswith("faithfulness") for f in failures), failures)

    def test_verifier_that_rejects_everything_turns_ci_red(self):
        with mock.patch("receipts.verify.verify_claim", reject_everything):
            failures = gate(FakeProvider())
        self.assertTrue(any(f.startswith("abstention_accuracy") for f in failures), failures)

    def test_cli_exit_code_is_nonzero_on_failure(self):
        with tempfile.TemporaryDirectory() as out, \
                mock.patch("receipts.verify.verify_claim", reject_everything):
            code = evaluate.main(Path(out), gate=True, provider="fake")
            self.assertIn("Gate: FAIL", (Path(out) / "eval.md").read_text(encoding="utf-8"))
        self.assertEqual(code, 1)


if __name__ == "__main__":
    unittest.main()
