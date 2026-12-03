import json
import os
import unittest
from unittest import mock

from receipts.corpus import Chunk, load_corpus
from receipts.llm import AnthropicProvider, FakeProvider, parse_draft
from receipts.pipeline import RAG
from receipts.retrieval import BM25, rrf
from receipts.text import prose_sentences, stem
from receipts.verify import Claim, verify_claim

CORPUS = load_corpus()
RAG_FAKE = RAG(CORPUS, FakeProvider())
CHUNK = Chunk("doc:sec", "doc", "Sec", "The `pass` statement does nothing.\nIt can be used when a\nstatement is required.")


class TextAndCorpus(unittest.TestCase):
    def test_chunk_ids_are_unique_and_readable(self):
        ids = [c.id for c in CORPUS]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertIn("controlflow:pass-statements", ids)

    def test_stem_matches_inflections(self):
        self.assertEqual(stem("generates"), stem("generate"))
        self.assertEqual(stem("raised"), stem("raise"))

    def test_sentences_skip_code(self):
        text = "Some prose sentence that is long enough.\n```\nx = 1  # this is code, not prose\n```"
        self.assertEqual(prose_sentences(text), ["Some prose sentence that is long enough."])


class Retrieval(unittest.TestCase):
    def test_bm25_prefers_matching_chunk(self):
        chunks = [CHUNK, Chunk("doc:other", "doc", "Other", "Dictionaries map keys to values.")]
        scores = BM25(chunks).scores("pass statement")
        self.assertGreater(scores[0], scores[1])

    def test_rrf_rewards_agreement(self):
        fused = rrf([[3.0, 2.0, 1.0], [3.0, 1.0, 2.0]])
        self.assertEqual(max(range(3), key=fused.__getitem__), 0)

    def test_search_finds_the_right_section(self):
        hits = RAG_FAKE.retriever.search("How can I use a list as a queue?", 3)
        self.assertEqual(hits[0].chunk.id, "datastructures:using-lists-as-queues")


class Verifier(unittest.TestCase):
    def test_accepts_verbatim_quote_across_line_breaks(self):
        claim = Claim("It can be used when a statement is required.", "doc:sec",
                      "It can be used when a statement is required.")
        self.assertTrue(verify_claim(claim, {"doc:sec": CHUNK}).ok)

    def test_rejects_fabricated_quote(self):
        claim = Claim("The pass statement raises an error.", "doc:sec", "The pass statement raises an error.")
        self.assertEqual(verify_claim(claim, {"doc:sec": CHUNK}).reason, "quote not found verbatim in source")

    def test_rejects_citation_to_unretrieved_chunk(self):
        claim = Claim("The pass statement does nothing.", "doc:ghost", "The `pass` statement does nothing.")
        self.assertFalse(verify_claim(claim, {"doc:sec": CHUNK}).ok)

    def test_rejects_claim_that_outruns_its_quote(self):
        claim = Claim("Pass speeds up loops dramatically in production servers.", "doc:sec",
                      "The `pass` statement does nothing.")
        self.assertEqual(verify_claim(claim, {"doc:sec": CHUNK}).reason, "claim says more than its quote")


class Pipeline(unittest.TestCase):
    def test_answer_carries_verified_receipts(self):
        answer = RAG_FAKE.ask("What does the pass statement do?")
        self.assertFalse(answer.abstained)
        self.assertTrue(all(c.chunk_id == "controlflow:pass-statements" for c in answer.claims))
        self.assertIn("(verified)", answer.render())

    def test_out_of_scope_abstains(self):
        answer = RAG_FAKE.ask("How do I install packages with conda?")
        self.assertTrue(answer.abstained)
        self.assertIn("I don't have evidence", answer.render())

    def test_deterministic(self):
        q = "When does the else clause of a loop run?"
        self.assertEqual(RAG_FAKE.ask(q).claims, RAG_FAKE.ask(q).claims)


class AnthropicOffline(unittest.TestCase):
    """The real provider is exercised with a stub transport: no network, no key leaves the box."""

    def test_parses_claims_and_sends_model(self):
        sent = {}

        def transport(payload, headers):
            sent.update(payload)
            reply = {"claims": [{"text": "x", "chunk_id": "doc:sec", "quote": "y"}]}
            return {"content": [{"type": "text", "text": json.dumps(reply)}]}

        with mock.patch.dict(os.environ, {"ANTHROPIC_API_KEY": "test-not-a-real-key", "RAG_MODEL": ""}):
            os.environ.pop("RAG_MODEL")
            draft = AnthropicProvider(transport=transport).draft("q", RAG_FAKE.retriever.search("pass", 2))
        self.assertEqual(sent["model"], "claude-haiku-5-5")
        self.assertEqual(draft.claims[0].chunk_id, "doc:sec")

    def test_missing_key_fails_loudly(self):
        with mock.patch.dict(os.environ, {"ANTHROPIC_API_KEY": ""}), self.assertRaises(RuntimeError):
            AnthropicProvider(transport=lambda p, h: {}).draft("q", [])

    def test_malformed_output_becomes_abstention(self):
        self.assertTrue(parse_draft("sure! here is my answer").abstained)
        self.assertTrue(parse_draft('{"abstain": true, "reason": "not in sources"}').abstained)


if __name__ == "__main__":
    unittest.main()
