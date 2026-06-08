"""Unit tests for output validation — no LLM or network calls needed."""
import os
os.environ.setdefault("ANTHROPIC_API_KEY", "test-key-not-used")

from app.services.output_validator import validate, _NON_ANSWER_RE


class TestNonAnswerDetection:
    def _sources(self):
        return [{"content": "The sky is blue.", "similarity": 0.8, "bm25_score": 1.0,
                 "in_semantic": True, "in_keyword": True, "filename": "test.txt", "chunk_index": 0}]

    def test_detects_not_found_phrase(self):
        answer = "The document does not contain information about this topic."
        result = validate(answer, self._sources())
        assert result.is_non_answer is True

    def test_detects_cannot_find(self):
        answer = "I cannot find any relevant information in the provided context."
        result = validate(answer, self._sources())
        assert result.is_non_answer is True

    def test_detects_no_information(self):
        answer = "There is no relevant information available in the documents."
        result = validate(answer, self._sources())
        assert result.is_non_answer is True

    def test_normal_answer_not_flagged(self):
        answer = "The sky is blue due to Rayleigh scattering."
        result = validate(answer, self._sources())
        assert result.is_non_answer is False

    def test_partial_match_not_flagged(self):
        # "not" alone shouldn't trigger
        answer = "This is not a simple topic, but the document explains it well."
        result = validate(answer, self._sources())
        assert result.is_non_answer is False


class TestConfidenceLevel:
    def _make_sources(self, similarity=0.8, both=True):
        return [{
            "content": "The capital of France is Paris.",
            "similarity": similarity,
            "bm25_score": 1.5 if both else 0.0,
            "in_semantic": True,
            "in_keyword": both,
            "filename": "facts.txt",
            "chunk_index": 0,
        }]

    def test_no_sources_gives_low(self):
        result = validate("Some answer.", [])
        assert result.confidence == "low"

    def test_non_answer_gives_low(self):
        result = validate("I cannot find this in the documents.", self._make_sources())
        assert result.confidence == "low"

    def test_high_similarity_gives_high_or_medium(self):
        # With high similarity sources and a grounded answer, should be medium or high
        result = validate("The capital of France is Paris.", self._make_sources(similarity=0.9))
        assert result.confidence in ("high", "medium")

    def test_low_similarity_gives_low_or_medium(self):
        result = validate("Some answer.", self._make_sources(similarity=0.1, both=False))
        assert result.confidence in ("low", "medium")


class TestFaithfulnessScore:
    def test_score_is_between_0_and_1(self):
        sources = [{"content": "Paris is the capital of France.", "similarity": 0.9,
                    "bm25_score": 1.0, "in_semantic": True, "in_keyword": True,
                    "filename": "geo.txt", "chunk_index": 0}]
        result = validate("Paris is the capital of France.", sources)
        assert 0.0 <= result.faithfulness_score <= 1.0

    def test_empty_answer_gives_zero(self):
        sources = [{"content": "Something.", "similarity": 0.8, "bm25_score": 0.0,
                    "in_semantic": True, "in_keyword": False, "filename": "f.txt", "chunk_index": 0}]
        result = validate("", sources)
        assert result.faithfulness_score == 0.0

    def test_grounded_answer_scores_higher_than_unrelated(self):
        sources = [{"content": "Machine learning uses gradient descent.",
                    "similarity": 0.85, "bm25_score": 2.0, "in_semantic": True,
                    "in_keyword": True, "filename": "ml.txt", "chunk_index": 0}]
        grounded = validate("Machine learning uses gradient descent to optimise models.", sources)
        unrelated = validate("The weather in Paris is warm in summer.", sources)
        assert grounded.faithfulness_score >= unrelated.faithfulness_score
