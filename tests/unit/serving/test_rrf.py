"""RRF fusion + soft applicability boost tests (no hard LLM-derived filters)."""

from __future__ import annotations

import pytest

from virtual_ca.models import Applicability, ChunkMetadata, ProfileSlot, TaxpayerProfile
from virtual_ca.serving.rrf import (
    CATEGORY_BOOST,
    REGIME_BOOST,
    FusedCandidate,
    applicability_boost,
    boosted_score,
    rrf_fuse,
    soft_boost_candidates,
)


def test_rrf_formula_and_k60() -> None:
    fused = rrf_fuse({"vector": ["a", "b"], "fts": ["b", "c"]}, k=60)
    assert fused["a"] == pytest.approx(1 / 61)
    assert fused["b"] == pytest.approx(1 / 62 + 1 / 61)
    assert fused["c"] == pytest.approx(1 / 62)
    # sorted descending
    assert list(fused) == ["b", "a", "c"]


def test_rrf_duplicate_in_single_ranking_counts_once() -> None:
    fused = rrf_fuse([["a", "a", "b"]], k=60)
    assert fused["a"] == pytest.approx(1 / 61)
    assert fused["b"] == pytest.approx(1 / 62)


def test_rrf_weights_and_validation() -> None:
    fused = rrf_fuse({"vector": ["a"], "fts": ["b"]}, k=60, weights={"vector": 2.0, "fts": 1.0})
    assert fused["a"] == pytest.approx(2 / 61)
    assert fused["b"] == pytest.approx(1 / 61)
    with pytest.raises(ValueError, match="positive"):
        rrf_fuse([["a"]], k=0)


def test_soft_boost_matches_profile_and_never_negative() -> None:
    metadata = ChunkMetadata(
        applicability=Applicability(
            assessment_year="AY 2026-27",
            taxpayer_categories=["Individual"],
            regime="new",
        )
    )
    profile = TaxpayerProfile(
        assessee_type=ProfileSlot(value="Individual", confidence=0.9),
        tax_regime=ProfileSlot(value="New", confidence=0.9),
        assessment_year=ProfileSlot(value="AY 2026-27", confidence=0.9),
    )
    boost = applicability_boost(metadata, profile)
    assert boost == pytest.approx(CATEGORY_BOOST + REGIME_BOOST + 0.05)
    assert applicability_boost(metadata, None) == 0.0

    mismatch = TaxpayerProfile(
        assessee_type=ProfileSlot(value="Company", confidence=0.9),
        tax_regime=ProfileSlot(value="Old", confidence=0.9),
        assessment_year=ProfileSlot(value="AY 2025-26", confidence=0.9),
    )
    assert applicability_boost(metadata, mismatch) == 0.0


def test_soft_boost_unspecified_category_gets_small_boost() -> None:
    metadata = ChunkMetadata(applicability=Applicability())
    profile = TaxpayerProfile(assessee_type=ProfileSlot(value="Trust", confidence=0.8))
    boost = applicability_boost(metadata, profile)
    assert 0.0 < boost < CATEGORY_BOOST


def test_soft_boost_reranks_without_dropping_candidates() -> None:
    metadata = {
        "matched": ChunkMetadata(
            applicability=Applicability(taxpayer_categories=["Individual"], regime="new")
        ),
        "mismatch": ChunkMetadata(
            applicability=Applicability(taxpayer_categories=["Company"], regime="old")
        ),
    }
    # Small base gap: matched at rank 3, mismatch at rank 2 across one list.
    rankings = ["mismatch", "other", "matched"]
    fused = rrf_fuse({"fts": rankings}, k=60)
    candidates = [
        FusedCandidate(uid=uid, score=score, rrf_score=score) for uid, score in fused.items()
    ]
    profile = TaxpayerProfile(
        assessee_type=ProfileSlot(value="Individual", confidence=0.9),
        tax_regime=ProfileSlot(value="New", confidence=0.9),
    )
    reranked = soft_boost_candidates(candidates, metadata, profile)
    uids = [candidate.uid for candidate in reranked]
    assert "matched" in uids  # nothing dropped
    assert "mismatch" in uids
    assert "other" in uids
    assert uids.index("matched") < uids.index("mismatch")
    matched = next(c for c in reranked if c.uid == "matched")
    mismatch = next(c for c in reranked if c.uid == "mismatch")
    assert matched.boost > mismatch.boost == 0.0
    assert matched.score == pytest.approx(boosted_score(matched.rrf_score, matched.boost))


def test_boost_is_multiplicative_and_non_negative() -> None:
    assert boosted_score(0.1, 0.2) == pytest.approx(0.12)
    assert boosted_score(0.1, -5.0) == pytest.approx(0.1)
