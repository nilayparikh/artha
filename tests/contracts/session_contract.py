"""Backend-agnostic SessionStore contract tests (every adapter must pass this suite)."""

from __future__ import annotations

from datetime import timedelta

from virtual_ca.models import (
    ActiveLegalContext,
    ActiveMapping,
    ConversationTurn,
    ProfileSlot,
    SessionState,
    SlotHistoryEntry,
    TaxpayerProfile,
    utcnow,
)
from virtual_ca.storage.protocols import SessionStore


def _state(
    session_id: str = "s1",
    *,
    expires_at: object | None = "future",
) -> SessionState:
    now = utcnow()
    if expires_at == "future":
        expiry = now + timedelta(hours=1)
    elif expires_at == "past":
        expiry = now - timedelta(hours=1)
    else:
        expiry = expires_at  # type: ignore[assignment]
    profile = TaxpayerProfile(
        assessee_type=ProfileSlot(
            value="Individual",
            source_turn=1,
            evidence_quote="I am an individual taxpayer",
            confidence=0.9,
            superseded=[
                SlotHistoryEntry(
                    value="HUF",
                    source_turn=0,
                    confidence=0.4,
                    superseded_at=now,
                )
            ],
        ),
        extras={"turnover": ProfileSlot(value="12 lakh", source_turn=2, confidence=0.8)},
    )
    active = ActiveLegalContext(
        active_uids=["ITA_2025:SEC:80C", "ITA_2025:PROV:80C-1"],
        active_section="80C",
        active_mapping=ActiveMapping(
            new_uid="ITA_2025:SEC:80C",
            old_uids=["ITA_1961:SEC:80C"],
            mapping_type="direct",
        ),
        last_provisos=["ITA_2025:PROV:80C-1"],
        recent_topic="80C deductions",
    )
    return SessionState(
        session_id=session_id,
        expires_at=expiry,  # type: ignore[arg-type]
        profile=profile,
        active_context=active,
        turns=[
            ConversationTurn(turn_index=0, role="user", content="What is section 80C?"),
            ConversationTurn(
                turn_index=1,
                role="assistant",
                content="Deductions [ITA_2025:SEC:80C]",
                cited_uids=["ITA_2025:SEC:80C"],
            ),
        ],
        rolling_summary="user asked about 80C",
        summary_through_turn=1,
        token_estimate=120,
        metadata={"statute": "ITA_2025"},
    )


class SessionStoreContract:
    """Subclasses must provide :meth:`make_store` returning a fresh store."""

    def make_store(self) -> SessionStore:
        raise NotImplementedError

    def test_missing_session_returns_none(self) -> None:
        store = self.make_store()
        assert store.load("nope") is None

    def test_save_load_roundtrip(self) -> None:
        store = self.make_store()
        state = _state()
        store.save(state)
        loaded = store.load("s1")
        assert loaded is not None
        assert loaded.session_id == "s1"
        assert loaded.profile.assessee_type is not None
        assert loaded.profile.assessee_type.value == "Individual"
        assert loaded.profile.assessee_type.superseded[0].value == "HUF"
        assert loaded.profile.extras["turnover"].value == "12 lakh"
        assert loaded.active_context.active_mapping is not None
        assert loaded.active_context.active_mapping.old_uids == ["ITA_1961:SEC:80C"]
        assert [turn.role for turn in loaded.turns] == ["user", "assistant"]
        assert loaded.rolling_summary == "user asked about 80C"
        assert loaded.token_estimate == 120
        assert loaded.expires_at == state.expires_at

    def test_load_returns_isolated_copy(self) -> None:
        store = self.make_store()
        store.save(_state())
        loaded = store.load("s1")
        assert loaded is not None
        assert loaded.profile.assessee_type is not None
        loaded.profile.assessee_type.value = "Company"
        again = store.load("s1")
        assert again is not None
        assert again.profile.assessee_type is not None
        assert again.profile.assessee_type.value == "Individual"

    def test_session_isolation(self) -> None:
        store = self.make_store()
        store.save(_state("s1"))
        store.save(_state("s2"))
        assert {store.load("s1").session_id, store.load("s2").session_id} == {"s1", "s2"}  # type: ignore[union-attr]
        assert sorted(store.list_session_ids()) == ["s1", "s2"]
        store.delete("s1")
        assert store.load("s1") is None
        assert store.load("s2") is not None

    def test_expired_session_returns_none(self) -> None:
        store = self.make_store()
        store.save(_state("s1", expires_at="past"))
        now = utcnow()
        assert store.load("s1", now=now) is None

    def test_prune_expired(self) -> None:
        store = self.make_store()
        store.save(_state("expired", expires_at="past"))
        store.save(_state("alive", expires_at="future"))
        store.save(_state("no-expiry", expires_at=None))
        now = utcnow()
        assert store.prune_expired(now=now) == 1
        assert sorted(store.list_session_ids()) == ["alive", "no-expiry"]

    def test_save_replaces_state(self) -> None:
        store = self.make_store()
        store.save(_state())
        updated = _state()
        updated.rolling_summary = "updated summary"
        updated.token_estimate = 999
        store.save(updated)
        loaded = store.load("s1")
        assert loaded is not None
        assert loaded.rolling_summary == "updated summary"
        assert loaded.token_estimate == 999

    def test_delete_and_clear(self) -> None:
        store = self.make_store()
        store.save(_state("s1"))
        assert store.delete("s1") is True
        assert store.delete("s1") is False
        store.save(_state("s2"))
        store.clear()
        assert store.list_session_ids() == []
