"""Short-Term Memory tests: profile slots, overrides, evidence gates, summary,
working memory, session isolation/TTL, context formatting."""

from __future__ import annotations

from datetime import timedelta
from pathlib import Path

import pytest
from pydantic import ValidationError

from tests.unit.serving.helpers import make_settings
from virtual_ca.models import (
    ActiveLegalContext,
    Citation,
    ContextBlock,
    GraphEdge,
    GraphNode,
    SessionState,
    utcnow,
)
from virtual_ca.serving.stm import (
    SessionUpdaterResponse,
    STMService,
    apply_updater_response,
    extract_profile_regex,
    parse_updater_response,
    set_profile_slot,
    validate_slot_value,
)
from virtual_ca.storage.local.networkx import NetworkXGraphStore
from virtual_ca.storage.local.sessions import InMemorySessionStore, SQLiteSessionStore


def test_regex_profile_extraction_and_validation() -> None:
    extracted = extract_profile_regex(
        "I am an individual under the new regime for AY 2026-27 with turnover of 2 crore. "
        "My residential status is ROR."
    )
    assert extracted["assessee_type"]["value"] == "Individual"
    assert extracted["tax_regime"]["value"] == "New"
    assert extracted["assessment_year"]["value"] == "AY 2026-27"
    assert extracted["turnover"]["value"] == "2 crore"
    assert extracted["residential_status"]["value"] == "ROR"
    for slot, payload in extracted.items():
        assert payload["evidence_quote"]
        assert validate_slot_value(slot, payload["value"]) is None

    assert (
        extract_profile_regex("I am a company in the old regime")["assessee_type"]["value"]
        == "Company"
    )
    assert extract_profile_regex("I am a company in the old regime")["tax_regime"]["value"] == "Old"
    assert validate_slot_value("assessee_type", "Alien") is not None
    assert validate_slot_value("assessment_year", "2026") is not None
    assert validate_slot_value("x", "value") is not None


def test_profile_slot_override_keeps_history() -> None:
    state = SessionState(session_id="s1")
    changed = set_profile_slot(
        state,
        "assessee_type",
        "Individual",
        source_turn=0,
        evidence_quote="I am an individual",
        confidence=0.8,
    )
    assert changed is True
    assert state.profile.assessee_type is not None
    assert state.profile.assessee_type.value == "Individual"
    changed = set_profile_slot(
        state,
        "assessee_type",
        "Company",
        source_turn=2,
        evidence_quote="Actually I am filing as a company",
        confidence=0.9,
    )
    assert changed is True
    slot = state.profile.assessee_type
    assert slot is not None
    assert slot.value == "Company"
    assert slot.source_turn == 2
    assert len(slot.superseded) == 1
    assert slot.superseded[0].value == "Individual"
    assert slot.superseded[0].source_turn == 0
    # Same value updates provenance without adding a superseded entry.
    same = set_profile_slot(
        state,
        "assessee_type",
        "Company",
        source_turn=3,
        evidence_quote="company",
        confidence=0.95,
    )
    assert same is False
    assert len(state.profile.assessee_type.superseded) == 1
    assert state.profile.assessee_type.confidence == 0.95

    # Extras use the same provenance/history behavior.
    set_profile_slot(
        state,
        "turnover",
        "2 crore",
        source_turn=1,
        evidence_quote="turnover 2 crore",
        confidence=0.7,
    )
    set_profile_slot(
        state,
        "turnover",
        "5 crore",
        source_turn=4,
        evidence_quote="turnover 5 crore",
        confidence=0.8,
    )
    assert state.profile.extras["turnover"].value == "5 crore"
    assert state.profile.extras["turnover"].superseded[0].value == "2 crore"


def test_updater_response_evidence_and_vocab_gates() -> None:
    state = SessionState(session_id="s1")
    recent_text = (
        "user: I am an individual. My turnover is 2 crore. I am not sure about the regime.\n"
        "assistant: Noted."
    )
    response = SessionUpdaterResponse.model_validate(
        {
            "assessee_type": {
                "value": "Individual",
                "evidence_quote": "I am an individual",
                "confidence": 0.9,
            },
            "tax_regime": {
                "value": "New",
                "evidence_quote": "new regime",  # not in recent text
                "confidence": 0.9,
            },
            "assessment_year": {
                "value": "AY 2026-27",
                "evidence_quote": "I am an individual",  # quote valid but value unsupported
                "confidence": 0.9,
            },
            "residential_status": {
                "value": "ROR",
                "evidence_quote": "I am an individual",
                "confidence": 0.4,  # below min confidence
            },
            "extras": {
                "Turn Over": {
                    "value": "2 crore",
                    "evidence_quote": "turnover is 2 crore",
                    "confidence": 0.8,
                },
                "bad": {
                    "value": "x",
                    "evidence_quote": "not present quote",
                    "confidence": 0.9,
                },
            },
        }
    )
    warnings: list[str] = []
    applied = apply_updater_response(
        state,
        response,
        recent_text=recent_text,
        source_turn=0,
        min_confidence=0.6,
        warnings=warnings,
    )
    assert state.profile.assessee_type is not None
    assert state.profile.assessee_type.value == "Individual"
    assert state.profile.extras["turn_over"].value == "2 crore"
    # tax_regime quote missing, residential confidence low, bad extra quote missing.
    assert state.profile.tax_regime is None
    assert state.profile.residential_status is None
    assert "bad" not in state.profile.extras
    assert "assessee_type" in applied
    assert "assessment_year" in applied
    assert "turn_over" in applied
    assert "tax_regime" not in applied
    assert any("tax_regime update rejected" in warning for warning in warnings)
    assert any("residential_status update rejected" in warning for warning in warnings)
    assert any("extra bad update rejected" in warning for warning in warnings)

    # Invalid value vocabulary is rejected even with valid evidence.
    invalid = SessionUpdaterResponse.model_validate(
        {
            "assessee_type": {
                "value": "Martian",
                "evidence_quote": "I am an individual",
                "confidence": 0.9,
            }
        }
    )
    warnings = []
    apply_updater_response(
        state, invalid, recent_text=recent_text, source_turn=1, warnings=warnings
    )
    assert state.profile.assessee_type.value == "Individual"
    assert any("assessee_type update rejected" in warning for warning in warnings)


def test_parse_updater_response_strips_fences_and_rejects_extra() -> None:
    parsed = parse_updater_response(
        '```json\n{"assessee_type": {"value": "HUF", "evidence_quote": "we are HUF", '
        '"confidence": 0.8}}\n```'
    )
    assert parsed.assessee_type is not None
    assert parsed.assessee_type.value == "HUF"
    with pytest.raises(ValidationError):
        parse_updater_response('{"bogus": 1}')


def test_rolling_summary_trigger_and_buffer_trimming() -> None:
    settings = make_settings(stm_max_turns=2, stm_summary_trigger=4)
    service = STMService(InMemorySessionStore(), settings)
    state = service.create_session("s1")
    for index in range(3):
        service.append_turn(state, "user", f"question {index}")
        service.append_turn(state, "assistant", f"answer {index}")
    assert len(state.turns) == 6
    assert service.needs_summary(state) is True
    recent = service.recent_turns(state)
    assert [turn.turn_index for turn in recent] == [4, 5]
    older = service.older_turns_for_summary(state)
    assert [turn.turn_index for turn in older] == [0, 1, 2, 3]
    payload = service.updater_payload(state, summary_required=True)
    assert payload["summary_required"] is True
    assert len(payload["recent_turns"]) == 2
    assert len(payload["older_turns_to_summarize"]) == 4
    fallback = service.deterministic_summary(state, older)
    assert "question 0" in fallback
    service.apply_rolling_summary(
        state, "Earlier turns discussed questions 0-1.", older_turns=older
    )
    assert state.rolling_summary == "Earlier turns discussed questions 0-1."
    assert state.summary_through_turn == 3
    assert [turn.turn_index for turn in state.turns] == [4, 5]
    service.append_turn(state, "user", "next question")
    assert state.turns[-1].turn_index == 6


def test_working_memory_update_and_proviso_ordering() -> None:
    graph = NetworkXGraphStore()
    graph.upsert_nodes(
        [
            GraphNode(uid="ITA_2025:SEC:15", label="Section", properties={"section_number": "15"}),
            GraphNode(
                uid="ITA_2025:PROV:15-1",
                label="SubSection",
                properties={"kind": "proviso", "anchor": "1"},
            ),
            GraphNode(
                uid="ITA_2025:PROV:15-2",
                label="SubSection",
                properties={"kind": "proviso", "anchor": "2"},
            ),
            GraphNode(
                uid="ITA_1961:SEC:15",
                label="Section",
                properties={"stub": True, "has_full_text": False, "section_number": "15"},
            ),
        ]
    )
    graph.upsert_edges(
        [
            GraphEdge(
                source_uid="ITA_2025:SEC:15",
                target_uid="ITA_2025:PROV:15-1",
                edge_type="CONTAINS",
            ),
            GraphEdge(
                source_uid="ITA_2025:SEC:15",
                target_uid="ITA_2025:PROV:15-2",
                edge_type="CONTAINS",
            ),
            GraphEdge(
                source_uid="ITA_2025:SEC:15",
                target_uid="ITA_1961:SEC:15",
                edge_type="MAPS_FROM",
                key="mapping:15",
                properties={"mapping_type": "direct", "raw_reference": "15"},
            ),
        ]
    )
    service = STMService(InMemorySessionStore(), make_settings())
    state = service.create_session("s1")
    section_block = ContextBlock(
        uid="ITA_2025:SEC:15",
        statute_code="ITA_2025",
        entity_type="section",
        title="Deductions",
        markdown_content="Deductions content",
    )
    proviso_block = ContextBlock(
        uid="ITA_2025:PROV:15-2",
        statute_code="ITA_2025",
        entity_type="proviso",
        markdown_content="Second proviso",
    )
    service.update_working_memory(
        state,
        question="What does the second proviso to section 15 say?",
        blocks=[section_block, proviso_block],
        citations=[Citation(uid="ITA_2025:PROV:15-2")],
        graph=graph,
    )
    context = state.active_context
    assert context.active_section == "ITA_2025:SEC:15"
    assert context.last_provisos == ["ITA_2025:PROV:15-1", "ITA_2025:PROV:15-2"]
    assert context.active_uids[0] == "ITA_2025:PROV:15-2"
    assert "ITA_2025:SEC:15" in context.active_uids
    assert context.active_mapping is not None
    assert context.active_mapping.new_uid == "ITA_2025:SEC:15"
    assert context.active_mapping.old_uids == ["ITA_1961:SEC:15"]
    assert context.active_mapping.mapping_type == "direct"
    assert context.recent_topic


def test_session_persistence_isolation_ttl_and_reset(tmp_path: Path) -> None:
    settings = make_settings(stm_ttl_hours=2.0)
    store_path = tmp_path / "sessions.db"
    store = SQLiteSessionStore(store_path)
    service = STMService(store, settings)
    now = utcnow()
    s1 = service.create_session("s1", now=now)
    s2 = service.create_session("s2", now=now)
    set_profile_slot(
        s1,
        "assessee_type",
        "Individual",
        source_turn=0,
        evidence_quote="I am an individual",
        confidence=0.9,
    )
    set_profile_slot(
        s2,
        "assessee_type",
        "Company",
        source_turn=0,
        evidence_quote="I am a company",
        confidence=0.9,
    )
    service.save(s1)
    service.save(s2)
    loaded1 = service.load("s1", now=now)
    loaded2 = service.load("s2", now=now)
    assert loaded1 is not None
    assert loaded2 is not None
    assert loaded1.profile.assessee_type.value == "Individual"
    assert loaded2.profile.assessee_type.value == "Company"
    assert loaded1.expires_at is not None
    assert loaded1.expires_at > now
    # TTL expiry.
    later = now + timedelta(hours=3)
    assert service.load("s1", now=later) is None
    assert service.prune_expired(now=later) == 2
    assert store.list_session_ids() == []
    # Reset deletes a session.
    service.save(s1)
    assert service.reset("s1") is True
    assert service.reset("s1") is False
    store.close()
    # Reopen persistence check.
    store2 = SQLiteSessionStore(store_path)
    service2 = STMService(store2, settings)
    service2.save(s2)
    assert service2.load("s2") is not None
    store2.close()


def test_format_context_contains_profile_summary_and_working_memory() -> None:
    service = STMService(InMemorySessionStore(), make_settings())
    state = service.create_session("s1")
    set_profile_slot(
        state,
        "assessee_type",
        "Individual",
        source_turn=0,
        evidence_quote="I am an individual",
        confidence=0.85,
    )
    state.rolling_summary = "User asked about deductions."
    state.active_context = ActiveLegalContext(
        active_section="ITA_2025:SEC:15",
        last_provisos=["ITA_2025:PROV:15-1", "ITA_2025:PROV:15-2"],
        active_uids=["ITA_2025:SEC:15"],
        recent_topic="second proviso",
    )
    service.append_turn(state, "user", "What does the second proviso say?")
    service.append_turn(state, "assistant", "The second proviso limits the deduction.")
    rendered = service.format_context(state)
    assert "assessee_type: Individual" in rendered
    assert 'evidence: "I am an individual"' in rendered
    assert "Rolling summary of earlier turns" in rendered
    assert "User asked about deductions." in rendered
    assert "active_section: ITA_2025:SEC:15" in rendered
    assert "last_provisos: ITA_2025:PROV:15-1, ITA_2025:PROV:15-2" in rendered
    assert "turn 0 user: What does the second proviso say?" in rendered
    service.touch(state)
    assert state.token_estimate > 0
