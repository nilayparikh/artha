"""Short-Term Memory (STM): sessions, taxpayer profile slots, working memory,
conversation buffer, rolling summary, and post-turn updater validation.

Layers:
1. Taxpayer profile state — controlled slots + provenance + override history.
2. Active legal context — working memory (active UIDs/section/mapping,
   last provisos, recent topic) updated deterministically each turn.
3. Conversation buffer — recent verbatim turns + rolling summary compressed
   by the same post-turn ``session_updater_v1`` call when the buffer exceeds
   ``STM_SUMMARY_TRIGGER``.
"""

from __future__ import annotations

import json
import re
import unicodedata
import uuid
from datetime import datetime, timedelta
from typing import Any

from pydantic import Field

from virtual_ca.config import Settings
from virtual_ca.documents.normalize import parse_uid
from virtual_ca.models import (
    ActiveMapping,
    Citation,
    ContextBlock,
    ConversationTurn,
    ProfileSlot,
    SessionState,
    SlotHistoryEntry,
    TaxpayerProfile,
    _Model,
    utcnow,
)
from virtual_ca.storage.protocols import GraphStore, SessionStore

ASSESSEE_VALUES: tuple[str, ...] = (
    "Individual",
    "HUF",
    "Firm",
    "LLP",
    "Company",
    "Trust",
    "AOP/BOI",
    "Non-resident",
    "Other",
)
TAX_REGIME_VALUES: tuple[str, ...] = ("New", "Old", "Unspecified")
RESIDENTIAL_STATUS_VALUES: tuple[str, ...] = ("ROR", "RNOR", "NR")

_YEAR_SLOT_RE = re.compile(r"^(AY|TY)\s+(\d{4})-(\d{2}|\d{4})$")
_EXTRA_KEY_RE = re.compile(r"^[a-z][a-z0-9_]{1,31}$")

_ASSESSEE_ALIASES = {
    "individual": "Individual",
    "huf": "HUF",
    "firm": "Firm",
    "llp": "LLP",
    "company": "Company",
    "trust": "Trust",
    "aop/boi": "AOP/BOI",
    "aop / boi": "AOP/BOI",
    "non-resident": "Non-resident",
    "non resident": "Non-resident",
    "other": "Other",
}
_TAX_REGIME_ALIASES = {"new": "New", "old": "Old", "unspecified": "Unspecified"}
_RESIDENTIAL_ALIASES = {
    "ror": "ROR",
    "resident and ordinarily resident": "ROR",
    "rnor": "RNOR",
    "not ordinarily resident": "RNOR",
    "nr": "NR",
    "non-resident": "NR",
    "non resident": "NR",
}

_ASSESSEE_RE = re.compile(
    r"\b(?:i\s+am|i'm|we\s+are|assessee\s+is|filing\s+as|taxpayer\s+is)\s+"
    r"(?:an?\s+)?(?:\w+\s+){0,2}?"
    r"(?P<value>individual|huf|firm|llp|company|trust|aop\s*/\s*boi|non[\s-]resident)\b",
    re.IGNORECASE,
)
_TAX_REGIME_RE = re.compile(
    r"(?:\b(?P<regime>new|old)\s+(?:tax\s+)?regime\b)|"
    r"(?:\bregime\s*(?:is|:)\s*(?P<regime2>new|old)\b)",
    re.IGNORECASE,
)
_AY_RE = re.compile(
    r"\b(?:AY|TY|assessment\s+year|tax\s+year)\s*[:.]?\s*"
    r"(?P<start>(?:19|20)\d{2})\s*[-\u2013/]\s*(?P<end>\d{2,4})\b",
    re.IGNORECASE,
)
_BARE_YEAR_RE = re.compile(
    r"\bfor\s+(?:the\s+)?(?:AY\s+)?(?P<start>(?:19|20)\d{2})\s*[-\u2013/]\s*(?P<end>\d{2})\b",
    re.IGNORECASE,
)
_RESIDENTIAL_RE = re.compile(
    r"(?:\bresidential\s+status\s*(?:is|:)?\s*"
    r"(?P<value>ROR|RNOR|NR|resident\s+and\s+ordinarily\s+resident|"
    r"not\s+ordinarily\s+resident|non[\s-]resident)\b)|"
    r"(?:\b(?P<acronym>ROR|RNOR)\b)",
    re.IGNORECASE,
)
_TURNOVER_RE = re.compile(
    r"\bturnover\s+(?:is|of|about|around)?\s*(?:rs\.?|₹|inr)?\s*"
    r"(?P<value>[0-9][0-9,]*(?:\.\d+)?\s*(?:crore|lakhs?|millions?|billions?|thousand)?)\b",
    re.IGNORECASE,
)
_BUSINESS_RE = re.compile(
    r"\bbusiness(?:\s+type)?\s+(?:is|:)\s*(?P<value>[A-Za-z][A-Za-z /&.-]{2,39}?)"
    r"(?=[.;,\n]|$)",
    re.IGNORECASE,
)


class ProfileUpdate(_Model):
    """One validated profile slot proposal with evidence."""

    value: str = Field(min_length=1)
    evidence_quote: str = Field(min_length=1)
    confidence: float = Field(ge=0.0, le=1.0)


class SessionUpdaterResponse(_Model):
    """Structured output of ``session_updater_v1``."""

    assessee_type: ProfileUpdate | None = None
    tax_regime: ProfileUpdate | None = None
    assessment_year: ProfileUpdate | None = None
    residential_status: ProfileUpdate | None = None
    extras: dict[str, ProfileUpdate] = Field(default_factory=dict)
    rolling_summary: str | None = None


class RepairResponse(_Model):
    """Structured output of ``answer_repair_v1``."""

    answer: str = Field(min_length=1)


def normalize_match_text(text: str) -> str:
    """Normalize text for evidence-quote matching (NFKC, whitespace, casefold)."""
    normalized = unicodedata.normalize("NFKC", text)
    normalized = re.sub(r"\s+", " ", normalized)
    return normalized.strip().casefold()


def normalize_slot_value(slot: str, value: str) -> str:
    """Normalize a profile slot value to its controlled vocabulary form."""
    cleaned = " ".join(value.strip().split())
    if slot == "assessee_type":
        return _ASSESSEE_ALIASES.get(cleaned.casefold(), cleaned)
    if slot == "tax_regime":
        return _TAX_REGIME_ALIASES.get(cleaned.casefold(), cleaned)
    if slot == "residential_status":
        return _RESIDENTIAL_ALIASES.get(cleaned.casefold(), cleaned.upper())
    if slot == "assessment_year":
        upper = cleaned.upper()
        match = _YEAR_SLOT_RE.fullmatch(upper)
        if match:
            prefix, start, end = match.group(1), match.group(2), match.group(3)
            if len(end) == 4:
                end = end[-2:]
            return f"{prefix} {start}-{end}"
        match = re.fullmatch(r"(\d{4})-(\d{2}|\d{4})", upper)
        if match:
            end = match.group(2)
            return f"AY {match.group(1)}-{end[-2:]}"
        return upper
    return cleaned


def validate_slot_value(slot: str, value: str) -> str | None:
    """Return an error message when ``value`` is invalid for ``slot``."""
    if slot == "assessee_type":
        if value not in ASSESSEE_VALUES:
            return f"invalid assessee_type {value!r}"
        return None
    if slot == "tax_regime":
        if value not in TAX_REGIME_VALUES:
            return f"invalid tax_regime {value!r}"
        return None
    if slot == "residential_status":
        if value not in RESIDENTIAL_STATUS_VALUES:
            return f"invalid residential_status {value!r}"
        return None
    if slot == "assessment_year":
        if not _YEAR_SLOT_RE.fullmatch(value):
            return f"invalid assessment_year {value!r}"
        return None
    if not _EXTRA_KEY_RE.fullmatch(slot):
        return f"invalid extra slot key {slot!r}"
    return None


def _profile_slot(profile: TaxpayerProfile, slot: str) -> ProfileSlot | None:
    if slot == "extras":
        return None
    if slot == "assessee_type":
        return profile.assessee_type
    if slot == "tax_regime":
        return profile.tax_regime
    if slot == "assessment_year":
        return profile.assessment_year
    if slot == "residential_status":
        return profile.residential_status
    return profile.extras.get(slot)


def set_profile_slot(
    state: SessionState,
    slot: str,
    value: str,
    *,
    source_turn: int | None,
    evidence_quote: str | None,
    confidence: float,
    now: datetime | None = None,
) -> bool:
    """Set a profile slot with override history; returns True if the value changed."""
    timestamp = now if now is not None else utcnow()
    normalized = normalize_slot_value(slot, value)
    error = validate_slot_value(slot, normalized)
    if error is not None:
        raise ValueError(error)
    profile = state.profile
    existing = _profile_slot(profile, slot)
    if existing is not None and existing.value == normalized:
        updated = existing.model_copy(
            update={
                "source_turn": source_turn if source_turn is not None else existing.source_turn,
                "evidence_quote": evidence_quote or existing.evidence_quote,
                "confidence": max(existing.confidence, confidence),
                "updated_at": timestamp,
            }
        )
        _store_profile_slot(profile, slot, updated)
        return False
    superseded = list(existing.superseded) if existing is not None else []
    if existing is not None:
        superseded.append(
            SlotHistoryEntry(
                value=existing.value,
                source_turn=existing.source_turn,
                evidence_quote=existing.evidence_quote,
                confidence=existing.confidence,
                updated_at=existing.updated_at,
                superseded_at=timestamp,
            )
        )
    new_slot = ProfileSlot(
        value=normalized,
        source_turn=source_turn,
        evidence_quote=evidence_quote,
        confidence=confidence,
        updated_at=timestamp,
        superseded=superseded,
    )
    _store_profile_slot(profile, slot, new_slot)
    return True


def _store_profile_slot(profile: TaxpayerProfile, slot: str, value: ProfileSlot) -> None:
    if slot in ("assessee_type", "tax_regime", "assessment_year", "residential_status"):
        setattr(profile, slot, value)
    else:
        profile.extras[slot] = value


def profile_to_dict(profile: TaxpayerProfile) -> dict[str, Any]:
    """Serialize the taxpayer profile slots for prompts and deltas."""
    result: dict[str, Any] = {}

    def entry(slot: ProfileSlot) -> dict[str, Any]:
        return {
            "value": slot.value,
            "source_turn": slot.source_turn,
            "evidence_quote": slot.evidence_quote,
            "confidence": slot.confidence,
            "superseded_count": len(slot.superseded),
        }

    for name in ("assessee_type", "tax_regime", "assessment_year", "residential_status"):
        slot = getattr(profile, name)
        if slot is not None:
            result[name] = entry(slot)
    if profile.extras:
        result["extras"] = {key: entry(slot) for key, slot in sorted(profile.extras.items())}
    return result


def apply_profile_update(
    state: SessionState,
    slot: str,
    *,
    value: str,
    evidence_quote: str,
    confidence: float,
    source_turn: int | None,
    now: datetime | None = None,
) -> str | None:
    """Validate and apply one update; returns a warning string when rejected."""
    normalized = normalize_slot_value(slot, value)
    error = validate_slot_value(slot, normalized)
    if error is not None:
        return error
    set_profile_slot(
        state,
        slot,
        normalized,
        source_turn=source_turn,
        evidence_quote=evidence_quote,
        confidence=confidence,
        now=now,
    )
    return None


def extract_profile_regex(text: str) -> dict[str, dict[str, Any]]:
    """Deterministic regex fallback extraction of profile facts from text."""
    found: dict[str, dict[str, Any]] = {}

    def put(slot: str, value: str, raw: str, confidence: float = 0.7) -> None:
        normalized = normalize_slot_value(slot, value)
        if validate_slot_value(slot, normalized) is not None:
            return
        if slot not in found:
            found[slot] = {
                "value": normalized,
                "evidence_quote": raw.strip(),
                "confidence": confidence,
            }

    for match in _ASSESSEE_RE.finditer(text):
        put("assessee_type", match.group("value"), match.group(0))
    for match in _TAX_REGIME_RE.finditer(text):
        regime = match.group("regime") or match.group("regime2")
        put("tax_regime", regime, match.group(0))
    for match in _AY_RE.finditer(text):
        prefix = "TY" if match.group(0).strip().upper().startswith("TY") else "AY"
        start = match.group("start")
        end = match.group("end")[-2:]
        put("assessment_year", f"{prefix} {start}-{end}", match.group(0), 0.75)
    if "assessment_year" not in found:
        for match in _BARE_YEAR_RE.finditer(text):
            put(
                "assessment_year",
                f"AY {match.group('start')}-{match.group('end')[-2:]}",
                match.group(0),
                0.65,
            )
    for match in _RESIDENTIAL_RE.finditer(text):
        raw_value = match.group("value") or match.group("acronym")
        if raw_value:
            put("residential_status", raw_value, match.group(0))
    for match in _TURNOVER_RE.finditer(text):
        value = " ".join(match.group("value").split())
        put("turnover", value, match.group(0), 0.7)
    for match in _BUSINESS_RE.finditer(text):
        value = " ".join(match.group("value").split()).strip(" .")
        if value:
            put("business_type", value, match.group(0), 0.65)
    return found


def apply_regex_profile(
    state: SessionState,
    text: str,
    *,
    source_turn: int | None,
    now: datetime | None = None,
) -> list[str]:
    """Apply deterministic regex profile extraction; returns updated slot names."""
    updates = extract_profile_regex(text)
    applied: list[str] = []
    for slot, payload in updates.items():
        error = apply_profile_update(
            state,
            slot,
            value=payload["value"],
            evidence_quote=payload["evidence_quote"],
            confidence=payload["confidence"],
            source_turn=source_turn,
            now=now,
        )
        if error is None:
            applied.append(slot)
    return applied


def apply_updater_response(
    state: SessionState,
    response: SessionUpdaterResponse,
    *,
    recent_text: str,
    source_turn: int | None,
    min_confidence: float = 0.5,
    warnings: list[str] | None = None,
    now: datetime | None = None,
) -> list[str]:
    """Validate and apply one ``session_updater_v1`` response (evidence-gated)."""
    text_normalized = normalize_match_text(recent_text)
    applied: list[str] = []

    def check(payload: ProfileUpdate) -> str | None:
        if payload.confidence < min_confidence:
            return f"confidence {payload.confidence:.2f} below {min_confidence:.2f}"
        quote = normalize_match_text(payload.evidence_quote)
        if len(quote) < 3:
            return "evidence quote too short"
        if quote not in text_normalized:
            return "evidence quote not found in recent turns"
        return None

    for slot in ("assessee_type", "tax_regime", "assessment_year", "residential_status"):
        payload = getattr(response, slot)
        if payload is None:
            continue
        reason = check(payload)
        if reason is not None:
            if warnings is not None:
                warnings.append(f"{slot} update rejected: {reason}")
            continue
        error = apply_profile_update(
            state,
            slot,
            value=payload.value,
            evidence_quote=payload.evidence_quote,
            confidence=payload.confidence,
            source_turn=source_turn,
            now=now,
        )
        if error is not None:
            if warnings is not None:
                warnings.append(f"{slot} update rejected: {error}")
            continue
        applied.append(slot)

    for raw_key, payload in response.extras.items():
        key = re.sub(r"[^a-z0-9_]+", "_", raw_key.strip().lower()).strip("_")
        if validate_slot_value(key, "x") is not None:
            if warnings is not None:
                warnings.append(f"extra slot {raw_key!r} rejected: invalid key")
            continue
        reason = check(payload)
        if reason is not None:
            if warnings is not None:
                warnings.append(f"extra {key} update rejected: {reason}")
            continue
        error = apply_profile_update(
            state,
            key,
            value=payload.value,
            evidence_quote=payload.evidence_quote,
            confidence=payload.confidence,
            source_turn=source_turn,
            now=now,
        )
        if error is not None:
            if warnings is not None:
                warnings.append(f"extra {key} update rejected: {error}")
            continue
        applied.append(key)
    return applied


def parse_updater_response(text: str) -> SessionUpdaterResponse:
    """Parse strict JSON from a ``session_updater_v1`` response."""
    body = _strip_json_fences(text)
    data: Any = json.loads(body)
    if not isinstance(data, dict):
        raise ValueError("session updater response is not a JSON object")
    return SessionUpdaterResponse.model_validate(data)


def parse_repair_response(text: str) -> RepairResponse:
    """Parse strict JSON from an ``answer_repair_v1`` response."""
    body = _strip_json_fences(text)
    data: Any = json.loads(body)
    if not isinstance(data, dict):
        raise ValueError("repair response is not a JSON object")
    return RepairResponse.model_validate(data)


def _strip_json_fences(text: str) -> str:
    stripped = text.strip()
    if stripped.startswith("```"):
        lines = stripped.splitlines()
        if len(lines) >= 2 and lines[-1].strip().startswith("```"):
            return "\n".join(lines[1:-1]).strip()
    return stripped


class STMService:
    """Session lifecycle, profile/working memory, buffer + rolling summary logic."""

    def __init__(self, store: SessionStore, settings: Settings) -> None:
        self._store = store
        self._settings = settings

    # ------------------------------------------------------------- lifecycle

    def new_session_id(self) -> str:
        return f"sess-{uuid.uuid4().hex[:12]}"

    def create_session(
        self,
        session_id: str | None = None,
        *,
        now: datetime | None = None,
    ) -> SessionState:
        timestamp = now if now is not None else utcnow()
        sid = session_id or self.new_session_id()
        state = SessionState(
            session_id=sid,
            created_at=timestamp,
            updated_at=timestamp,
            expires_at=timestamp + timedelta(hours=self._settings.stm_ttl_hours),
        )
        return state

    def load(self, session_id: str, *, now: datetime | None = None) -> SessionState | None:
        return self._store.load(session_id, now=now)

    def load_or_create(
        self,
        session_id: str | None,
        *,
        now: datetime | None = None,
    ) -> tuple[SessionState, bool]:
        if session_id is not None:
            existing = self._store.load(session_id, now=now)
            if existing is not None:
                return existing, False
        return self.create_session(session_id, now=now), True

    def reset(self, session_id: str) -> bool:
        return self._store.delete(session_id)

    def prune_expired(self, now: datetime | None = None) -> int:
        return self._store.prune_expired(now=now)

    def save(self, state: SessionState) -> None:
        self._store.save(state)

    def touch(self, state: SessionState, *, now: datetime | None = None) -> None:
        timestamp = now if now is not None else utcnow()
        state.updated_at = timestamp
        state.expires_at = timestamp + timedelta(hours=self._settings.stm_ttl_hours)
        state.token_estimate = self.estimate_tokens(state)

    # --------------------------------------------------------------- profile

    def apply_regex_profile(
        self,
        state: SessionState,
        text: str,
        *,
        source_turn: int | None,
        now: datetime | None = None,
    ) -> list[str]:
        return apply_regex_profile(state, text, source_turn=source_turn, now=now)

    def apply_updater_response(
        self,
        state: SessionState,
        response: SessionUpdaterResponse,
        *,
        recent_text: str,
        source_turn: int | None,
        warnings: list[str] | None = None,
        now: datetime | None = None,
    ) -> list[str]:
        return apply_updater_response(
            state,
            response,
            recent_text=recent_text,
            source_turn=source_turn,
            min_confidence=self._settings.llm_min_confidence,
            warnings=warnings,
            now=now,
        )

    # -------------------------------------------------- buffer & summarization

    def append_turn(
        self,
        state: SessionState,
        role: str,
        content: str,
        *,
        cited_uids: list[str] | None = None,
        now: datetime | None = None,
    ) -> ConversationTurn:
        timestamp = now if now is not None else utcnow()
        turn = ConversationTurn(
            turn_index=self.next_turn_index(state),
            role=role,  # type: ignore[arg-type]
            content=content,
            created_at=timestamp,
            cited_uids=list(cited_uids or []),
        )
        state.turns.append(turn)
        state.updated_at = timestamp
        return turn

    @staticmethod
    def next_turn_index(state: SessionState) -> int:
        if state.turns:
            return max(turn.turn_index for turn in state.turns) + 1
        if state.summary_through_turn is not None:
            return state.summary_through_turn + 1
        return 0

    def needs_summary(self, state: SessionState) -> bool:
        return len(state.turns) > self._settings.stm_summary_trigger

    def recent_turns(self, state: SessionState) -> list[ConversationTurn]:
        limit = self._settings.stm_max_turns
        return state.turns[-limit:] if limit > 0 else list(state.turns)

    def older_turns_for_summary(self, state: SessionState) -> list[ConversationTurn]:
        if not self.needs_summary(state):
            return []
        keep = self._settings.stm_max_turns
        return state.turns[:-keep] if keep > 0 else list(state.turns)

    def deterministic_summary(
        self,
        state: SessionState,
        older_turns: list[ConversationTurn],
        *,
        max_chars: int = 1000,
    ) -> str:
        parts: list[str] = []
        if state.rolling_summary:
            parts.append(state.rolling_summary.strip())
        transcript = "; ".join(
            f"{turn.role}: {' '.join(turn.content.split())[:220]}" for turn in older_turns
        )
        if transcript:
            parts.append(transcript)
        combined = " ".join(part for part in parts if part)
        if len(combined) > max_chars:
            combined = combined[: max_chars - 3].rstrip() + "..."
        return combined

    def apply_rolling_summary(
        self,
        state: SessionState,
        summary: str,
        *,
        older_turns: list[ConversationTurn],
        now: datetime | None = None,
    ) -> None:
        timestamp = now if now is not None else utcnow()
        if summary.strip():
            state.rolling_summary = summary.strip()
        if older_turns:
            state.summary_through_turn = max(turn.turn_index for turn in older_turns)
            older_indices = {turn.turn_index for turn in older_turns}
            state.turns = [turn for turn in state.turns if turn.turn_index not in older_indices]
        state.updated_at = timestamp

    def updater_payload(
        self,
        state: SessionState,
        *,
        summary_required: bool,
    ) -> dict[str, Any]:
        recent = self.recent_turns(state)
        older = self.older_turns_for_summary(state) if summary_required else []
        return {
            "current_profile": profile_to_dict(state.profile),
            "existing_summary": state.rolling_summary,
            "recent_turns": [
                {"turn_index": turn.turn_index, "role": turn.role, "content": turn.content}
                for turn in recent
            ],
            "older_turns_to_summarize": [
                {"turn_index": turn.turn_index, "role": turn.role, "content": turn.content}
                for turn in older
            ]
            if summary_required
            else [],
            "summary_required": summary_required,
        }

    def recent_text(self, state: SessionState) -> str:
        return "\n".join(f"{turn.role}: {turn.content}" for turn in state.turns)

    # ---------------------------------------------------------- working memory

    def update_working_memory(
        self,
        state: SessionState,
        *,
        question: str,
        blocks: list[ContextBlock],
        citations: list[Citation],
        graph: GraphStore,
        now: datetime | None = None,
    ) -> None:
        timestamp = now if now is not None else utcnow()
        context = state.active_context
        cited_uids = [citation.uid for citation in citations]
        block_uids = [block.uid for block in blocks]
        ordered: list[str] = []
        for uid in [*cited_uids, *block_uids]:
            if uid not in ordered:
                ordered.append(uid)
        active_uids = ordered[:20]
        context.active_uids = active_uids

        section_uid: str | None = None
        for uid in [*cited_uids, *block_uids]:
            parsed = parse_uid(uid)
            if parsed is not None and parsed[1] == "SEC" and _graph_chunk_or_node(graph, uid):
                section_uid = uid
                break
        for block in blocks:
            if block.entity_type == "section":
                section_uid = block.uid
                break
        if section_uid is not None:
            context.active_section = section_uid

        # Active mapping inferred from MAPS_FROM edges of the active section.
        context.active_mapping = _active_mapping_for(graph, context.active_section)

        # Provisos ordered naturally (graph CONTAINS children when available).
        provisos = self._ordered_provisos(graph, context.active_section, blocks, cited_uids)
        if provisos:
            context.last_provisos = provisos
        elif context.active_section is not None and section_uid is not None:
            context.last_provisos = []

        context.recent_topic = " ".join(question.split())[:120]
        context.updated_at = timestamp
        state.updated_at = timestamp

    @staticmethod
    def _ordered_provisos(
        graph: GraphStore,
        active_section: str | None,
        blocks: list[ContextBlock],
        cited_uids: list[str],
    ) -> list[str]:
        explicit: list[str] = []
        for uid in [*cited_uids, *(block.uid for block in blocks)]:
            parsed = parse_uid(uid)
            if parsed is not None and parsed[1] == "PROV" and uid not in explicit:
                explicit.append(uid)
        if active_section is not None:
            edges = graph.edges_of(active_section, direction="out", edge_types={"CONTAINS"})
            graph_provisos: list[str] = []
            for edge in edges:
                parsed = parse_uid(edge.target_uid)
                if parsed is not None and parsed[1] == "PROV":
                    graph_provisos.append(edge.target_uid)
            if graph_provisos:
                return _sort_proviso_uids(graph_provisos)
        return _sort_proviso_uids(explicit)

    # ------------------------------------------------------------- formatting

    def format_context(self, state: SessionState) -> str:
        """Render the STM prompt section (profile + summary + working memory + turns)."""
        lines: list[str] = ["### Taxpayer profile"]
        profile_entries = profile_to_dict(state.profile)
        if not profile_entries:
            lines.append("- (no profile facts recorded yet)")
        else:
            for slot in ("assessee_type", "tax_regime", "assessment_year", "residential_status"):
                entry = profile_entries.get(slot)
                if entry is not None:
                    lines.append(_format_profile_entry(slot, entry))
            extras = profile_entries.get("extras") or {}
            for key, entry in extras.items():
                lines.append(_format_profile_entry(f"extras.{key}", entry))

        if state.rolling_summary:
            lines.append("")
            lines.append("### Rolling summary of earlier turns")
            lines.append(state.rolling_summary)

        context = state.active_context
        lines.append("")
        lines.append("### Active legal context (working memory)")
        if context.active_section:
            lines.append(f"- active_section: {context.active_section}")
        if context.active_mapping is not None:
            mapping = context.active_mapping
            old_text = ", ".join(mapping.old_uids) if mapping.old_uids else "(none)"
            lines.append(
                f"- active_mapping: {mapping.new_uid} -> {old_text} "
                f"({mapping.mapping_type or 'unspecified'})"
            )
        if context.last_provisos:
            lines.append(f"- last_provisos: {', '.join(context.last_provisos)}")
        if context.active_uids:
            lines.append(f"- active_uids: {', '.join(context.active_uids)}")
        if context.recent_topic:
            lines.append(f"- recent_topic: {context.recent_topic}")

        lines.append("")
        lines.append("### Recent conversation turns")
        turns = self.recent_turns(state)
        if not turns:
            lines.append("- (none)")
        else:
            for turn in turns:
                content = " ".join(turn.content.split())
                if len(content) > 1200:
                    content = content[:1197] + "..."
                lines.append(f"- turn {turn.turn_index} {turn.role}: {content}")
        return "\n".join(lines)

    def estimate_tokens(self, state: SessionState) -> int:
        text = (
            (state.rolling_summary or "")
            + "\n"
            + "\n".join(turn.content for turn in self.recent_turns(state))
        )
        return int(len(text) / 4)


def _format_profile_entry(slot: str, entry: dict[str, Any]) -> str:
    details: list[str] = []
    if entry.get("source_turn") is not None:
        details.append(f"turn {entry['source_turn']}")
    if entry.get("confidence") is not None:
        details.append(f"confidence {float(entry['confidence']):.2f}")
    if entry.get("evidence_quote"):
        details.append(f'evidence: "{entry["evidence_quote"]}"')
    suffix = f" ({', '.join(details)})" if details else ""
    return f"- {slot}: {entry['value']}{suffix}"


def _graph_chunk_or_node(graph: GraphStore, uid: str) -> bool:
    return graph.get_node(uid) is not None


def _active_mapping_for(graph: GraphStore, active_section: str | None) -> ActiveMapping | None:
    if active_section is None:
        return None
    edges = graph.edges_of(active_section, direction="both", edge_types={"MAPS_FROM"})
    if not edges:
        return None
    parsed_active = parse_uid(active_section)
    active_statute = parsed_active[0] if parsed_active is not None else ""
    new_uid: str | None = None
    old_uids: list[str] = []
    mapping_type: str | None = None
    for edge in edges:
        props = edge.properties
        edge_type = props.get("mapping_type")
        if active_statute in ("ITA_2025", "ITR_2026") and edge.source_uid == active_section:
            new_uid = active_section
            if edge.target_uid not in old_uids:
                old_uids.append(edge.target_uid)
        elif edge.target_uid == active_section:
            new_uid = edge.source_uid
            if active_section not in old_uids:
                old_uids.append(active_section)
        else:
            # Unknown statute direction: fall back to edge direction (new -> old).
            new_uid = edge.source_uid
            if edge.target_uid not in old_uids:
                old_uids.append(edge.target_uid)
        if mapping_type is None and isinstance(edge_type, str):
            mapping_type = edge_type
    if new_uid is None:
        return None
    return ActiveMapping(
        new_uid=new_uid,
        old_uids=old_uids,
        mapping_type=mapping_type,  # type: ignore[arg-type]
    )


def _sort_proviso_uids(uids: list[str]) -> list[str]:
    def key(uid: str) -> tuple[int, str, str]:
        parsed = parse_uid(uid)
        norm = parsed[2] if parsed is not None else uid
        # norm looks like "<section>-<anchor>"; sort section numerically then anchor.
        section_part, _, anchor = norm.partition("-")
        digits = re.match(r"\d+", section_part)
        number = int(digits.group()) if digits else 0
        anchor_digits = re.match(r"\d+", anchor)
        anchor_number = int(anchor_digits.group()) if anchor_digits else 0
        return number, f"{anchor_number:06d}", uid

    return sorted(dict.fromkeys(uids), key=key)
