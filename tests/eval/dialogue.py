"""Scripted multi-turn golden dialogue evaluation (STM, citations, mapping flags,
stub disclosure, repair, rolling summary) using offline scripted LLM responses."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from tests.unit.serving.helpers import make_lexical_embeddings, make_serving_llm
from virtual_ca.config import Settings
from virtual_ca.models import Answer, SessionState
from virtual_ca.serving.agent import ServingAgent
from virtual_ca.serving.verifier import has_stub_disclosure
from virtual_ca.storage.factory import Storage

DEFAULT_SCRIPTS_PATH = Path(__file__).resolve().parent / "multi_turn_scripts.json"


@dataclass
class ScriptTurn:
    user: str
    serving_response: str
    updater_response: dict[str, Any] = field(default_factory=dict)
    repair_response: str | None = None
    tool_call: dict[str, Any] | None = None
    expected_citations: list[str] = field(default_factory=list)
    expected_profile: dict[str, str] = field(default_factory=dict)
    expected_extras: dict[str, str] = field(default_factory=dict)
    expected_mapping_status: str | None = None
    expected_stub_disclosure: bool = False
    expected_repairs: int = 0
    follow_up: bool = False
    max_hot_path_llm_calls: int = 2


@dataclass
class DialogueScript:
    id: str
    session_id: str
    turns: list[ScriptTurn]
    description: str = ""
    settings_overrides: dict[str, Any] = field(default_factory=dict)
    expected_final_profile: dict[str, str] = field(default_factory=dict)
    expected_final_extras: dict[str, str] = field(default_factory=dict)
    expected_override_history: dict[str, list[str]] = field(default_factory=dict)
    expected_active_section: str | None = None
    expected_rolling_summary_contains: str | None = None
    expected_turn_indices: list[int] | None = None
    expected_summary_through_turn: int | None = None

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> DialogueScript:
        turns = [ScriptTurn(**turn) for turn in data.get("turns", [])]
        if not turns:
            raise ValueError(f"script {data.get('id')!r} has no turns")
        return cls(
            id=str(data["id"]),
            session_id=str(data.get("session_id") or f"eval-{data['id']}"),
            turns=turns,
            description=str(data.get("description", "")),
            settings_overrides=dict(data.get("settings", {})),
            expected_final_profile=dict(data.get("expected_final_profile", {})),
            expected_final_extras=dict(data.get("expected_final_extras", {})),
            expected_override_history={
                str(key): [str(item) for item in values]
                for key, values in dict(data.get("expected_override_history", {})).items()
            },
            expected_active_section=data.get("expected_active_section"),
            expected_rolling_summary_contains=data.get("expected_rolling_summary_contains"),
            expected_turn_indices=data.get("expected_turn_indices"),
            expected_summary_through_turn=data.get("expected_summary_through_turn"),
        )


@dataclass
class TurnRecord:
    script_id: str
    turn_index: int
    question: str
    answer: str
    verification_passed: bool
    failure_codes: list[str]
    citations: list[str]
    unresolved_citations: list[str]
    llm_calls: int
    repairs: int
    tool_calls: list[str]
    retrieval_seed_uids: list[str]
    expected_citations_ok: bool = True
    follow_up_resolved: bool | None = None
    hot_path_ok: bool = True
    mapping_status_ok: bool | None = None
    stub_disclosure_ok: bool | None = None
    profile_checks: int = 0
    profile_checks_passed: int = 0


@dataclass
class DialogueMetrics:
    scripts: int
    turns: int
    verification_pass_rate: float
    citation_resolution_rate: float
    citations_total: int
    citations_resolved: int
    unsupported_claim_rate: float
    mapping_flag_completeness: float
    mapping_flag_cases: int
    stub_disclosure_accuracy: float
    stub_disclosure_cases: int
    stm_slot_accuracy: float
    stm_slot_checks: int
    stm_slots_correct: int
    follow_up_resolution_accuracy: float
    follow_up_cases: int
    follow_ups_resolved: int
    hot_path_within_budget_rate: float
    max_hot_path_llm_calls: int
    total_repairs: int
    records: list[TurnRecord] = field(default_factory=list)

    @property
    def gate_passed(self) -> bool:
        return (
            self.verification_pass_rate == 1.0
            and self.citation_resolution_rate == 1.0
            and self.unsupported_claim_rate == 0.0
            and self.mapping_flag_completeness == 1.0
            and self.stub_disclosure_accuracy == 1.0
            and self.stm_slot_accuracy >= 0.95
            and self.follow_up_resolution_accuracy >= 0.95
            and self.hot_path_within_budget_rate == 1.0
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "scripts": self.scripts,
            "turns": self.turns,
            "verification_pass_rate": self.verification_pass_rate,
            "citation_resolution_rate": self.citation_resolution_rate,
            "citations_total": self.citations_total,
            "citations_resolved": self.citations_resolved,
            "unsupported_claim_rate": self.unsupported_claim_rate,
            "mapping_flag_completeness": self.mapping_flag_completeness,
            "mapping_flag_cases": self.mapping_flag_cases,
            "stub_disclosure_accuracy": self.stub_disclosure_accuracy,
            "stub_disclosure_cases": self.stub_disclosure_cases,
            "stm_slot_accuracy": self.stm_slot_accuracy,
            "stm_slot_checks": self.stm_slot_checks,
            "stm_slots_correct": self.stm_slots_correct,
            "follow_up_resolution_accuracy": self.follow_up_resolution_accuracy,
            "follow_up_cases": self.follow_up_cases,
            "follow_ups_resolved": self.follow_ups_resolved,
            "hot_path_within_budget_rate": self.hot_path_within_budget_rate,
            "max_hot_path_llm_calls": self.max_hot_path_llm_calls,
            "total_repairs": self.total_repairs,
            "gate_passed": self.gate_passed,
            "turns_detail": [
                {
                    "script_id": record.script_id,
                    "turn_index": record.turn_index,
                    "question": record.question,
                    "verification_passed": record.verification_passed,
                    "failure_codes": record.failure_codes,
                    "citations": record.citations,
                    "unresolved_citations": record.unresolved_citations,
                    "llm_calls": record.llm_calls,
                    "repairs": record.repairs,
                    "tool_calls": record.tool_calls,
                    "follow_up_resolved": record.follow_up_resolved,
                    "mapping_status_ok": record.mapping_status_ok,
                    "stub_disclosure_ok": record.stub_disclosure_ok,
                }
                for record in self.records
            ],
        }


def load_scripts(path: Path | None = None) -> list[DialogueScript]:
    target = path if path is not None else DEFAULT_SCRIPTS_PATH
    data: Any = json.loads(target.read_text(encoding="utf-8"))
    entries = data.get("scripts", []) if isinstance(data, dict) else data
    if not isinstance(entries, list):
        raise ValueError("dialogue scripts must be a list or {'scripts': [...]}")
    return [DialogueScript.from_dict(entry) for entry in entries]


def _question_from_payload(payload: dict[str, Any]) -> str:
    for message in payload.get("messages", []):
        if message.get("role") != "user":
            continue
        content = str(message.get("content", ""))
        if not content.startswith("Tool call budget"):
            return content
    return ""


def _last_user_turn_question(data: dict[str, Any]) -> str:
    turns = data.get("recent_turns")
    if isinstance(turns, list):
        for turn in reversed(turns):
            if isinstance(turn, dict) and turn.get("role") == "user":
                return str(turn.get("content", ""))
    return ""


def _make_script_handler(script: DialogueScript) -> Any:
    turns_by_question = {turn.user: turn for turn in script.turns}
    tool_used: set[str] = set()

    def handler(payload: dict[str, Any], prompt: str, data: dict[str, Any]) -> Any:
        if prompt == "serving_agent_system_v1":
            question = _question_from_payload(payload)
            turn = turns_by_question.get(question)
            if turn is None:
                raise AssertionError(
                    f"unexpected serving question in script {script.id}: {question!r}"
                )
            tool_messages = [
                message for message in payload.get("messages", []) if message.get("role") == "tool"
            ]
            if turn.tool_call is not None and question not in tool_used:
                tool_used.add(question)
                return {
                    "tool_calls": [
                        {
                            "id": f"call_{script.id}_{len(tool_used)}",
                            "name": str(turn.tool_call["name"]),
                            "arguments": dict(turn.tool_call.get("arguments", {})),
                        }
                    ]
                }
            if tool_messages and turn.tool_call is not None:
                # Sanity: tool results carry blocks and has_full_text flags.
                assert "has_full_text" in str(tool_messages[0].get("content", ""))
            return turn.serving_response
        if prompt == "session_updater_v1":
            question = _last_user_turn_question(data)
            turn = turns_by_question.get(question)
            if turn is None:
                raise AssertionError(f"unexpected updater turn in script {script.id}: {question!r}")
            return dict(turn.updater_response)
        if prompt == "answer_repair_v1":
            for turn in script.turns:
                draft = str(data.get("draft_answer", ""))
                if draft == turn.serving_response and turn.repair_response is not None:
                    return {"answer": turn.repair_response}
            raise AssertionError(f"unexpected repair call in script {script.id}")
        raise AssertionError(f"unexpected prompt {prompt}")

    return handler


def _slot_values(state: SessionState) -> tuple[dict[str, str], dict[str, str]]:
    profile: dict[str, str] = {}
    for name in ("assessee_type", "tax_regime", "assessment_year", "residential_status"):
        slot = getattr(state.profile, name)
        if slot is not None:
            profile[name] = slot.value
    extras = {key: slot.value for key, slot in state.profile.extras.items()}
    return profile, extras


def _check_expected_slots(
    state: SessionState,
    expected_profile: dict[str, str],
    expected_extras: dict[str, str],
) -> tuple[int, int]:
    profile, extras = _slot_values(state)
    checks = 0
    passed = 0
    for slot, expected in expected_profile.items():
        checks += 1
        if profile.get(slot) == expected:
            passed += 1
    for key, expected in expected_extras.items():
        checks += 1
        if extras.get(key) == expected:
            passed += 1
    return checks, passed


def _has_expected_mapping_status(answer: str, status: str) -> bool:
    lowered = answer.casefold()
    if status in lowered:
        return True
    synonyms = {
        "split": ("split", "divides", "multiple old", "corresponds to multiple"),
        "merged": ("merged", "combined", "consolidat"),
        "omitted": ("omitted", "no corresponding", "no equivalent"),
    }
    return any(word in lowered for word in synonyms.get(status, (status,)))


async def evaluate_scripts(
    storage: Storage,
    settings: Settings,
    scripts: list[DialogueScript] | None = None,
) -> DialogueMetrics:
    """Run scripted multi-turn dialogues through ``ServingAgent.ask`` and score metrics."""
    selected = scripts if scripts is not None else load_scripts()
    records: list[TurnRecord] = []
    citations_total = 0
    citations_resolved = 0
    answers_total = 0
    answers_passed = 0
    unsupported_answers = 0
    mapping_cases = 0
    mapping_ok = 0
    stub_cases = 0
    stub_ok = 0
    slot_checks = 0
    slot_passed = 0
    followup_cases = 0
    followup_ok = 0
    hot_path_ok = 0
    hot_calls_max = 0
    total_repairs = 0

    for script in selected:
        storage.sessions.delete(script.session_id)
        script_settings = settings.model_copy(
            update={**script.settings_overrides} if script.settings_overrides else {}
        )
        llm = make_serving_llm(script_settings, _make_script_handler(script))
        agent = ServingAgent(
            storage,
            settings=script_settings,
            llm=llm,
            embeddings=make_lexical_embeddings(script_settings),
        )
        try:
            for turn_index, turn in enumerate(script.turns):
                answer: Answer = await agent.ask(turn.user, session_id=script.session_id)
                state = storage.sessions.load(script.session_id)
                citations = [citation.uid for citation in answer.citations]
                context_uids = {block.uid for block in answer.blocks}
                unresolved = [uid for uid in citations if uid not in context_uids]
                citations_total += len(citations)
                citations_resolved += len(citations) - len(unresolved)
                answers_total += 1
                if answer.verification.passed:
                    answers_passed += 1
                else:
                    failure_codes = {failure.code for failure in answer.verification.hard_failures}
                    if failure_codes & {
                        "unknown_citation",
                        "unsupported_plaintext_mention",
                        "no_citation",
                    }:
                        unsupported_answers += 1
                repairs = int(answer.trace.get("repairs", 0))
                total_repairs += repairs
                hot_calls_max = max(hot_calls_max, answer.llm_calls)
                hot_path_ok_flag = answer.llm_calls <= turn.max_hot_path_llm_calls
                if hot_path_ok_flag:
                    hot_path_ok += 1
                expected_citations_ok = all(uid in citations for uid in turn.expected_citations)
                follow_up_resolved: bool | None = None
                if turn.follow_up:
                    followup_cases += 1
                    seed_uids = answer.trace.get("retrieval", {}).get("seed_uids", [])
                    final_uids = answer.trace.get("retrieval", {}).get("final_uids", [])
                    follow_up_resolved = bool(
                        expected_citations_ok
                        and any(
                            uid in seed_uids or uid in final_uids for uid in turn.expected_citations
                        )
                    )
                    if follow_up_resolved:
                        followup_ok += 1

                mapping_status_ok: bool | None = None
                if turn.expected_mapping_status is not None:
                    mapping_cases += 1
                    mapping_status_ok = bool(
                        _has_expected_mapping_status(answer.answer, turn.expected_mapping_status)
                        and answer.verification.checks.get("mapping_flags", False)
                    )
                    if mapping_status_ok:
                        mapping_ok += 1

                stub_disclosure_ok: bool | None = None
                if turn.expected_stub_disclosure:
                    stub_cases += 1
                    stub_disclosure_ok = bool(
                        has_stub_disclosure(answer.answer)
                        and answer.verification.checks.get("stub_disclosure", False)
                    )
                    if stub_disclosure_ok:
                        stub_ok += 1

                profile_checks = 0
                profile_passed = 0
                if state is not None and (turn.expected_profile or turn.expected_extras):
                    profile_checks, profile_passed = _check_expected_slots(
                        state, turn.expected_profile, turn.expected_extras
                    )
                    slot_checks += profile_checks
                    slot_passed += profile_passed

                # Expected repairs are a sanity check (not a gate metric directly).
                if repairs != turn.expected_repairs:
                    raise AssertionError(
                        f"script {script.id} turn {turn_index}: expected {turn.expected_repairs} "
                        f"repair(s), got {repairs}"
                    )
                records.append(
                    TurnRecord(
                        script_id=script.id,
                        turn_index=turn_index,
                        question=turn.user,
                        answer=answer.answer,
                        verification_passed=answer.verification.passed,
                        failure_codes=[
                            failure.code for failure in answer.verification.hard_failures
                        ],
                        citations=citations,
                        unresolved_citations=unresolved,
                        llm_calls=answer.llm_calls,
                        repairs=repairs,
                        tool_calls=[entry["name"] for entry in answer.trace.get("tools", [])],
                        retrieval_seed_uids=list(
                            answer.trace.get("retrieval", {}).get("seed_uids", [])
                        ),
                        expected_citations_ok=expected_citations_ok,
                        follow_up_resolved=follow_up_resolved,
                        hot_path_ok=hot_path_ok_flag,
                        mapping_status_ok=mapping_status_ok,
                        stub_disclosure_ok=stub_disclosure_ok,
                        profile_checks=profile_checks,
                        profile_checks_passed=profile_passed,
                    )
                )
            final_state = storage.sessions.load(script.session_id)
            if final_state is not None:
                if script.expected_final_profile or script.expected_final_extras:
                    profile_checks, profile_passed = _check_expected_slots(
                        final_state, script.expected_final_profile, script.expected_final_extras
                    )
                    slot_checks += profile_checks
                    slot_passed += profile_passed
                for slot_name, expected_superseded in script.expected_override_history.items():
                    slot_checks += 1
                    if slot_name in ("extras",):
                        continue
                    slot = getattr(final_state.profile, slot_name, None)
                    actual_superseded = (
                        [entry.value for entry in slot.superseded if entry.value is not None]
                        if slot is not None
                        else []
                    )
                    if actual_superseded == expected_superseded:
                        slot_passed += 1
                if script.expected_active_section is not None:
                    slot_checks += 1
                    if final_state.active_context.active_section == script.expected_active_section:
                        slot_passed += 1
                if script.expected_rolling_summary_contains is not None:
                    slot_checks += 1
                    summary = final_state.rolling_summary or ""
                    if script.expected_rolling_summary_contains in summary:
                        slot_passed += 1
                if script.expected_turn_indices is not None:
                    slot_checks += 1
                    if [
                        turn.turn_index for turn in final_state.turns
                    ] == script.expected_turn_indices:
                        slot_passed += 1
                if script.expected_summary_through_turn is not None:
                    slot_checks += 1
                    if final_state.summary_through_turn == script.expected_summary_through_turn:
                        slot_passed += 1
        finally:
            await agent.close()

    def ratio(numerator: int, denominator: int, default: float = 1.0) -> float:
        return numerator / denominator if denominator else default

    return DialogueMetrics(
        scripts=len(selected),
        turns=len(records),
        verification_pass_rate=ratio(answers_passed, answers_total),
        citation_resolution_rate=ratio(citations_resolved, citations_total),
        citations_total=citations_total,
        citations_resolved=citations_resolved,
        unsupported_claim_rate=ratio(unsupported_answers, answers_total, 0.0),
        mapping_flag_completeness=ratio(mapping_ok, mapping_cases),
        mapping_flag_cases=mapping_cases,
        stub_disclosure_accuracy=ratio(stub_ok, stub_cases),
        stub_disclosure_cases=stub_cases,
        stm_slot_accuracy=ratio(slot_passed, slot_checks),
        stm_slot_checks=slot_checks,
        stm_slots_correct=slot_passed,
        follow_up_resolution_accuracy=ratio(followup_ok, followup_cases),
        follow_up_cases=followup_cases,
        follow_ups_resolved=followup_ok,
        hot_path_within_budget_rate=ratio(hot_path_ok, len(records)),
        max_hot_path_llm_calls=hot_calls_max,
        total_repairs=total_repairs,
        records=records,
    )


def stub_disclosure_matches(answer: str) -> bool:
    """Public helper mirroring verifier disclosure detection for eval checks."""
    return has_stub_disclosure(answer)


__all__ = [
    "DialogueMetrics",
    "DialogueScript",
    "ScriptTurn",
    "TurnRecord",
    "evaluate_scripts",
    "load_scripts",
    "stub_disclosure_matches",
]
