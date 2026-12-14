#!/usr/bin/env python3
"""
CancerCure.live — Daily ClinicalTrials.gov Scout
------------------------------------------------
Queries the official ClinicalTrials.gov REST API v2 for every tracked vaccine
candidate in data/trials.json and applies strict, deterministic scoring rules.

Realism Guardrails:
1. AI (Gemini) NEVER chooses or modifies progress_percent or stage_step.
   Percentages come strictly from deterministic clinical phase/status caps.
2. Automated registry updates are hard-capped at 83%. Moving into Official
   Review (85-95%) or Approved (100%) always requires human-verified FDA/EMA
   filings.
3. If a trial is SUSPENDED, TERMINATED, or WITHDRAWN, the script immediately
   flags a critical halt alert in a Pull Request instead of leaving inflated
   numbers live.
4. Any real clinical change opens a GitHub Pull Request for human review;
   days with zero clinical changes only refresh the site.last_checked timestamp.
"""

from __future__ import annotations

import json
import os
import sys
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

DATA_PATH = Path("data/trials.json")
PR_BODY_PATH = Path("scout_pr_body.md")
CT_API_BASE = "https://clinicaltrials.gov/api/v2/studies"
GEMINI_MODELS = [
    os.environ.get("GEMINI_MODEL", "gemini-3.6-flash").strip() or "gemini-3.6-flash",
    "gemini-3.5-flash",
]
USER_AGENT = "CancerCureLive-Scout/1.0 (+https://cancercure.live)"

HALT_STATUSES = {
    "SUSPENDED",
    "TERMINATED",
    "WITHDRAWN",
    "NO_LONGER_AVAILABLE",
}

# Deterministic ClinicalTrials.gov scoring table.
# Hard cap is 83% from registry telemetry alone; 85-100% requires verified
# FDA/EMA regulatory submission or approval.
PHASE_STATUS_SCORE: dict[str, dict[str, tuple[int, int]]] = {
    "PHASE1": {
        "NOT_YET_RECRUITING": (22, 2),
        "RECRUITING": (28, 2),
        "ENROLLING_BY_INVITATION": (28, 2),
        "ACTIVE_NOT_RECRUITING": (34, 2),
        "COMPLETED": (38, 2),
    },
    "PHASE1_PHASE2": {
        "NOT_YET_RECRUITING": (32, 2),
        "RECRUITING": (38, 2),
        "ENROLLING_BY_INVITATION": (38, 2),
        "ACTIVE_NOT_RECRUITING": (44, 3),
        "COMPLETED": (48, 3),
    },
    "PHASE2": {
        "NOT_YET_RECRUITING": (44, 3),
        "RECRUITING": (50, 3),
        "ENROLLING_BY_INVITATION": (50, 3),
        "ACTIVE_NOT_RECRUITING": (55, 3),
        "COMPLETED": (60, 3),
    },
    "PHASE2_PHASE3": {
        "NOT_YET_RECRUITING": (56, 3),
        "RECRUITING": (62, 3),
        "ENROLLING_BY_INVITATION": (62, 3),
        "ACTIVE_NOT_RECRUITING": (66, 4),
        "COMPLETED": (70, 4),
    },
    "PHASE3": {
        "NOT_YET_RECRUITING": (67, 4),
        "RECRUITING": (72, 4),
        "ENROLLING_BY_INVITATION": (72, 4),
        "ACTIVE_NOT_RECRUITING": (76, 4),
        "COMPLETED": (80, 4),
    },
    "PHASE4": {
        "NOT_YET_RECRUITING": (83, 4),
        "RECRUITING": (83, 4),
        "ENROLLING_BY_INVITATION": (83, 4),
        "ACTIVE_NOT_RECRUITING": (83, 4),
        "COMPLETED": (83, 4),
    },
}

STATUS_LABELS = {
    "NOT_YET_RECRUITING": "Not Yet Recruiting",
    "RECRUITING": "Recruiting",
    "ENROLLING_BY_INVITATION": "Enrolling by Invitation",
    "ACTIVE_NOT_RECRUITING": "Active",
    "COMPLETED": "Completed",
    "SUSPENDED": "Suspended",
    "TERMINATED": "Terminated",
    "WITHDRAWN": "Withdrawn",
    "UNKNOWN": "Status Unverified",
}

PHASE_LABELS = {
    "PHASE1": "Phase 1",
    "PHASE1_PHASE2": "Phase 1/2",
    "PHASE2": "Phase 2",
    "PHASE2_PHASE3": "Phase 2/3",
    "PHASE3": "Phase 3",
    "PHASE4": "Phase 4",
}

AUTO_MAX_PERCENT = 83


def normalize_phase_key(phases: list[str]) -> str:
    cleaned = [p.upper().strip() for p in phases if p]
    if "PHASE4" in cleaned:
        return "PHASE4"
    if "PHASE2" in cleaned and "PHASE3" in cleaned:
        return "PHASE2_PHASE3"
    if "PHASE3" in cleaned:
        return "PHASE3"
    if "PHASE1" in cleaned and "PHASE2" in cleaned:
        return "PHASE1_PHASE2"
    if "PHASE2" in cleaned:
        return "PHASE2"
    if "PHASE1" in cleaned:
        return "PHASE1"
    return "PHASE1"


def compute_deterministic_score(
    phases: list[str], overall_status: str, has_results: bool
) -> tuple[int, int]:
    """Return (progress_percent, stage_step) from official registry fields."""
    status = overall_status.upper().strip()
    if status in HALT_STATUSES:
        return (0, 1)

    phase_key = normalize_phase_key(phases)
    phase_map = PHASE_STATUS_SCORE.get(phase_key, PHASE_STATUS_SCORE["PHASE1"])
    base_pct, stage_step = phase_map.get(status, (phase_map["RECRUITING"][0], phase_map["RECRUITING"][1]))

    # Posted results on a completed study add a modest, realistic +3% bump,
    # strictly capped at AUTO_MAX_PERCENT (83%) until human FDA/EMA verification.
    if status == "COMPLETED" and has_results:
        base_pct = min(AUTO_MAX_PERCENT, base_pct + 3)

    return (min(AUTO_MAX_PERCENT, base_pct), stage_step)


def fetch_clinical_trial(nct_id: str) -> dict[str, Any]:
    url = f"{CT_API_BASE}/{nct_id}"
    req = urllib.request.Request(
        url,
        headers={
            "Accept": "application/json",
            "User-Agent": USER_AGENT,
        },
    )
    with urllib.request.urlopen(req, timeout=25) as resp:
        raw = json.loads(resp.read().decode("utf-8"))

    protocol = raw.get("protocolSection", {})
    status_mod = protocol.get("statusModule", {})
    design_mod = protocol.get("designModule", {})

    return {
        "nct_id": nct_id,
        "overall_status": str(status_mod.get("overallStatus", "UNKNOWN")).upper(),
        "phases": list(design_mod.get("phases", [])),
        "has_results": bool(raw.get("hasResults", False)),
        "last_update_date": (
            status_mod.get("lastUpdatePostDateStruct", {}).get("date") or ""
        ),
        "why_stopped": str(status_mod.get("whyStopped", "")).strip(),
    }


def draft_plain_english_update(
    candidate: dict[str, Any],
    api_info: dict[str, Any],
    change_notes: list[str],
) -> dict[str, str] | None:
    """Ask Gemini ONLY for plain-English text (never percentages or stages)."""
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        return None

    prompt = (
        "You are updating a factual, non-sensationalized clinical cancer vaccine tracker "
        "(CancerCure.live). Write calm, medically responsible plain-English copy based ONLY "
        "on the verified registry change below. Never promise a cure, never exaggerate, and "
        "never invent statistics that are not explicitly given.\n\n"
        f"Cancer Type: {candidate.get('cancer_type')}\n"
        f"Vaccine: {candidate.get('vaccine_name')} ({candidate.get('sponsor')})\n"
        f"NCT ID: {candidate.get('nct_id')}\n"
        f"Previous Headline: {candidate.get('headline')}\n"
        f"Previous Summary: {candidate.get('summary')}\n"
        f"New Official Registry Status: {api_info.get('overall_status')}\n"
        f"New Official Phases: {', '.join(api_info.get('phases', [])) or 'N/A'}\n"
        f"Results Posted on ClinicalTrials.gov: {api_info.get('has_results')}\n"
        f"Why Stopped (if halted): {api_info.get('why_stopped') or 'N/A'}\n"
        f"Detected Changes: {'; '.join(change_notes)}\n\n"
        "Return strict JSON with exactly three string keys:\n"
        '- "headline": 1 short plain-English sentence (max 110 characters).\n'
        '- "summary": 2 concise plain-English sentences preserving verified prior context and reflecting the new status.\n'
        '- "ticker_text": 1 crisp news ticker line (max 110 characters), starting with the cancer type.'
    )

    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {
            "temperature": 0.2,
            "responseMimeType": "application/json",
        },
    }
    body = json.dumps(payload).encode("utf-8")

    for model_id in dict.fromkeys(GEMINI_MODELS):
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{model_id}:generateContent"
        )
        req = urllib.request.Request(
            url,
            data=body,
            method="POST",
            headers={
                "Content-Type": "application/json",
                "x-goog-api-key": api_key,
                "User-Agent": USER_AGENT,
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                result = json.loads(resp.read().decode("utf-8"))
            text = (
                result.get("candidates", [{}])[0]
                .get("content", {})
                .get("parts", [{}])[0]
                .get("text", "")
                .strip()
            )
            if text.startswith("```"):
                text = text.strip("`").lstrip("json").strip()
            parsed = json.loads(text)
            if all(isinstance(parsed.get(k), str) and parsed[k].strip() for k in ("headline", "summary", "ticker_text")):
                return {
                    "headline": parsed["headline"].strip(),
                    "summary": parsed["summary"].strip(),
                    "ticker_text": parsed["ticker_text"].strip(),
                }
        except Exception as exc:
            print(f"[warn] Gemini draft via {model_id} skipped: {exc}", file=sys.stderr)

    return None


def set_github_output(name: str, value: str) -> None:
    gh_out = os.environ.get("GITHUB_OUTPUT")
    if gh_out:
        with open(gh_out, "a", encoding="utf-8") as fh:
            fh.write(f"{name}={value}\n")


def main() -> int:
    if not DATA_PATH.exists():
        print(f"[error] Missing {DATA_PATH}", file=sys.stderr)
        return 1

    data = json.loads(DATA_PATH.read_text(encoding="utf-8"))
    now_utc = datetime.now(timezone.utc)
    now_iso = now_utc.strftime("%Y-%m-%dT%H:%M:%SZ")
    ticker_month = now_utc.strftime("%b %Y")

    candidates = data.get("candidates", [])
    clinical_changes: list[dict[str, Any]] = []
    halt_alerts: list[dict[str, Any]] = []
    errors: list[str] = []

    for cand in candidates:
        nct_id = cand.get("nct_id", "").strip()
        if not nct_id:
            continue

        try:
            api_info = fetch_clinical_trial(nct_id)
        except Exception as exc:
            msg = f"{nct_id} ({cand.get('cancer_type')}): API fetch failed — {exc}"
            print(f"[warn] {msg}", file=sys.stderr)
            errors.append(msg)
            continue

        prev_status = str(cand.get("api_status", "")).upper().strip()
        prev_phases = cand.get("api_phases")
        prev_has_results = cand.get("api_has_results")

        new_status = api_info["overall_status"]
        new_phases = api_info["phases"]
        new_has_results = api_info["has_results"]

        change_notes: list[str] = []
        if prev_status and new_status != prev_status:
            change_notes.append(f"Status changed: `{prev_status}` -> `{new_status}`")
        if prev_phases is not None and new_phases != prev_phases:
            change_notes.append(f"Phases changed: `{prev_phases}` -> `{new_phases}`")
        if prev_has_results is not None and new_has_results != prev_has_results:
            change_notes.append(f"Results posted: `{prev_has_results}` -> `{new_has_results}`")

        # Always keep technical sync metadata current
        cand["api_status"] = new_status
        cand["api_phases"] = new_phases
        cand["api_has_results"] = new_has_results
        if api_info["last_update_date"]:
            cand["api_last_update"] = api_info["last_update_date"]

        is_halted = new_status in HALT_STATUSES
        if not change_notes and not is_halted:
            continue

        old_pct = int(cand.get("progress_percent", 0))
        old_step = int(cand.get("stage_step", 1))
        reg_pct, reg_step = compute_deterministic_score(
            new_phases, new_status, new_has_results
        )

        if is_halted:
            # Never leave an inflated score on a suspended/terminated trial
            cand["progress_percent"] = 0
            cand["stage_step"] = 1
            cand["phase"] = f"Halted ({STATUS_LABELS.get(new_status, new_status)})"
            halt_alerts.append(
                {
                    "nct_id": nct_id,
                    "cancer_type": cand.get("cancer_type"),
                    "vaccine_name": cand.get("vaccine_name"),
                    "status": new_status,
                    "why_stopped": api_info["why_stopped"] or "Not specified on registry",
                    "source_url": cand.get("source_url"),
                }
            )
        else:
            # Keep realistic ceiling (<=83% auto) while preserving manually
            # verified late-stage milestones (e.g. Phase 3 primary endpoint met)
            if reg_pct > old_pct:
                cand["progress_percent"] = reg_pct
                change_notes.append(f"Progress updated: `{old_pct}%` -> `{reg_pct}%`")
            if reg_step > old_step:
                cand["stage_step"] = reg_step

            # Refresh display phase label only when status changed on a non-review trial
            if prev_status and new_status != prev_status and old_step < 5:
                p_label = PHASE_LABELS.get(normalize_phase_key(new_phases), "Clinical Trial")
                s_label = STATUS_LABELS.get(new_status, new_status.title())
                cand["phase"] = f"{p_label} ({s_label})"

        if api_info["last_update_date"]:
            cand["last_milestone_date"] = api_info["last_update_date"]

        # Draft plain-English text via Gemini (optional; never touches numbers)
        draft = draft_plain_english_update(cand, api_info, change_notes)
        if draft:
            cand["headline"] = draft["headline"]
            cand["summary"] = draft["summary"]
            ticker_list = data.setdefault("ticker", [])
            ticker_list.insert(0, {"date": ticker_month, "text": draft["ticker_text"]})
            data["ticker"] = ticker_list[:6]

        clinical_changes.append(
            {
                "nct_id": nct_id,
                "cancer_type": cand.get("cancer_type"),
                "vaccine_name": cand.get("vaccine_name"),
                "old_pct": old_pct,
                "new_pct": cand.get("progress_percent"),
                "notes": change_notes or [f"Trial entered halt status `{new_status}`"],
                "source_url": cand.get("source_url"),
                "ai_drafted": bool(draft),
            }
        )

    # Always stamp last_checked so visitors know the tracker ran today
    data.setdefault("site", {})["last_checked"] = now_iso
    DATA_PATH.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    changed = bool(clinical_changes or halt_alerts)
    set_github_output("clinical_changed", "true" if changed else "false")
    set_github_output("has_halt", "true" if halt_alerts else "false")

    if changed:
        lines = [
            "## Automated ClinicalTrials.gov Scout Report",
            f"**Checked (UTC):** `{now_iso}`",
            "",
        ]
        if halt_alerts:
            lines.append("### CRITICAL: Trial Halt / Termination Detected")
            lines.append(
                "Review immediately before merging. Consider replacing or removing halted candidates per `methodology.html`."
            )
            lines.append("")
            for h in halt_alerts:
                lines.append(
                    f"- **{h['cancer_type']}** (`{h['nct_id']}` — {h['vaccine_name']}): "
                    f"`{h['status']}` — *{h['why_stopped']}* ([Verify]({h['source_url']}))"
                )
            lines.append("")

        lines.append("### Detected Clinical Registry Changes")
        for ch in clinical_changes:
            notes_str = "; ".join(ch["notes"])
            ai_tag = " *(plain-English copy drafted by Gemini — please verify)*" if ch["ai_drafted"] else ""
            lines.append(
                f"- **{ch['cancer_type']}** (`{ch['nct_id']}`): {notes_str} "
                f"| Progress: `{ch['old_pct']}%` -> `{ch['new_pct']}%` "
                f"([ClinicalTrials.gov]({ch['source_url']})){ai_tag}"
            )

        if errors:
            lines.append("")
            lines.append("### Fetch Warnings")
            for e in errors:
                lines.append(f"- {e}")

        lines.append("")
        lines.append(
            "> **Human Verification Checklist:** Click the official ClinicalTrials.gov link(s) above, "
            "confirm the percentage aligns with the 6-stage rubric (max 83% auto; 85–100% requires verified FDA/EMA news), "
            "and click **Merge pull request** to publish to `cancercure.live`."
        )
        PR_BODY_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"[info] Detected {len(clinical_changes)} clinical change(s). PR body written.")
    else:
        print(f"[info] No material clinical changes detected. Refreshed last_checked={now_iso}.")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
