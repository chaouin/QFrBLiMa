#!/usr/bin/env python3
"""Recover explicitly stated preferences from failed QFrBLiMa judgments.

Version 2: supports complementary FI labels and repeated identical judgments.
Only preferences are recovered; evidence spans and other linguistic fields
are not repaired. Original results and version-1 recovery outputs are preserved.
No reference label is used to select a recovered preference.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import pandas as pd

PREFS = {
    "A_MUCH_MORE_FQ", "A_SLIGHTLY_MORE_FQ", "EQUIVALENT",
    "B_SLIGHTLY_MORE_FQ", "B_MUCH_MORE_FQ",
}
ALIASES = {
    "EQUIVALENCE": "EQUIVALENT",
    "EQUIVALENTEQUIVALENT": "EQUIVALENT",
}
FI_ALIASES = {
    "A_MUCH_MORE_FI": "B_MUCH_MORE_FQ",
    "A_SLIGHTLY_MORE_FI": "B_SLIGHTLY_MORE_FQ",
    "B_MUCH_MORE_FI": "A_MUCH_MORE_FQ",
    "B_SLIGHTLY_MORE_FI": "A_SLIGHTLY_MORE_FQ",
}

# Count every matching key, including keys with malformed values, to avoid
# accepting a valid occurrence while silently ignoring an ambiguous one.
JID_KEY = re.compile(r"""["']judgment_id["']\s*:\s*""")
PREF_KEY = re.compile(r"""["']overall_preference["']\s*:\s*""")
QUOTED = re.compile(r"""(?:"([^"\\]*)"|'([^'\\]*)')""")
BARE_PREF = re.compile(r"[A-Za-z0-9_+-]+")


def values(raw, key, allow_bare=False):
    out = []
    for match in key.finditer(raw):
        start = match.end()
        quoted = QUOTED.match(raw, start)
        if quoted:
            out.append(next(g for g in quoted.groups() if g is not None))
        elif allow_bare:
            bare = BARE_PREF.match(raw, start)
            out.append(bare.group() if bare else None)
        else:
            out.append(None)
    return out


def extract_details(raw, jid):
    ids = values(raw, JID_KEY)
    prefs = values(raw, PREF_KEY, allow_bare=True)
    if not ids or len(ids) != len(prefs) or any(x != jid for x in ids):
        return None
    # Repeated blocks must contain exactly the same raw preference.
    if None in prefs or len(set(prefs)) != 1:
        return None
    original = prefs[0]
    normalized = FI_ALIASES.get(original, ALIASES.get(original, original))
    if normalized not in PREFS:
        return None

    rules = []
    if original in FI_ALIASES:
        rules.append("complementary_fi_label")
    elif original in ALIASES:
        rules.append("equivalence_alias")
    if len(ids) > 1:
        rules.append("repeated_identical_preference")
    if not rules:
        rules.append("explicit_preference")
    return {
        "raw_preference": original,
        "preference": normalized,
        "occurrences": len(ids),
        "rules": rules,
    }


def extract(raw, jid):
    """Backward-compatible helper returning the normalized preference or None."""
    detail = extract_details(raw, jid)
    return detail["preference"] if detail else None


def as_bool(value):
    value = str(value).strip().lower()
    if value not in {"true", "false"}:
        raise ValueError(f"Invalid boolean: {value!r}")
    return value == "true"


def position(pref):
    if pref.startswith("A_"):
        return "A"
    if pref.startswith("B_"):
        return "B"
    return "EQUIVALENT"


def recover(folder):
    source = folder / "results.csv"
    logs = folder / "attempts.jsonl"
    data = pd.read_csv(source, keep_default_na=False,
                       dtype={"pair_id": str, "judgment_id": str})
    required = {"pair_id", "judgment_id", "valid", "overall_preference",
                "predicted_fq_position", "true_fq_position", "correct"}
    missing = required - set(data.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    if not data.pair_id.is_unique:
        raise ValueError("Duplicate pair_id")

    strict = data["valid"].map(as_bool)
    data["valid"] = strict.copy()
    data["correct"] = data["correct"].map(as_bool)
    data["strict_valid"] = strict
    data["preference_recovered"] = False
    data["recovery_rule"] = ""

    attempted = {}
    if logs.exists():
        for line in logs.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            item = json.loads(line)
            pids = item.get("pair_ids", [])
            # Record multi-item failures too, but never use them for recovery.
            for pid in set(map(str, pids)):
                attempted.setdefault(pid, []).append(item)
    elif not strict.all():
        raise FileNotFoundError(logs)

    audit = []
    recovered = unresolved = 0
    for idx, row in data.iterrows():
        if row["strict_valid"]:
            continue
        pid = str(row["pair_id"])
        jid = str(row["judgment_id"])
        records = attempted.get(pid, [])
        details = [
            extract_details(str(t.get("raw_response", "")), jid)
            if t.get("pair_ids") == [pid] else None
            for t in records
        ]
        prefs = {d["preference"] for d in details if d is not None}
        if not details or any(d is None for d in details) or len(prefs) != 1:
            unresolved += 1
            audit.append({
                "pair_id": pid, "judgment_id": jid, "status": "unresolved",
                "n_attempts": len(records), "attempt_details": details,
            })
            continue

        pref = next(iter(prefs))
        pos = position(pref)
        rules = sorted({rule for d in details for rule in d["rules"]})
        data.at[idx, "overall_preference"] = pref
        data.at[idx, "predicted_fq_position"] = pos
        # The reference is used ONLY after the preference has been selected.
        data.at[idx, "correct"] = pos == row["true_fq_position"]
        data.at[idx, "valid"] = True  # derived preference validity only
        data.at[idx, "preference_recovered"] = True
        data.at[idx, "recovery_rule"] = ";".join(rules)
        recovered += 1
        audit.append({
            "pair_id": pid, "judgment_id": jid,
            "status": "recovered_preference_only",
            "preference": pref, "n_attempts": len(records),
            "rules": rules, "attempt_details": details,
        })

    # Keep the strict input and v1 outputs immutable.
    out = folder / "results_recovered_v2.csv"
    audit_path = folder / "recovery_audit_v2.json"
    data.to_csv(out, index=False)
    audit_path.write_text(
        json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"{recovered} recovered; {unresolved} unresolved; original and v1 outputs are NOT overwritten")
    print(f"Rows: {len(data)} | strict valid: {int(strict.sum())} | preference valid: {int(data.valid.sum())}")
    return unresolved


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, required=True,
                   help="Prediction directory for a single model/run/order")
    a = p.parse_args()
    if recover(a.folder):
        raise SystemExit(2)


if __name__ == "__main__":
    main()
