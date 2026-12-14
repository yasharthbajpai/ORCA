"""The boundary-crossing audit log.

One JSONL record per call that actually left the device (i.e. every
`send_to_advisor`), so you can always answer "what left this machine, and
which jurisdiction did it land in" — the latter matters once Bedrock is in
the mix, since region choice is a data-residency decision.

Never logs the payload itself, only a hash of it, plus counts.
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

from orca.config import AUDIT_LOG_PATH, ensure_orca_home


@dataclass
class AuditRecord:
    timestamp: float
    provider: str
    model_id: str
    region: str | None
    surrogate_counts: dict[str, int]
    total_spans_masked: int
    payload_chars: int
    payload_sha256: str
    success: bool
    detail: str = ""


def _hash_payload(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def record_escalation(
    *,
    provider: str,
    model_id: str,
    masked_payload: str,
    surrogate_counts: dict[str, int],
    success: bool,
    region: str | None = None,
    detail: str = "",
    path: Path = AUDIT_LOG_PATH,
) -> AuditRecord:
    ensure_orca_home()
    record = AuditRecord(
        timestamp=time.time(),
        provider=provider,
        model_id=model_id,
        region=region,
        surrogate_counts=surrogate_counts,
        total_spans_masked=sum(surrogate_counts.values()),
        payload_chars=len(masked_payload),
        payload_sha256=_hash_payload(masked_payload),
        success=success,
        detail=detail,
    )
    with open(path, "a") as f:
        f.write(json.dumps(asdict(record)) + "\n")
    return record


def read_records(path: Path = AUDIT_LOG_PATH, *, limit: int | None = None) -> list[AuditRecord]:
    if not path.exists():
        return []
    records = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            data = json.loads(line)
            records.append(AuditRecord(**data))
    if limit:
        records = records[-limit:]
    return records
