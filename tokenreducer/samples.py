"""Built-in sample documents used by the ``bench`` command and the tests."""

from __future__ import annotations

import json

UNIVERSITY_TXT = """\
The University of Hannover offers research programmes in engineering.
The University of Hannover provides education to more than 30,000 students.
The University of Hannover operates laboratories across the region.
The University of Hannover collaborates with industry partners.
The University of Hannover was founded in 1831.
The University of Hannover maintains a large library.
The University of Hannover hosts international conferences.
The University of Hannover supports open access publishing.
"""

_NAMES = [
    "Alice Andersen", "Bob Baker", "Carla Costa", "David Dubois",
    "Elena Esposito", "Farid Farouk", "Grace Green", "Hiroshi Hara",
    "Ines Ibarra", "Jonas Jensen", "Kiran Kapoor", "Lena Laurent",
]
_ROLES = ["engineer", "researcher", "designer", "analyst", "manager"]
_TEAMS = ["platform", "search", "payments", "growth", "infrastructure"]

PEOPLE_JSON = json.dumps(
    [
        {
            "id": i,
            "name": _NAMES[i % len(_NAMES)],
            "email": f"user{i}@example.com",
            "role": _ROLES[i % len(_ROLES)],
            "team": _TEAMS[i % len(_TEAMS)],
            "active": i % 4 != 0,
            "score": round(50 + (i * 7) % 50 + i / 100, 2),
        }
        for i in range(1, 61)
    ],
    indent=2,
)

CONFIG_JSON = json.dumps(
    {
        "service": "gateway",
        "version": "2.4.1",
        "listen": {"host": "0.0.0.0", "port": 8080},
        "timeouts": {"connect_ms": 250, "read_ms": 3000, "write_ms": 3000},
        "routes": [
            {"path": "/v1/users", "upstream": "users", "auth": True},
            {"path": "/v1/search", "upstream": "search", "auth": True},
            {"path": "/health", "upstream": "self", "auth": False},
        ],
        "limits": {"rps": 500, "burst": 1000, "max_body_bytes": 1048576},
        "logging": {"level": "info", "format": "json", "sample_rate": 0.25},
    },
    indent=2,
)

LOGS_TXT = "\n".join(
    f"2026-11-30T12:00:0{second}Z INFO api.gateway request_id=req-{second:02d} "
    f"method=GET path=/v1/users status=200 duration_ms={10 + second} "
    f"client=10.0.0.{second} bytes={1000 + second * 37}"
    for second in range(1, 6)
) + "\n" + "\n".join(
    f"2026-11-30T12:00:0{second}Z WARN api.gateway request_id=req-{second:02d} "
    f"method=POST path=/v1/orders status=429 duration_ms={20 + second} "
    f"client=10.0.1.{second} bytes={2000 + second * 41} retry=true"
    for second in range(1, 6)
) + "\n"

RAG_MD = """\
# Incident review: search latency

The search service returned elevated latency between 12:00 and 12:20 UTC.
The search service p99 latency reached 4.2 seconds. The search service
on-call engineer rolled back release 2.4.1. The search service recovered
after the rollback and no data was lost.

| component | p50 | p95 | p99 | errors |
|-----------|-----|-----|-----|--------|
| search    | 120 | 890 | 4200 | 37 |
| indexer   | 80  | 210 | 640  | 0  |
| gateway   | 12  | 40  | 95   | 2  |

## Follow-up actions

The search service will add a latency SLO dashboard. The search service will
test rollback procedures monthly. The search service will review indexer
shard allocation before the next release.
"""

MIXED_MD = """\
# Support ticket 8842

Customer reports that exports fail for large accounts. The export job returns
HTTP 500 after roughly ten minutes. The export job succeeds for small accounts.
The export job logs show a timeout in the archive step.

{"ticket_id": 8842, "priority": "high", "product": "reports", "plan": "enterprise", "region": "eu-west", "created": "2026-11-28T09:14:00Z", "tags": ["export", "timeout", "archive"]}

```json
{"event": "export.timeout", "job_id": "job-8842", "duration_s": 901, "retry": false}
```

The export job was retried twice by the customer. The export job is scheduled
to run nightly at 02:00 UTC. The archive step has a hard limit of 900 seconds.
The archive step needs a larger limit for enterprise accounts.

## Suggested reply

We have reproduced the export job timeout and raised the archive step limit.
The export job will be re-run tonight and the customer will be notified.
"""

EVENTS_JSONL = "\n".join(
    json.dumps(
        {
            "ts": f"2026-11-30T12:00:{second:02d}Z",
            "level": "INFO" if second % 3 else "WARN",
            "service": "checkout",
            "event": "request",
            "request_id": f"req-{second:04d}",
            "user_id": 1000 + second,
            "path": "/v1/checkout" if second % 2 else "/v1/cart",
            "status": 200 if second % 3 else 429,
            "duration_ms": 20 + second,
        },
        separators=(",", ":"),
    )
    for second in range(1, 41)
) + "\n"

SAMPLES: dict[str, str] = {
    "university.txt": UNIVERSITY_TXT,
    "people.json": PEOPLE_JSON,
    "config.json": CONFIG_JSON,
    "events.jsonl": EVENTS_JSONL,
    "logs.txt": LOGS_TXT,
    "rag.md": RAG_MD,
    "mixed.md": MIXED_MD,
}
