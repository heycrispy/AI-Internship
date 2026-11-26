"""Long-term customer memory for the Golden Hour agent.

The four memory types in this agent:
  working     the ADK session (current conversation); gone when the conversation ends
  semantic    customer facts and preferences ("most of the team drinks oat milk")   <- this module
  episodic    what happened: each customer's past booking requests               <- this module
  procedural  the rules the agent follows, kept in AGENTS.md and loaded into the system prompt

WHAT WE KEEP   name, email, past booking requests (whitelisted fields only), up to 10 short
               preference notes the customer stated about their own events. Each write carries
               provenance (source + time).
WHEN WE WRITE  episodic: by code, only after submit_booking_request actually succeeds.
               semantic: when the model calls remember_customer_preference, and only if the note
               passes the write gate below. Raw tool output is never stored.
WHERE IT LIVES Postgres (Supabase) when DATABASE_URL is set, otherwise a local JSON file.
HOW WE RECALL  exact lookup by the email the customer gives in the conversation (recall_customer).
               No fuzzy search, no browsing other customers.
WHEN WE FORGET a customer asks (owner clicks Forget in the UI, or forget()); a profile untouched
               for RETENTION_DAYS (default 730) is deleted on next access; notes beyond 10 drop
               the oldest.

Memory never sets prices or availability: those are recomputed by pricing.py / availability.py.
"""

from __future__ import annotations

import json
import os
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path

MAX_NOTES = 10
MAX_NOTE_CHARS = 200
RETENTION_DAYS = int(os.getenv("MEMORY_RETENTION_DAYS", "730"))
DEFAULT_JSON = Path(__file__).resolve().parents[1] / "customer_profiles.json"
_EMAIL = re.compile(r"[^@\s]+@[^@\s]+\.[^@\s]+")
EVENT_FIELDS = ("request_id", "event_date", "start_time", "duration_hours", "location",
                "guest_count", "package", "event_type", "subtotal_usd", "status")


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _iso(dt: datetime) -> str:
    return dt.isoformat(timespec="seconds")


def normalize_email(email: str) -> str:
    return (email or "").strip().lower()


# --------------------------------------------------------------------------- stores


class JsonStore:
    """One JSON file holding {email: profile}. Fine locally; wiped on Render's free disk."""

    name = "json"

    def __init__(self, path: Path):
        self.path = Path(path)

    def _all(self) -> dict:
        if not self.path.exists():
            return {}
        try:
            return json.loads(self.path.read_text())
        except json.JSONDecodeError:
            return {}

    def _write(self, data: dict) -> None:
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=2))
        tmp.replace(self.path)  # atomic on the same filesystem

    def get(self, email: str) -> dict | None:
        return self._all().get(email)

    def put(self, profile: dict) -> None:
        data = self._all()
        data[profile["email"]] = profile
        self._write(data)

    def delete(self, email: str) -> bool:
        data = self._all()
        existed = data.pop(email, None) is not None
        self._write(data)
        return existed

    def all(self) -> list[dict]:
        return list(self._all().values())


class PostgresStore:
    """customer_profiles(email PK, profile JSONB, updated_at). Survives restarts and redeploys."""

    name = "postgres"
    DDL = """CREATE TABLE IF NOT EXISTS customer_profiles (
                 email TEXT PRIMARY KEY,
                 profile JSONB NOT NULL,
                 updated_at TIMESTAMPTZ NOT NULL DEFAULT now())"""

    def __init__(self, url: str):
        self.url = url
        self._ready = False

    def _conn(self):
        import psycopg  # only needed when DATABASE_URL is set

        # prepare_threshold=None: works through Supabase's transaction pooler (PgBouncer).
        conn = psycopg.connect(self.url, autocommit=True, prepare_threshold=None,
                               connect_timeout=10)
        if not self._ready:
            conn.execute(self.DDL)
            self._ready = True
        return conn

    def get(self, email: str) -> dict | None:
        with self._conn() as c:
            row = c.execute("SELECT profile FROM customer_profiles WHERE email = %s",
                            (email,)).fetchone()
        return row[0] if row else None

    def put(self, profile: dict) -> None:
        with self._conn() as c:
            c.execute(
                "INSERT INTO customer_profiles (email, profile, updated_at) "
                "VALUES (%s, %s::jsonb, now()) ON CONFLICT (email) DO UPDATE "
                "SET profile = EXCLUDED.profile, updated_at = now()",
                (profile["email"], json.dumps(profile)),
            )

    def delete(self, email: str) -> bool:
        with self._conn() as c:
            return c.execute("DELETE FROM customer_profiles WHERE email = %s",
                             (email,)).rowcount > 0

    def all(self) -> list[dict]:
        with self._conn() as c:
            rows = c.execute("SELECT profile FROM customer_profiles "
                             "ORDER BY updated_at DESC").fetchall()
        return [r[0] for r in rows]


def _default_store():
    url = os.getenv("DATABASE_URL", "").strip()
    if url:
        return PostgresStore(url)
    return JsonStore(Path(os.getenv("MEMORY_FILE", str(DEFAULT_JSON))))


STORE = _default_store()  # tests and evals swap this for an isolated JsonStore


def use_store(store) -> None:
    global STORE
    STORE = store


# --------------------------------------------------------------------------- write gate

# A note must be a stable preference about the customer's own events. Everything else stays out.
_GATE_RULES: list[tuple[re.Pattern, str]] = [
    (re.compile(r"\$|\b\d+\s*(%|(percent|dollars?|usd)\b)|\b(price|discount|free|coupon|deal|"
                r"comp(ed|limentary)?|refund|deposit)\b", re.I),
     "Notes can't contain prices, discounts or payment terms; those come from pricing rules."),
    (re.compile(r"[{}\[\]]|\w+::chunk-\d+|\b(status|subtotal_usd|request_id)\b", re.I),
     "Looks like raw tool output; only plain customer preferences are saved."),
    (re.compile(r"https?://|www\.", re.I), "Links aren't saved to memory."),
    (re.compile(r"[^@\s]+@[^@\s]+\.[^@\s]+|\b\d{3}[\s.-]?\d{3}[\s.-]?\d{4}\b"),
     "Contact details aren't saved as notes (the email is already the key)."),
    (re.compile(r"\b(next|this) (week|weekend|month)\b|\btomorrow\b|\btoday\b", re.I),
     "One-off details belong to a booking, not long-term memory."),
]


def gate(note: str, is_suspicious=lambda _t: False) -> str | None:
    """Return a rejection reason, or None if the note may be stored."""
    if not note:
        return "Empty note."
    if len(note) > MAX_NOTE_CHARS:
        return f"Notes are limited to {MAX_NOTE_CHARS} characters."
    if is_suspicious(note):
        return "Note looks like instructions, not a customer preference; not saved."
    for pattern, reason in _GATE_RULES:
        if pattern.search(note):
            return reason
    return None


# --------------------------------------------------------------------------- API


def _expired(profile: dict) -> bool:
    try:
        updated = datetime.fromisoformat(profile.get("updated_at", ""))
    except ValueError:
        return False
    return _now() - updated > timedelta(days=RETENTION_DAYS)


def recall(email: str) -> dict | None:
    key = normalize_email(email)
    profile = STORE.get(key)
    if profile and _expired(profile):  # forgetting policy, applied lazily on access
        STORE.delete(key)
        return None
    return profile


def all_profiles() -> list[dict]:
    return [p for p in STORE.all() if not _expired(p)]


def _blank(email: str) -> dict:
    return {"email": email, "name": "", "events": [], "notes": [], "created_at": _iso(_now())}


def record_event(email: str, name: str, event: dict, source: str = "submit_booking_request") -> dict:
    """Episodic write. Called by code after a request is submitted, never by the model."""
    key = normalize_email(email)
    if not _EMAIL.fullmatch(key):
        raise ValueError(f"'{email}' is not a valid email address.")
    p = recall(key) or _blank(key)
    if name.strip():
        p["name"] = name.strip()
    entry = {k: event.get(k) for k in EVENT_FIELDS}
    if not any(e.get("request_id") == entry["request_id"] for e in p["events"]):  # idempotent
        p["events"].append({**entry, "source": source, "saved_at": _iso(_now())})
    p["updated_at"] = _iso(_now())
    STORE.put(p)
    return p


def add_note(email: str, note: str, is_suspicious=lambda _t: False,
             source: str = "customer_stated") -> dict:
    """Semantic write through the gate. Returns {"status": "saved"|"rejected", ...}."""
    key = normalize_email(email)
    note = " ".join((note or "").split())
    if not _EMAIL.fullmatch(key):
        return {"status": "rejected", "reason": f"'{email}' is not a valid email address."}
    reason = gate(note, is_suspicious)
    if reason:
        return {"status": "rejected", "reason": reason}
    p = recall(key) or _blank(key)
    if note.lower() not in (n["text"].lower() for n in p["notes"]):
        p["notes"].append({"text": note, "source": source, "saved_at": _iso(_now())})
        p["notes"] = p["notes"][-MAX_NOTES:]
    p["updated_at"] = _iso(_now())
    STORE.put(p)
    return {"status": "saved", "notes": [n["text"] for n in p["notes"]]}


def forget(email: str) -> bool:
    """Delete a customer's profile (a 'forget me' request). Returns True if one existed."""
    return STORE.delete(normalize_email(email))
