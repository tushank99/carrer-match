import hashlib
import html
import re
from datetime import datetime, timezone

from pydantic import BaseModel, Field
from selectolax.lexbor import LexborHTMLParser as HTMLParser

from app.ingest.skills import extract_skills


class JobRecord(BaseModel):
    """A posting normalized from any source. Everything downstream works on this shape."""
    source: str
    source_job_id: str
    company: str
    company_slug: str
    title: str
    location: str | None = None
    country: str | None = None
    work_mode: str = "unknown"
    seniority: str = "unknown"
    employment_type: str | None = None
    department: str | None = None
    description: str
    skills: list[str] = Field(default_factory=list)
    url: str | None = None
    salary_min: float | None = None
    salary_max: float | None = None
    salary_currency: str | None = None
    posted_at: datetime | None = None
    content_hash: str = ""


_WS = re.compile(r"[ \t\r\f\v]+")
_NL = re.compile(r"\n\s*\n+")


def html_to_text(raw: str | None, escaped: bool = False) -> str:
    if not raw:
        return ""
    if escaped:
        raw = html.unescape(raw)
    text = HTMLParser(raw).text(separator="\n") if "<" in raw else raw
    text = _WS.sub(" ", html.unescape(text))
    return _NL.sub("\n\n", text).strip()


_SENIORITY = [
    ("intern", re.compile(r"\b(intern(ship)?|co-?op|apprentice(ship)?|trainee|summer analyst)\b", re.I)),
    ("lead", re.compile(r"\b(lead|principal|staff|head of|director|vp|vice president|chief|architect|manager)\b", re.I)),
    ("senior", re.compile(r"\b(senior|sr\.?|iii|iv)\b", re.I)),
    ("entry", re.compile(r"\b(junior|jr\.?|entry[- ]level|graduate|new grad|fresher|early career|associate)\b"
                         r"|\b(engineer|developer|analyst|scientist)\s+i\b", re.I)),
    ("mid", re.compile(r"\b(mid[- ]level|ii)\b", re.I)),
]


def infer_seniority(title: str) -> str:
    for label, pat in _SENIORITY:
        if pat.search(title):
            return label
    return "unknown"


def infer_work_mode(location: str | None, title: str, explicit: str | None = None) -> str:
    if explicit:
        e = explicit.lower().replace("-", "").replace(" ", "")
        if e in ("remote",):
            return "remote"
        if e in ("hybrid",):
            return "hybrid"
        if e in ("onsite", "inoffice", "office"):
            return "onsite"
    hay = f"{location or ''} {title}".lower()
    if "hybrid" in hay:
        return "hybrid"
    if "remote" in hay or "anywhere" in hay:
        return "remote"
    return "onsite" if location else "unknown"


_COUNTRY_HINTS: list[tuple[str, tuple[str, ...]]] = [
    ("IN", ("india", "bengaluru", "bangalore", "gurugram", "gurgaon", "mumbai", "pune", "hyderabad", "chennai",
            "new delhi", "delhi", "noida", "kolkata", "ahmedabad", "jaipur", "kochi")),
    ("US", ("united states", "usa", "u.s.", "new york", "san francisco", "seattle", "austin", "boston", "chicago",
            "los angeles", "denver", "atlanta", "washington, dc", "palo alto", "mountain view", "menlo park")),
    ("GB", ("united kingdom", "london", "uk", "england", "manchester", "edinburgh")),
    ("CA", ("canada", "toronto", "vancouver", "montreal")),
    ("DE", ("germany", "berlin", "munich")),
    ("IE", ("ireland", "dublin")),
    ("SG", ("singapore",)),
    ("NL", ("netherlands", "amsterdam")),
    ("FR", ("france", "paris")),
    ("AU", ("australia", "sydney", "melbourne")),
    ("JP", ("japan", "tokyo")),
    ("AE", ("dubai", "united arab emirates", "uae")),
]
_US_STATE = re.compile(r",\s*(A[KLRZ]|C[AOT]|D[CE]|FL|GA|HI|I[ADLN]|K[SY]|LA|M[ADEINOST]|N[CDEHJMVY]|O[HKR]|PA|RI|"
                       r"S[CD]|T[NX]|UT|V[AT]|W[AIVY])\b")


def infer_country(location: str | None) -> str | None:
    if not location:
        return None
    loc = location.lower()
    for code, hints in _COUNTRY_HINTS:
        if any(re.search(rf"(?<![a-z]){re.escape(h)}(?![a-z])", loc) for h in hints):
            return code
    if _US_STATE.search(location):
        return "US"
    return None


_NORM = re.compile(r"[^a-z0-9]+")


def _n(s: str | None) -> str:
    return _NORM.sub(" ", (s or "").lower()).strip()


def content_hash(rec: JobRecord) -> str:
    """Stable fingerprint of the user-visible content. Changes → re-embed; equal across IDs → duplicate."""
    payload = "|".join([_n(rec.company), _n(rec.title), _n(rec.location), _n(rec.description)[:4000]])
    return hashlib.sha256(payload.encode()).hexdigest()


def slugify(s: str) -> str:
    return _NORM.sub("-", s.lower()).strip("-")


def finalize(rec: JobRecord) -> JobRecord:
    """Fill derived fields (only those the source didn't provide)."""
    for name, val in rec.__dict__.items():  # Postgres text cannot hold NUL bytes
        if isinstance(val, str) and chr(0) in val:
            setattr(rec, name, val.replace(chr(0), ""))
    rec.title = rec.title.strip()
    if rec.work_mode == "unknown":
        rec.work_mode = infer_work_mode(rec.location, rec.title)
    if rec.seniority == "unknown":
        rec.seniority = infer_seniority(rec.title)
    if not rec.country:
        rec.country = infer_country(rec.location)
    if not rec.skills:
        rec.skills = extract_skills(f"{rec.title}\n{rec.description}")
    if rec.posted_at and rec.posted_at.tzinfo is None:
        rec.posted_at = rec.posted_at.replace(tzinfo=timezone.utc)
    rec.content_hash = content_hash(rec)
    return rec


def parse_dt(v) -> datetime | None:
    if v is None or v == "":
        return None
    try:
        if isinstance(v, (int, float)):
            return datetime.fromtimestamp(v / 1000 if v > 1e11 else v, tz=timezone.utc)
        return datetime.fromisoformat(str(v).replace("Z", "+00:00"))
    except (ValueError, OverflowError, OSError):
        return None
