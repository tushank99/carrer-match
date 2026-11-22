"""Source connectors. Each board source fetches one company's full snapshot (enables diff-based expiry)."""
import logging
from datetime import datetime, timezone

import httpx
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential

from app.config import get_settings
from app.ingest.normalize import JobRecord, finalize, html_to_text, infer_work_mode, parse_dt

log = logging.getLogger(__name__)


class BoardNotFound(Exception):
    pass


def _retryable(e: BaseException) -> bool:
    if isinstance(e, httpx.HTTPStatusError):
        return e.response.status_code == 429 or e.response.status_code >= 500
    return isinstance(e, (httpx.TransportError, httpx.TimeoutException))


@retry(retry=retry_if_exception(_retryable), stop=stop_after_attempt(3),
       wait=wait_exponential(multiplier=1, min=2, max=20), reraise=True)
async def get_json(client: httpx.AsyncClient, url: str, params: dict | None = None):
    r = await client.get(url, params=params)
    if r.status_code == 404:
        raise BoardNotFound(url)
    r.raise_for_status()
    return r.json()


def make_client() -> httpx.AsyncClient:
    s = get_settings()
    return httpx.AsyncClient(timeout=s.http_timeout_s, headers={"User-Agent": s.user_agent},
                             follow_redirects=True)


# ---------------------------------------------------------------- Greenhouse
async def fetch_greenhouse(client, token: str, company: str) -> list[JobRecord]:
    data = await get_json(client, f"https://boards-api.greenhouse.io/v1/boards/{token}/jobs",
                          {"content": "true"})
    out = []
    for j in data.get("jobs", []):
        loc = (j.get("location") or {}).get("name")
        depts = j.get("departments") or []
        out.append(finalize(JobRecord(
            source="greenhouse", source_job_id=str(j["id"]), company=company, company_slug=token,
            title=j.get("title") or "", location=loc,
            department=depts[0]["name"] if depts else None,
            description=html_to_text(j.get("content"), escaped=True),
            url=j.get("absolute_url"),
            posted_at=parse_dt(j.get("first_published") or j.get("updated_at")),
        )))
    return out


# ---------------------------------------------------------------- Lever
async def fetch_lever(client, token: str, company: str) -> list[JobRecord]:
    data = await get_json(client, f"https://api.lever.co/v0/postings/{token}", {"mode": "json"})
    out = []
    for j in data:
        cat = j.get("categories") or {}
        parts = [j.get("descriptionPlain") or html_to_text(j.get("description"))]
        for lst in j.get("lists") or []:
            parts.append(f"{lst.get('text', '')}\n{html_to_text(lst.get('content'))}")
        parts.append(j.get("additionalPlain") or "")
        sal = j.get("salaryRange") or {}
        loc = cat.get("location")
        wt = j.get("workplaceType")
        out.append(finalize(JobRecord(
            source="lever", source_job_id=j["id"], company=company, company_slug=token,
            title=j.get("text") or "", location=loc,
            country=(j.get("country") or None),
            work_mode=infer_work_mode(loc, j.get("text") or "", wt if wt != "unspecified" else None),
            employment_type=cat.get("commitment"), department=cat.get("team") or cat.get("department"),
            description="\n\n".join(p for p in parts if p).strip(),
            url=j.get("hostedUrl"),
            salary_min=sal.get("min"), salary_max=sal.get("max"), salary_currency=sal.get("currency"),
            posted_at=parse_dt(j.get("createdAt")),
        )))
    return out


# ---------------------------------------------------------------- Ashby
async def fetch_ashby(client, token: str, company: str) -> list[JobRecord]:
    data = await get_json(client, f"https://api.ashbyhq.com/posting-api/job-board/{token}",
                          {"includeCompensation": "true"})
    out = []
    for j in data.get("jobs", []):
        if j.get("isListed") is False:
            continue
        loc = j.get("location")
        explicit = j.get("workplaceType") or ("remote" if j.get("isRemote") else None)
        out.append(finalize(JobRecord(
            source="ashby", source_job_id=j["id"], company=company, company_slug=token,
            title=j.get("title") or "", location=loc,
            work_mode=infer_work_mode(loc, j.get("title") or "", explicit),
            employment_type=j.get("employmentType"), department=j.get("department") or j.get("team"),
            description=j.get("descriptionPlain") or html_to_text(j.get("descriptionHtml")),
            url=j.get("jobUrl"),
            posted_at=parse_dt(j.get("publishedAt")),
        )))
    return out


BOARD_FETCHERS = {"greenhouse": fetch_greenhouse, "lever": fetch_lever, "ashby": fetch_ashby}


def utcnow() -> datetime:
    return datetime.now(timezone.utc)
