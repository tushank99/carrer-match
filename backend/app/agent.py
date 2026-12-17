"""Career agent: LLM tool-calling loop with conversation memory (Postgres) and the user profile in context."""
import json
import logging

from anyio import to_thread

from app.db import pool
from app.embeddings import embed_query
from app.llm import chat
from app.profiles import explain_match
from app.recommend import rerank
from app.retrieval import Filters, retrieve

log = logging.getLogger(__name__)
MAX_STEPS = 5
HISTORY_TURNS = 20

TOOLS = [
    {"type": "function", "function": {
        "name": "search_jobs",
        "description": "Search live job postings. Use for any request to find or browse jobs.",
        "parameters": {"type": "object", "properties": {
            "query": {"type": "string", "description": "role, skills, keywords"},
            "location": {"type": "string"},
            "work_mode": {"type": "string", "enum": ["remote", "hybrid", "onsite"]},
            "seniority": {"type": "string", "enum": ["intern", "entry", "mid", "senior", "lead"]},
        }, "required": ["query"]}}},
    {"type": "function", "function": {
        "name": "get_profile", "description": "Get the user's resume profile (skills, roles, experience).",
        "parameters": {"type": "object", "properties": {}}}},
    {"type": "function", "function": {
        "name": "save_job", "description": "Save a job to the user's list.",
        "parameters": {"type": "object", "properties": {"job_id": {"type": "integer"}}, "required": ["job_id"]}}},
    {"type": "function", "function": {
        "name": "list_saved_jobs", "description": "List jobs the user has saved.",
        "parameters": {"type": "object", "properties": {}}}},
    {"type": "function", "function": {
        "name": "explain_match",
        "description": "Explain how well the user fits a job: matched skills, gaps, next steps.",
        "parameters": {"type": "object", "properties": {"job_id": {"type": "integer"}}, "required": ["job_id"]}}},
]

SYSTEM = """You are CareerMatch, a career agent for students and early-career job seekers.
Use tools to find real jobs; never invent postings, companies or job ids. Cite job ids when you mention jobs.
Search at most twice per request, then answer with the best options you found. Be concise.
The user's profile:
{profile}"""


async def _search(args: dict) -> dict:
    q = args["query"]
    f = Filters(location=args.get("location"),
                work_mode=[args["work_mode"]] if args.get("work_mode") else None,
                seniority=[args["seniority"]] if args.get("seniority") else None)
    qvec = await to_thread.run_sync(embed_query, q)
    ret = await retrieve(q, qvec, f, "hybrid", k=100)
    relaxed = False
    if not ret.hits:  # too strict: drop seniority/work-mode filters and tell the model
        ret = await retrieve(q, qvec, Filters(location=args.get("location")), "hybrid", k=100)
        relaxed = True
    cands, _ = await rerank(q, ret.hits, k=15, need_emb=False)
    jobs = [{"job_id": c["id"], "title": c["title"], "company": c["company"], "location": c["location"],
             "work_mode": c["work_mode"], "seniority": c["seniority"], "url": c["url"]} for c in cands[:6]]
    note = "No exact matches; seniority/work-mode filters were relaxed. " if relaxed else ""
    return {"note": note + "Choose from these; do not search again unless the user asks.", "jobs": jobs}


async def _tool(name: str, args: dict, user_id: str) -> object:
    if name == "search_jobs":
        return await _search(args)
    if name == "get_profile":
        async with pool().connection() as conn:
            r = await (await conn.execute("SELECT profile FROM users WHERE id=%s", (user_id,))).fetchone()
        return r["profile"] if r else {}
    if name == "save_job":
        async with pool().connection() as conn:
            await conn.execute("INSERT INTO interactions (user_id, job_id, kind) VALUES (%s,%s,'save')",
                               (user_id, int(args["job_id"])))
            await conn.commit()
        return {"saved": int(args["job_id"])}
    if name == "list_saved_jobs":
        async with pool().connection() as conn:
            rows = await (await conn.execute(
                """SELECT DISTINCT ON (j.id) j.id AS job_id, j.title, j.company, j.location FROM interactions i
                   JOIN jobs j ON j.id = i.job_id WHERE i.user_id=%s AND i.kind='save' ORDER BY j.id""",
                (user_id,))).fetchall()
        return rows
    if name == "explain_match":
        return await explain_match(user_id, int(args["job_id"]))
    return {"error": f"unknown tool {name}"}


async def run_agent(user_id: str, session_id: str, message: str) -> dict:
    async with pool().connection() as conn:
        u = await (await conn.execute("SELECT profile FROM users WHERE id=%s", (user_id,))).fetchone()
        hist = await (await conn.execute(
            "SELECT role, content FROM (SELECT id, role, content FROM chat_messages WHERE session_id=%s "
            "AND user_id=%s ORDER BY id DESC LIMIT %s) t ORDER BY id",
            (session_id, user_id, HISTORY_TURNS))).fetchall()
    if not u:
        raise KeyError(user_id)

    messages = [{"role": "system", "content": SYSTEM.format(profile=json.dumps(u["profile"]))},
                *[{"role": h["role"], "content": h["content"]} for h in hist],
                {"role": "user", "content": message}]
    trace, reply, model = [], "", ""
    for step in range(MAX_STEPS):
        last = step == MAX_STEPS - 1
        msg, model = await chat(messages, tools=None if last else TOOLS)  # last step: force a text answer
        if not msg.tool_calls:
            reply = msg.content or ""
            break
        messages.append({"role": "assistant", "content": msg.content or "",
                         "tool_calls": [{"id": tc.id, "type": "function",
                                         "function": {"name": tc.function.name,
                                                      "arguments": tc.function.arguments}}
                                        for tc in msg.tool_calls]})
        for tc in msg.tool_calls:
            try:
                args = json.loads(tc.function.arguments or "{}")
                result = await _tool(tc.function.name, args, user_id)
            except Exception as e:  # noqa: BLE001 - surface tool errors to the model, don't crash the turn
                log.exception("tool %s failed", tc.function.name)
                args, result = {}, {"error": str(e)[:200]}
            trace.append({"tool": tc.function.name, "args": args})
            messages.append({"role": "tool", "tool_call_id": tc.id, "content": json.dumps(result, default=str)})

    # Persist the turn; tool results are summarised into the reply, so memory stays small.
    async with pool().connection() as conn:
        async with conn.cursor() as cur:
            await cur.executemany(
                "INSERT INTO chat_messages (session_id, user_id, role, content) VALUES (%s,%s,%s,%s)",
                [(session_id, user_id, "user", message), (session_id, user_id, "assistant", reply)])
        await conn.commit()
    return {"reply": reply, "tool_calls": trace, "model": model}
