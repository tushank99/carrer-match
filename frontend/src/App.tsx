import { FormEvent, useCallback, useEffect, useState } from "react";
import { ApiError, api, setToken } from "./api";
import type {
  ChatMessage,
  JobPosting,
  MatchExplanation,
  RecommendResponse,
  RetrievalMode,
  SearchFilters,
  SearchResponse,
  Seniority,
  UserCreateResponse,
  UserProfile,
  WorkMode,
} from "./types";

type Tab = "recs" | "search" | "saved";

const store = {
  get: (k: string): string | null => {
    try {
      return localStorage.getItem(k);
    } catch {
      return null;
    }
  },
  set: (k: string, v: string): void => {
    try {
      localStorage.setItem(k, v);
    } catch {
      /* private mode */
    }
  },
  del: (k: string): void => {
    try {
      localStorage.removeItem(k);
    } catch {
      /* ignore */
    }
  },
};

setToken(store.get("cm_token"));

const signOut = (): void => {
  store.del("cm_user");
  store.del("cm_token");
  store.del("cm_session");
  setToken(null);
};

export default function App() {
  const [userId, setUserId] = useState<string | null>(() =>
    store.get("cm_token") ? store.get("cm_user") : null,
  );
  const [profile, setProfile] = useState<UserProfile | null>(null);
  const [tab, setTab] = useState<Tab>("recs");
  const [chatOpen, setChatOpen] = useState<boolean>(true);
  const [savedJobs, setSavedJobs] = useState<JobPosting[]>([]);
  const [savedIds, setSavedIds] = useState<Set<number>>(new Set());

  const refreshSaved = useCallback(async (uid: string) => {
    try {
      const res = await api.savedJobs(uid);
      setSavedJobs(res.results);
      setSavedIds(new Set(res.saved_ids));
    } catch {
      /* ignore transient fetch errors */
    }
  }, []);

  useEffect(() => {
    if (!userId) return;
    api
      .getUser(userId)
      .then((u) => {
        setProfile(u.profile);
        return refreshSaved(userId);
      })
      .catch((e: unknown) => {
        if (e instanceof ApiError && (e.status === 401 || e.status === 403 || e.status === 404)) {
          signOut();
          setUserId(null);
        }
      });
  }, [userId, refreshSaved]);

  const toggleSave = async (job: JobPosting, currentlySaved: boolean) => {
    if (!userId) return;
    if (currentlySaved) {
      await api.unsaveJob(userId, job.id);
      setSavedIds((prev) => {
        const next = new Set(prev);
        next.delete(job.id);
        return next;
      });
      setSavedJobs((prev) => prev.filter((j) => j.id !== job.id));
    } else {
      await api.interact(userId, job.id, "save");
      setSavedIds((prev) => new Set(prev).add(job.id));
      await refreshSaved(userId);
    }
  };

  if (!userId) {
    return (
      <Onboard
        onDone={(u: UserCreateResponse) => {
          store.set("cm_user", u.id);
          store.set("cm_token", u.token);
          setToken(u.token);
          setUserId(u.id);
          setProfile(u.profile);
        }}
      />
    );
  }

  return (
    <div className={chatOpen ? "shell with-panel" : "shell"}>
      <div className="wrap">
        <header>
          <h1>CareerMatch</h1>
          <nav>
            {(
              [
                ["recs", "For you"],
                ["search", "Search"],
                ["saved", `Saved (${savedIds.size})`],
              ] as const
            ).map(([k, l]) => (
              <button key={k} className={tab === k ? "on" : ""} onClick={() => setTab(k)}>
                {l}
              </button>
            ))}
            <button
              className={chatOpen ? "on" : ""}
              onClick={() => setChatOpen((o) => !o)}
              aria-expanded={chatOpen}
            >
              AI Chat
            </button>
            <button
              className="ghost"
              onClick={() => {
                signOut();
                setUserId(null);
                setSavedJobs([]);
                setSavedIds(new Set());
              }}
            >
              New resume
            </button>
          </nav>
        </header>
        {profile && <ProfileCard p={profile} />}
        {tab === "recs" && (
          <Recs userId={userId} savedIds={savedIds} onToggleSave={toggleSave} />
        )}
        {tab === "search" && (
          <Search userId={userId} savedIds={savedIds} onToggleSave={toggleSave} />
        )}
        {tab === "saved" && (
          <Saved
            userId={userId}
            jobs={savedJobs}
            savedIds={savedIds}
            onToggleSave={toggleSave}
            onRefresh={() => refreshSaved(userId)}
          />
        )}
      </div>

      {chatOpen && (
        <aside className="chat-panel" aria-label="AI Career Agent Panel">
          <div className="panel-head">
            <strong>AI Career Panel</strong>
            <button className="small ghost" onClick={() => setChatOpen(false)}>
              Close
            </button>
          </div>
          <Agent userId={userId} onSavedMutated={() => refreshSaved(userId)} />
        </aside>
      )}
    </div>
  );
}

function Onboard({ onDone }: { onDone: (u: UserCreateResponse) => void }) {
  const [text, setText] = useState("");
  const [file, setFile] = useState<File | null>(null);
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState("");

  const submit = async () => {
    setBusy(true);
    setErr("");
    try {
      onDone(file ? await api.uploadResume(file) : await api.createUser(text));
    } catch (e: unknown) {
      setErr(e instanceof Error ? e.message : "Failed to submit resume");
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="wrap narrow">
      <h1>CareerMatch</h1>
      <p className="muted">
        Upload your resume and get jobs ranked for you, with reasons and skill gaps.
      </p>
      <input
        type="file"
        accept=".pdf,.txt"
        onChange={(e) => setFile(e.target.files?.[0] ?? null)}
      />
      <p className="muted">or paste it:</p>
      <textarea
        rows={10}
        value={text}
        onChange={(e) => setText(e.target.value)}
        placeholder="Paste resume text..."
      />
      <button disabled={busy || (!file && text.length < 50)} onClick={submit}>
        {busy ? "Reading your resume..." : "Find my matches"}
      </button>
      {err && <p className="err">{err}</p>}
    </div>
  );
}

function ProfileCard({ p }: { p: UserProfile }) {
  return (
    <div className="profile">
      <strong>{p.headline}</strong> ·{" "}
      <span className="muted">
        {p.seniority}, {p.years_experience} yrs
      </span>
      <div className="chips">
        {(p.skills || []).slice(0, 14).map((s) => (
          <span key={s} className="chip">
            {s}
          </span>
        ))}
      </div>
    </div>
  );
}

interface JobListProps {
  userId: string;
  savedIds: Set<number>;
  onToggleSave: (job: JobPosting, currentlySaved: boolean) => Promise<void>;
}

function Recs({ userId, savedIds, onToggleSave }: JobListProps) {
  const [data, setData] = useState<RecommendResponse | null>(null);
  const [err, setErr] = useState("");

  const load = useCallback(() => {
    setData(null);
    setErr("");
    api
      .recommendations(userId)
      .then(setData)
      .catch((e: unknown) => setErr(e instanceof Error ? e.message : "Failed to load recommendations"));
  }, [userId]);

  useEffect(() => {
    load();
  }, [load]);

  if (err) return <p className="err">{err}</p>;
  if (!data) return <p className="muted">Ranking jobs for you...</p>;

  return (
    <>
      <p className="muted small">
        Retrieval → rerank → personalisation in {Math.round(data.timings_ms.total)} ms
        {data.cached ? " (cached)" : ""}
        <button className="link" onClick={load}>
          refresh
        </button>
      </p>
      {data.results.map((j) => (
        <JobCard
          key={j.id}
          job={j}
          userId={userId}
          isSaved={savedIds.has(j.id)}
          onToggleSave={onToggleSave}
          onDismiss={load}
        />
      ))}
    </>
  );
}

function Search({ userId, savedIds, onToggleSave }: JobListProps) {
  const [q, setQ] = useState("");
  const [loc, setLoc] = useState("");
  const [workMode, setWorkMode] = useState<WorkMode | "">("");
  const [seniority, setSeniority] = useState<Seniority | "">("");
  const [mode, setMode] = useState<RetrievalMode>("hybrid");
  const [res, setRes] = useState<SearchResponse | null>(null);
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState("");

  const go = async (e: FormEvent) => {
    e.preventDefault();
    setBusy(true);
    setErr("");
    try {
      const filters: SearchFilters = {};
      if (loc.trim()) filters.location = loc.trim();
      if (workMode) filters.work_mode = [workMode];
      if (seniority) filters.seniority = [seniority];
      setRes(await api.search(q, filters, mode));
    } catch (error: unknown) {
      setErr(error instanceof Error ? error.message : "Search failed");
    } finally {
      setBusy(false);
    }
  };

  return (
    <>
      <form className="search-form" onSubmit={go}>
        <div className="row">
          <input
            value={q}
            onChange={(e) => setQ(e.target.value)}
            placeholder="e.g. python backend intern"
          />
          <input
            value={loc}
            onChange={(e) => setLoc(e.target.value)}
            placeholder="location"
            style={{ maxWidth: 150 }}
          />
          <button disabled={busy || q.trim().length < 2}>{busy ? "Searching..." : "Search"}</button>
        </div>
        <div className="row small">
          <select value={workMode} onChange={(e) => setWorkMode(e.target.value as WorkMode | "")}>
            <option value="">Any work mode</option>
            <option value="remote">Remote</option>
            <option value="hybrid">Hybrid</option>
            <option value="onsite">Onsite</option>
          </select>
          <select value={seniority} onChange={(e) => setSeniority(e.target.value as Seniority | "")}>
            <option value="">Any seniority</option>
            <option value="intern">Intern</option>
            <option value="entry">Entry</option>
            <option value="mid">Mid</option>
            <option value="senior">Senior</option>
            <option value="lead">Lead</option>
          </select>
          <select value={mode} onChange={(e) => setMode(e.target.value as RetrievalMode)}>
            <option value="hybrid">Hybrid (BM25 + Dense + Rerank)</option>
            <option value="lexical">BM25 Lexical</option>
            <option value="dense">Dense Embeddings</option>
          </select>
        </div>
      </form>
      {err && <p className="err">{err}</p>}
      {res && (
        <p className="muted small">
          {res.candidates} candidates · {Math.round(res.timings_ms.total)} ms
          {res.cached ? " (Redis cache hit)" : ""}
        </p>
      )}
      {res?.results.map((j) => (
        <JobCard
          key={j.id}
          job={j}
          userId={userId}
          isSaved={savedIds.has(j.id)}
          onToggleSave={onToggleSave}
        />
      ))}
    </>
  );
}

function Saved({
  userId,
  jobs,
  savedIds,
  onToggleSave,
  onRefresh,
}: JobListProps & { jobs: JobPosting[]; onRefresh: () => void }) {
  return (
    <>
      <p className="muted small">
        {jobs.length} saved {jobs.length === 1 ? "job" : "jobs"}
        <button className="link" onClick={onRefresh}>
          refresh
        </button>
      </p>
      {jobs.length === 0 ? (
        <div className="card muted">
          No saved jobs yet. Click <b>Save</b> on any recommendation or search result, or ask the AI Career Panel to save jobs for you.
        </div>
      ) : (
        jobs.map((j) => (
          <JobCard
            key={j.id}
            job={j}
            userId={userId}
            isSaved={savedIds.has(j.id)}
            onToggleSave={onToggleSave}
          />
        ))
      )}
    </>
  );
}

interface JobCardProps {
  job: JobPosting;
  userId: string;
  isSaved: boolean;
  onToggleSave: (job: JobPosting, currentlySaved: boolean) => Promise<void>;
  onDismiss?: () => void;
}

function JobCard({ job, userId, isSaved, onToggleSave, onDismiss }: JobCardProps) {
  const [exp, setExp] = useState<MatchExplanation | null>(null);
  const [loading, setLoading] = useState(false);
  const [saving, setSaving] = useState(false);
  const [err, setErr] = useState("");

  const act = async (kind: "click" | "apply" | "dismiss") => {
    await api.interact(userId, job.id, kind);
    if (kind === "dismiss") onDismiss?.();
  };

  const handleSave = async () => {
    setSaving(true);
    setErr("");
    try {
      await onToggleSave(job, isSaved);
    } catch (e: unknown) {
      setErr(e instanceof Error ? e.message : "Could not update saved state");
    } finally {
      setSaving(false);
    }
  };

  const explain = async () => {
    setLoading(true);
    setErr("");
    try {
      setExp(await api.explain(userId, job.id));
    } catch (e: unknown) {
      setErr(e instanceof Error ? e.message : "Failed to explain match");
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="card">
      <div className="top">
        <div>
          <a
            href={job.url ?? "#"}
            target="_blank"
            rel="noreferrer"
            onClick={() => {
              void act("click");
            }}
          >
            <strong>{job.title}</strong>
          </a>
          <div className="muted">
            {job.company} · {job.location ?? "Unspecified"} · {job.work_mode} · {job.seniority}
          </div>
        </div>
        <div className="actions">
          <button
            className={isSaved ? "small" : "small ghost"}
            onClick={() => void handleSave()}
            disabled={saving}
          >
            {isSaved ? "Saved" : "Save"}
          </button>
          {onDismiss && (
            <button
              className="small ghost"
              onClick={() => {
                void act("dismiss");
              }}
            >
              Not for me
            </button>
          )}
        </div>
      </div>
      <div className="chips">
        {job.skills.slice(0, 8).map((s) => (
          <span key={s} className="chip">
            {s}
          </span>
        ))}
      </div>
      {!exp && (
        <button className="link" onClick={() => void explain()} disabled={loading}>
          {loading ? "Thinking..." : "Why this fits?"}
        </button>
      )}
      {err && <p className="err small">{err}</p>}
      {exp && (
        <div className="exp">
          <div>
            <b>Fit {exp.fit_score}/100</b> · {exp.seniority_fit}
          </div>
          <p>{exp.fit_summary}</p>
          <div className="small">
            <b>You have:</b> {exp.matched_skills.join(", ") || "—"}
          </div>
          <div className="small">
            <b>Gaps:</b> {exp.missing_skills.join(", ") || "—"}
          </div>
          {exp.next_steps?.length > 0 && (
            <ul className="small">
              {exp.next_steps.map((s, i) => (
                <li key={i}>{s}</li>
              ))}
            </ul>
          )}
        </div>
      )}
    </div>
  );
}

function Agent({ userId, onSavedMutated }: { userId: string; onSavedMutated: () => void }) {
  const [session] = useState<string>(() => {
    const existing = store.get("cm_session");
    if (existing) return existing;
    const s = crypto.randomUUID();
    store.set("cm_session", s);
    return s;
  });
  const [msgs, setMsgs] = useState<ChatMessage[]>([]);
  const [text, setText] = useState("");
  const [busy, setBusy] = useState(false);

  const send = async (e: FormEvent) => {
    e.preventDefault();
    const m = text.trim();
    if (!m) return;
    setMsgs((x) => [...x, { role: "user", content: m }]);
    setText("");
    setBusy(true);
    try {
      const r = await api.chat(userId, session, m);
      setMsgs((x) => [...x, { role: "assistant", content: r.reply, tools: r.tool_calls }]);
      if (r.tool_calls.some((t) => t.tool === "save_job")) {
        onSavedMutated();
      }
    } catch (err: unknown) {
      const message = err instanceof Error ? err.message : "Chat failed";
      setMsgs((x) => [...x, { role: "assistant", content: "Error: " + message }]);
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="chat">
      <div className="chat-scroll">
        {msgs.length === 0 && (
          <p className="muted small">
            Try: “Find remote Python internships and save the best one” or “What skills am I missing for job 22?”
          </p>
        )}
        {msgs.map((m, i) => (
          <div key={i} className={"msg " + m.role}>
            {m.tools && m.tools.length > 0 && (
              <div className="tools">tools: {m.tools.map((t) => t.tool).join(" → ")}</div>
            )}
            <div className="content">{m.content}</div>
          </div>
        ))}
        {busy && <p className="muted small">Agent is working...</p>}
      </div>
      <form className="row" onSubmit={(e) => void send(e)}>
        <input
          value={text}
          onChange={(e) => setText(e.target.value)}
          placeholder="Ask the career agent..."
        />
        <button disabled={busy}>Send</button>
      </form>
    </div>
  );
}
