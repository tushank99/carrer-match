import { useEffect, useState } from "react";
import { api } from "./api.js";

const store = {
  get: (k) => { try { return localStorage.getItem(k); } catch { return null; } },
  set: (k, v) => { try { localStorage.setItem(k, v); } catch { /* private mode */ } },
  del: (k) => { try { localStorage.removeItem(k); } catch { /* ignore */ } },
};

export default function App() {
  const [userId, setUserId] = useState(store.get("cm_user"));
  const [profile, setProfile] = useState(null);
  const [tab, setTab] = useState("recs");

  useEffect(() => {
    if (userId) api.getUser(userId).then((u) => setProfile(u.profile)).catch(() => { store.del("cm_user"); setUserId(null); });
  }, [userId]);

  if (!userId) return <Onboard onDone={(u) => { store.set("cm_user", u.id); setUserId(u.id); setProfile(u.profile); }} />;

  return (
    <div className="wrap">
      <header>
        <h1>CareerMatch</h1>
        <nav>
          {[["recs", "For you"], ["search", "Search"], ["agent", "Career agent"]].map(([k, l]) => (
            <button key={k} className={tab === k ? "on" : ""} onClick={() => setTab(k)}>{l}</button>
          ))}
          <button className="ghost" onClick={() => { store.del("cm_user"); setUserId(null); }}>New resume</button>
        </nav>
      </header>
      {profile && <ProfileCard p={profile} />}
      {tab === "recs" && <Recs userId={userId} />}
      {tab === "search" && <Search userId={userId} />}
      {tab === "agent" && <Agent userId={userId} />}
    </div>
  );
}

function Onboard({ onDone }) {
  const [text, setText] = useState("");
  const [file, setFile] = useState(null);
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState("");
  const submit = async () => {
    setBusy(true); setErr("");
    try { onDone(file ? await api.uploadResume(file) : await api.createUser(text)); }
    catch (e) { setErr(e.message); } finally { setBusy(false); }
  };
  return (
    <div className="wrap narrow">
      <h1>CareerMatch</h1>
      <p className="muted">Upload your resume and get jobs ranked for you, with reasons and skill gaps.</p>
      <input type="file" accept=".pdf,.txt" onChange={(e) => setFile(e.target.files[0])} />
      <p className="muted">or paste it:</p>
      <textarea rows={10} value={text} onChange={(e) => setText(e.target.value)} placeholder="Paste resume text..." />
      <button disabled={busy || (!file && text.length < 50)} onClick={submit}>{busy ? "Reading your resume..." : "Find my matches"}</button>
      {err && <p className="err">{err}</p>}
    </div>
  );
}

function ProfileCard({ p }) {
  return (
    <div className="profile">
      <strong>{p.headline}</strong> · <span className="muted">{p.seniority}, {p.years_experience} yrs</span>
      <div className="chips">{(p.skills || []).slice(0, 14).map((s) => <span key={s} className="chip">{s}</span>)}</div>
    </div>
  );
}

function Recs({ userId }) {
  const [data, setData] = useState(null);
  const [err, setErr] = useState("");
  const load = () => { setData(null); api.recommendations(userId).then(setData).catch((e) => setErr(e.message)); };
  useEffect(load, [userId]);
  if (err) return <p className="err">{err}</p>;
  if (!data) return <p className="muted">Ranking jobs for you...</p>;
  return (
    <>
      <p className="muted small">Retrieval → rerank → personalisation in {Math.round(data.timings_ms.total)} ms
        <button className="link" onClick={load}>refresh</button></p>
      {data.results.map((j) => <JobCard key={j.id} job={j} userId={userId} onAction={load} />)}
    </>
  );
}

function Search({ userId }) {
  const [q, setQ] = useState("");
  const [loc, setLoc] = useState("");
  const [res, setRes] = useState(null);
  const go = async (e) => {
    e.preventDefault();
    setRes(await api.search(q, loc ? { location: loc } : {}));
  };
  return (
    <>
      <form className="row" onSubmit={go}>
        <input value={q} onChange={(e) => setQ(e.target.value)} placeholder="e.g. python backend intern" />
        <input value={loc} onChange={(e) => setLoc(e.target.value)} placeholder="location" style={{ maxWidth: 160 }} />
        <button disabled={q.length < 2}>Search</button>
      </form>
      {res && <p className="muted small">{res.candidates} candidates · {Math.round(res.timings_ms.total)} ms</p>}
      {res?.results.map((j) => <JobCard key={j.id} job={j} userId={userId} />)}
    </>
  );
}

function JobCard({ job, userId, onAction }) {
  const [exp, setExp] = useState(null);
  const [loading, setLoading] = useState(false);
  const [saved, setSaved] = useState(false);
  const act = async (kind) => { await api.interact(userId, job.id, kind); if (kind === "save") setSaved(true); if (kind === "dismiss") onAction?.(); };
  const explain = async () => {
    setLoading(true);
    try { setExp(await api.explain(userId, job.id)); } finally { setLoading(false); }
  };
  return (
    <div className="card">
      <div className="top">
        <div>
          <a href={job.url} target="_blank" rel="noreferrer" onClick={() => act("click")}><strong>{job.title}</strong></a>
          <div className="muted">{job.company} · {job.location} · {job.work_mode} · {job.seniority}</div>
        </div>
        <div className="actions">
          <button className="small" onClick={() => act("save")} disabled={saved}>{saved ? "Saved" : "Save"}</button>
          {onAction && <button className="small ghost" onClick={() => act("dismiss")}>Not for me</button>}
        </div>
      </div>
      <div className="chips">{job.skills.slice(0, 8).map((s) => <span key={s} className="chip">{s}</span>)}</div>
      {!exp && <button className="link" onClick={explain} disabled={loading}>{loading ? "Thinking..." : "Why this fits?"}</button>}
      {exp && (
        <div className="exp">
          <div><b>Fit {exp.fit_score}/100</b> · {exp.seniority_fit}</div>
          <p>{exp.fit_summary}</p>
          <div className="small"><b>You have:</b> {exp.matched_skills.join(", ") || "—"}</div>
          <div className="small"><b>Gaps:</b> {exp.missing_skills.join(", ") || "—"}</div>
          {exp.next_steps?.length > 0 && <ul className="small">{exp.next_steps.map((s, i) => <li key={i}>{s}</li>)}</ul>}
        </div>
      )}
    </div>
  );
}

function Agent({ userId }) {
  const [session] = useState(() => store.get("cm_session") || (() => { const s = crypto.randomUUID(); store.set("cm_session", s); return s; })());
  const [msgs, setMsgs] = useState([]);
  const [text, setText] = useState("");
  const [busy, setBusy] = useState(false);
  const send = async (e) => {
    e.preventDefault();
    const m = text.trim();
    if (!m) return;
    setMsgs((x) => [...x, { role: "user", content: m }]); setText(""); setBusy(true);
    try {
      const r = await api.chat(userId, session, m);
      setMsgs((x) => [...x, { role: "assistant", content: r.reply, tools: r.tool_calls }]);
    } catch (err) {
      setMsgs((x) => [...x, { role: "assistant", content: "Error: " + err.message }]);
    } finally { setBusy(false); }
  };
  return (
    <div className="chat">
      {msgs.length === 0 && <p className="muted">Try: “Find remote Python internships and save the best one” or “What skills am I missing for job 22?”</p>}
      {msgs.map((m, i) => (
        <div key={i} className={"msg " + m.role}>
          {m.tools?.length > 0 && <div className="tools">tools: {m.tools.map((t) => t.tool).join(" → ")}</div>}
          <div className="content">{m.content}</div>
        </div>
      ))}
      {busy && <p className="muted">Agent is working...</p>}
      <form className="row" onSubmit={send}>
        <input value={text} onChange={(e) => setText(e.target.value)} placeholder="Ask the career agent..." />
        <button disabled={busy}>Send</button>
      </form>
    </div>
  );
}
