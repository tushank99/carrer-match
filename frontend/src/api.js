const BASE = import.meta.env.VITE_API_URL || "";

async function req(path, opts = {}) {
  const r = await fetch(BASE + path, opts);
  if (!r.ok) throw new Error(`${r.status}: ${(await r.text()).slice(0, 200)}`);
  return r.json();
}
const json = (body) => ({ method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify(body) });

export const api = {
  uploadResume: (file, name) => {
    const fd = new FormData();
    fd.append("file", file);
    if (name) fd.append("name", name);
    return req("/v1/users/upload", { method: "POST", body: fd });
  },
  createUser: (resume_text, name) => req("/v1/users", json({ resume_text, name })),
  getUser: (id) => req(`/v1/users/${id}`),
  recommendations: (id, filters = {}) => req(`/v1/users/${id}/recommendations`, json({ limit: 10, filters })),
  search: (query, filters = {}) => req("/v1/search", json({ query, filters, limit: 15 })),
  explain: (userId, jobId) => req(`/v1/users/${userId}/jobs/${jobId}/explain`),
  interact: (user_id, job_id, kind) => req("/v1/interactions", json({ user_id, job_id, kind })),
  chat: (user_id, session_id, message) => req("/v1/agent/chat", json({ user_id, session_id, message })),
};
