import type {
  ChatResponse,
  InteractionKind,
  MatchExplanation,
  RecommendResponse,
  RetrievalMode,
  SavedJobsResponse,
  SearchFilters,
  SearchResponse,
  UserCreateResponse,
  UserResponse,
} from "./types";

// Same-origin in production (Caddy serves UI + API); set VITE_API_URL only if the API lives elsewhere.
const BASE: string = import.meta.env.VITE_API_URL || "";

let token: string | null = null;
export const setToken = (t: string | null): void => {
  token = t;
};

export class ApiError extends Error {
  status: number;
  constructor(message: string, status: number) {
    super(message);
    this.status = status;
  }
}

async function req<T>(path: string, opts: RequestInit = {}): Promise<T> {
  const headers = new Headers(opts.headers);
  if (token) headers.set("authorization", `Bearer ${token}`);
  const r = await fetch(BASE + path, { ...opts, headers });
  if (!r.ok) {
    let msg = `${r.status}`;
    try {
      const data = (await r.json()) as { detail?: unknown };
      if (data.detail) {
        msg = typeof data.detail === "string" ? data.detail : JSON.stringify(data.detail);
      }
    } catch {
      /* non-JSON error */
    }
    throw new ApiError(msg, r.status);
  }
  return r.json() as Promise<T>;
}

const jsonPost = (body: unknown): RequestInit => ({
  method: "POST",
  headers: { "content-type": "application/json" },
  body: JSON.stringify(body),
});

export const api = {
  uploadResume: (file: File, name?: string): Promise<UserCreateResponse> => {
    const fd = new FormData();
    fd.append("file", file);
    if (name) fd.append("name", name);
    return req<UserCreateResponse>("/v1/users/upload", { method: "POST", body: fd });
  },
  createUser: (resume_text: string, name?: string): Promise<UserCreateResponse> =>
    req<UserCreateResponse>("/v1/users", jsonPost({ resume_text, name })),
  getUser: (id: string): Promise<UserResponse> => req<UserResponse>(`/v1/users/${id}`),
  recommendations: (id: string, filters: SearchFilters = {}): Promise<RecommendResponse> =>
    req<RecommendResponse>(`/v1/users/${id}/recommendations`, jsonPost({ limit: 10, filters })),
  search: (
    query: string,
    filters: SearchFilters = {},
    mode: RetrievalMode = "hybrid",
  ): Promise<SearchResponse> =>
    req<SearchResponse>("/v1/search", jsonPost({ query, filters, mode, limit: 15 })),
  savedJobs: (userId: string): Promise<SavedJobsResponse> =>
    req<SavedJobsResponse>(`/v1/users/${userId}/saved`),
  unsaveJob: (userId: string, jobId: number): Promise<{ ok: boolean }> =>
    req<{ ok: boolean }>(`/v1/users/${userId}/saved/${jobId}`, { method: "DELETE" }),
  explain: (userId: string, jobId: number): Promise<MatchExplanation> =>
    req<MatchExplanation>(`/v1/users/${userId}/jobs/${jobId}/explain`),
  interact: (user_id: string, job_id: number, kind: InteractionKind): Promise<{ ok: boolean }> =>
    req<{ ok: boolean }>("/v1/interactions", jsonPost({ user_id, job_id, kind })),
  chat: (user_id: string, session_id: string, message: string): Promise<ChatResponse> =>
    req<ChatResponse>("/v1/agent/chat", jsonPost({ user_id, session_id, message })),
};
