export type WorkMode = "remote" | "hybrid" | "onsite" | "unknown";
export type Seniority = "intern" | "entry" | "mid" | "senior" | "lead" | "unknown";
export type RetrievalMode = "hybrid" | "lexical" | "dense";
export type InteractionKind = "click" | "save" | "apply" | "dismiss";

export interface SearchFilters {
  location?: string;
  country?: string;
  work_mode?: WorkMode[];
  seniority?: Seniority[];
  posted_within_days?: number;
  companies?: string[];
  skills_any?: string[];
  include_archive?: boolean;
  exclude_ids?: number[];
}

export interface UserProfile {
  headline: string;
  target_roles: string[];
  skills: string[];
  years_experience: number;
  seniority: Exclude<Seniority, "unknown">;
  preferred_locations: string[];
  summary: string;
}

export interface UserCreateResponse {
  id: string;
  token: string;
  profile: UserProfile;
}

export interface UserResponse {
  id: string;
  name: string | null;
  profile: UserProfile;
  created_at: string;
}

export interface JobPosting {
  id: number;
  title: string;
  company: string;
  location: string | null;
  country?: string | null;
  work_mode: WorkMode | string;
  seniority: Seniority | string;
  skills: string[];
  url: string | null;
  posted_at: string | null;
  snippet: string;
  score?: number;
  scores?: Record<string, number>;
  saved_at?: string | null;
  debug?: Record<string, unknown> | null;
}

export interface TimingsMs {
  total: number;
  cached?: number;
  cache_hit?: number;
  [stage: string]: number | undefined;
}

export interface SearchResponse {
  results: JobPosting[];
  candidates: number;
  timings_ms: TimingsMs;
  cached?: boolean;
}

export interface RecommendResponse {
  query: string;
  timings_ms: TimingsMs;
  results: JobPosting[];
  cached?: boolean;
}

export interface SavedJobsResponse {
  results: JobPosting[];
  saved_ids: number[];
}

export interface MatchExplanation {
  fit_score: number;
  fit_summary: string;
  matched_skills: string[];
  missing_skills: string[];
  seniority_fit: "under-qualified" | "good match" | "over-qualified";
  next_steps: string[];
  cached?: boolean;
  model?: string;
}

export interface ToolCallTrace {
  tool: string;
  args: Record<string, unknown>;
}

export interface ChatResponse {
  reply: string;
  tool_calls: ToolCallTrace[];
  model: string;
}

export interface ChatMessage {
  role: "user" | "assistant";
  content: string;
  tools?: ToolCallTrace[];
}
