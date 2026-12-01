import { getSupabase } from "./supabase";

const API_URL = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";

export type Repository = {
  id: string;
  user_id: string;
  github_repo_id: number;
  name: string;
  owner: string;
  url: string;
  default_branch: string;
  indexed_commit_sha: string | null;
  chunk_count?: number;
};

export type IngestionJob = {
  id: string;
  status: "pending" | "running" | "completed" | "failed";
  progress: number;
  error_message: string | null;
};

export type Source = {
  chunk_id: string;
  file_path: string | null;
  line_number: number | null;
  distance: number | null;
};

export type Profile = {
  id: string;
  username: string | null;
  full_name: string | null;
  avatar_url: string | null;
  role: string;
};

export type ChatResponse = {
  conversation_id: string;
  run_id: string;
  answer: string;
  plan: string[];
  sources: Source[];
  tokens: number;
};

export type Health = {
  status: string;
  database?: string;
  pgvector?: string | null;
  tables?: string[];
  detail?: string;
};

/** Current Supabase access token, or null when signed out / not configured. */
async function accessToken(): Promise<string | null> {
  const supabase = getSupabase();
  if (!supabase) return null;
  const { data } = await supabase.auth.getSession();
  return data.session?.access_token ?? null;
}

/** Refresh the Supabase session once; returns true when a new token is available. */
async function refreshSession(): Promise<boolean> {
  const supabase = getSupabase();
  if (!supabase) return false;
  const { data, error } = await supabase.auth.refreshSession();
  return Boolean(!error && data.session);
}

async function clearLocalSession(): Promise<void> {
  const supabase = getSupabase();
  if (!supabase) return;
  const { error } = await supabase.auth.signOut({ scope: "local" });
  if (error) {
    throw new Error(`Could not clear the expired session: ${error.message}`);
  }
}

/**
 * Failed API call. `githubReconnect` marks the GitHub authorization problems the
 * user has to fix by signing in with GitHub again (missing or revoked access).
 */
export class ApiError extends Error {
  status: number;
  githubReconnect: boolean;

  constructor(message: string, status: number, githubReconnect = false) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.githubReconnect = githubReconnect;
  }
}

async function request<T>(path: string, init?: RequestInit, allowRetry = true): Promise<T> {
  const token = await accessToken();
  const res = await fetch(`${API_URL}${path}`, {
    ...init,
    headers: {
      "Content-Type": "application/json",
      ...(token ? { Authorization: `Bearer ${token}` } : {}),
      ...(init?.headers ?? {}),
    },
    cache: "no-store",
  });

  // GitHub authorization failures also return 401/403, but they need a GitHub
  // reconnect — not a fresh Supabase session and not a forced sign-out.
  const githubReconnect = res.headers.get("X-GitHub-Reconnect") === "1";

  if (res.status === 401 && !githubReconnect) {
    if (allowRetry && (await refreshSession())) {
      return request<T>(path, init, false);
    }
    await clearLocalSession();
    throw new Error("Your session expired — please sign in with GitHub again.");
  }

  const text = await res.text();
  let payload: unknown = null;
  try {
    payload = text ? JSON.parse(text) : null;
  } catch {
    payload = text;
  }

  if (!res.ok) {
    const detail =
      payload && typeof payload === "object" && "detail" in payload
        ? String((payload as { detail: unknown }).detail)
        : `Request failed (${res.status})`;
    throw new ApiError(detail, res.status, githubReconnect);
  }
  return payload as T;
}

export const api = {
  health: () => request<Health>("/api/health"),

  me: () =>
    request<{
      user: Profile;
      provider: string;
      github: {
        github_username: string | null;
        has_repository_token: boolean;
      } | null;
    }>("/api/auth/me"),

  /** Store the GitHub OAuth token from Supabase so the backend reads *your* repos. */
  linkGitHub: (accessToken: string) =>
    request<{ linked: boolean; github_username: string | null }>("/api/auth/github/link", {
      method: "POST",
      body: JSON.stringify({ access_token: accessToken }),
    }),

  syncRepos: () =>
    request<{
      count: number;
      repositories: Repository[];
      source: "user" | "app_installation";
      removed: number;
    }>("/api/repos/sync", { method: "POST" }),

  listRepos: () => request<{ repositories: Repository[] }>("/api/repos"),

  repoDetail: (repoId: string) =>
    request<{ repository: Repository; job: IngestionJob | null; chunks: number }>(
      `/api/repos/${repoId}`,
    ),

  indexRepo: (repoId: string) =>
    request<{ status: string; repo_id: string; job_id: string }>(`/api/repos/${repoId}/index`, {
      method: "POST",
    }),

  chat: (body: {
    repo_id: string;
    question: string;
    conversation_id?: string | null;
  }) =>
    request<ChatResponse>("/api/chat", {
      method: "POST",
      body: JSON.stringify(body),
    }),
};
