"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import {
  ArrowUp,
  Bot,
  Check,
  ChevronDown,
  Code2,
  ExternalLink,
  GitBranch,
  LoaderCircle,
  MessageSquareText,
  RefreshCw,
  Sparkles,
} from "lucide-react";
import {
  api,
  ApiError,
  type IngestionJob,
  type Profile,
  type Repository,
  type Source,
} from "@/lib/api";
import { getSupabase, isSupabaseConfigured } from "@/lib/supabase";

type ChatMessage = {
  role: "user" | "assistant";
  content: string;
  sources?: Source[];
  plan?: string[];
};

type CoverageNotice = {
  repoId: string;
  message: string;
  expiresAt: number;
};

const COVERAGE_NOTICE_STORAGE_KEY = "codebase-rag-coverage-notice";
const COVERAGE_NOTICE_DURATION_MS = 3 * 60 * 1000;

/**
 * Supabase reports OAuth failures in the redirect URL (`#error=…` or `?error=…`)
 * before any session exists. Without this the page silently stays signed out.
 */
function oauthErrorFromUrl(): string | null {
  if (typeof window === "undefined") return null;
  const hash = new URLSearchParams(window.location.hash.replace(/^#/, ""));
  const query = new URLSearchParams(window.location.search);
  const description = hash.get("error_description") ?? query.get("error_description");
  const code =
    hash.get("error_code") ?? query.get("error_code") ?? hash.get("error") ?? query.get("error");
  return description ?? code;
}

export default function Home() {
  const [signedIn, setSignedIn] = useState(false);
  const [profile, setProfile] = useState<Profile | null>(null);
  const [email, setEmail] = useState<string | null>(null);
  const [repos, setRepos] = useState<Repository[]>([]);
  const [selectedRepo, setSelectedRepo] = useState<Repository | null>(null);
  const [job, setJob] = useState<IngestionJob | null>(null);
  const [coverageNotice, setCoverageNotice] = useState<CoverageNotice | null>(null);
  const [chunkCount, setChunkCount] = useState(0);
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [conversationId, setConversationId] = useState<string | null>(null);
  const [input, setInput] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [needsGitHubReconnect, setNeedsGitHubReconnect] = useState(false);
  const bottomRef = useRef<HTMLDivElement | null>(null);
  const repoSelectionVersion = useRef(0);
  const selectedRepoIdRef = useRef<string | null>(null);
  const pollingRepos = useRef(new Set<string>());

  const loadSession = useCallback(async () => {
    try {
      // Supabase exposes the GitHub OAuth token (provider_token) after the
      // redirect. Hand it to the backend once so repositories are listed and
      // indexed with this user's own GitHub access.
      const supabase = getSupabase();
      const session = supabase
        ? (await supabase.auth.getSession()).data.session
        : null;
      if (session?.provider_token) {
        try {
          await api.linkGitHub(session.provider_token);
          setNeedsGitHubReconnect(false);
        } catch (linkError) {
          setError(
            `Could not connect your GitHub repositories: ${(linkError as Error).message}`,
          );
        }
      }

      const { user } = await api.me();
      setProfile(user);
      const { repositories } = await api.listRepos();
      setRepos(repositories);
      setSignedIn(true);
      // Drop the one-time OAuth ?code= from the address bar.
      if (new URLSearchParams(window.location.search).has("code")) {
        window.history.replaceState({}, "", window.location.pathname);
      }
    } catch (err) {
      setError((err as Error).message);
      setProfile(null);
      setRepos([]);
      setSignedIn(false);
    }
  }, []);

  // Surface OAuth failures (wrong secret, denied consent, …) and clear the URL.
  useEffect(() => {
    const message = oauthErrorFromUrl();
    if (!message) return;
    setError(message);
    window.history.replaceState({}, "", window.location.pathname);
  }, []);

  // Track the Supabase session (the OAuth redirect is consumed by the SDK).
  useEffect(() => {
    const supabase = getSupabase();
    if (!supabase) return;

    void supabase.auth.getSession().then(({ data }) => {
      setEmail(data.session?.user.email ?? null);
      if (data.session) void loadSession();
    });

    const { data: listener } = supabase.auth.onAuthStateChange((_event, session) => {
      setEmail(session?.user.email ?? null);
      if (session) {
        void loadSession();
      } else {
        selectedRepoIdRef.current = null;
        repoSelectionVersion.current += 1;
        setSignedIn(false);
        setProfile(null);
        setRepos([]);
        setSelectedRepo(null);
        setJob(null);
        setCoverageNotice(null);
        window.sessionStorage.removeItem(COVERAGE_NOTICE_STORAGE_KEY);
        setMessages([]);
        setConversationId(null);
      }
    });

    return () => listener.subscription.unsubscribe();
  }, [loadSession]);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, busy]);

  useEffect(() => {
    const stored = window.sessionStorage.getItem(COVERAGE_NOTICE_STORAGE_KEY);
    if (!stored) return;
    try {
      const notice = JSON.parse(stored) as CoverageNotice;
      if (
        typeof notice.repoId === "string" &&
        typeof notice.message === "string" &&
        typeof notice.expiresAt === "number" &&
        notice.expiresAt > Date.now()
      ) {
        setCoverageNotice(notice);
      } else {
        window.sessionStorage.removeItem(COVERAGE_NOTICE_STORAGE_KEY);
      }
    } catch {
      window.sessionStorage.removeItem(COVERAGE_NOTICE_STORAGE_KEY);
    }
  }, []);

  useEffect(() => {
    if (!coverageNotice) return;
    const delay = Math.max(0, coverageNotice.expiresAt - Date.now());
    const timer = window.setTimeout(() => {
      setCoverageNotice((current) => {
        if (current?.expiresAt !== coverageNotice.expiresAt) return current;
        window.sessionStorage.removeItem(COVERAGE_NOTICE_STORAGE_KEY);
        return null;
      });
    }, delay);
    return () => window.clearTimeout(timer);
  }, [coverageNotice]);

  const signIn = async () => {
    const supabase = getSupabase();
    if (!supabase) {
      setError("Supabase is not configured — set NEXT_PUBLIC_SUPABASE_URL and NEXT_PUBLIC_SUPABASE_ANON_KEY.");
      return;
    }
    setError(null);
    const { error: authError } = await supabase.auth.signInWithOAuth({
      provider: "github",
      // `repo` lets the backend read this user's private repositories (read-only
      // GETs; indexing never writes to GitHub).
      options: { redirectTo: window.location.origin, scopes: "repo" },
    });
    if (authError) setError(authError.message);
  };

  const signOut = async () => {
    await getSupabase()?.auth.signOut();
    selectedRepoIdRef.current = null;
    repoSelectionVersion.current += 1;
    setNeedsGitHubReconnect(false);
    setSignedIn(false);
    setProfile(null);
    setEmail(null);
    setRepos([]);
    setSelectedRepo(null);
    setJob(null);
    setCoverageNotice(null);
    window.sessionStorage.removeItem(COVERAGE_NOTICE_STORAGE_KEY);
    setMessages([]);
    setConversationId(null);
  };

  /** Show the GitHub reconnect prompt when the API reports a GitHub auth problem. */
  const reportError = useCallback((err: unknown) => {
    if (err instanceof ApiError && err.githubReconnect) {
      setNeedsGitHubReconnect(true);
    }
    setError((err as Error).message);
  }, []);

  const syncRepos = async () => {
    setBusy(true);
    setError(null);
    try {
      await api.syncRepos();
      const { repositories } = await api.listRepos();
      setRepos(repositories);
      setNeedsGitHubReconnect(false);
    } catch (err) {
      reportError(err);
    } finally {
      setBusy(false);
    }
  };

  const updateRepoChunkCount = useCallback((repoId: string, chunks: number) => {
    setRepos((current) =>
      current.map((repo) =>
        repo.id === repoId ? { ...repo, chunk_count: chunks } : repo,
      ),
    );
    setSelectedRepo((current) =>
      current?.id === repoId ? { ...current, chunk_count: chunks } : current,
    );
  }, []);

  const updateIngestionJob = useCallback((repoId: string, nextJob: IngestionJob | null) => {
    if (!nextJob) return;
    setJob((current) => {
      if (
        current?.id === nextJob.id &&
        (current.status === "completed" || current.status === "failed") &&
        nextJob.status === "running"
      ) {
        return current;
      }
      return nextJob;
    });
    if (nextJob.error_message?.startsWith("Index coverage:")) {
      const notice: CoverageNotice = {
        repoId,
        message: nextJob.error_message,
        expiresAt: Date.now() + COVERAGE_NOTICE_DURATION_MS,
      };
      window.sessionStorage.setItem(
        COVERAGE_NOTICE_STORAGE_KEY,
        JSON.stringify(notice),
      );
      setCoverageNotice(notice);
    }
  }, []);

  const selectRepo = async (repo: Repository) => {
    const sameRepo = selectedRepoIdRef.current === repo.id;
    selectedRepoIdRef.current = repo.id;
    const selectionVersion = ++repoSelectionVersion.current;
    setSelectedRepo(repo);
    setMessages([]);
    setConversationId(null);
    setJob(null);
    if (!sameRepo) {
      setCoverageNotice(null);
      window.sessionStorage.removeItem(COVERAGE_NOTICE_STORAGE_KEY);
    }
    setChunkCount(repo.chunk_count ?? 0);
    try {
      const detail = await api.repoDetail(repo.id);
      if (selectionVersion !== repoSelectionVersion.current) return;
      updateIngestionJob(repo.id, detail.job);
      setChunkCount(detail.chunks);
      updateRepoChunkCount(repo.id, detail.chunks);
    } catch (err) {
      setError((err as Error).message);
    }
  };

  const pollJob = useCallback(async (repoId: string) => {
    if (pollingRepos.current.has(repoId)) return;
    pollingRepos.current.add(repoId);
    const selectionVersion = repoSelectionVersion.current;
    try {
      const detail = await api.repoDetail(repoId);
      if (
        selectionVersion !== repoSelectionVersion.current ||
        selectedRepoIdRef.current !== repoId
      ) {
        return;
      }
      updateIngestionJob(repoId, detail.job);
      setChunkCount(detail.chunks);
      updateRepoChunkCount(repoId, detail.chunks);
    } finally {
      pollingRepos.current.delete(repoId);
    }
  }, [updateIngestionJob, updateRepoChunkCount]);

  const indexRepo = async () => {
    if (!selectedRepo) return;
    setError(null);
    try {
      const started = await api.indexRepo(selectedRepo.id);
      updateIngestionJob(selectedRepo.id, {
        id: started.job_id,
        status: "running",
        progress: 0,
        error_message: null,
      });
      await pollJob(selectedRepo.id);
    } catch (err) {
      reportError(err);
    }
  };

  // Poll while an ingestion job is running.
  useEffect(() => {
    if (!selectedRepo || job?.status !== "running") return;
    const timer = setInterval(() => {
      void pollJob(selectedRepo.id);
    }, 2500);
    return () => clearInterval(timer);
  }, [selectedRepo, job?.status, pollJob]);

  const send = async (e: React.FormEvent) => {
    e.preventDefault();
    const question = input.trim();
    if (!question || !selectedRepo || !signedIn || busy) return;

    setInput("");
    setError(null);
    setMessages((prev) => [...prev, { role: "user", content: question }]);
    setBusy(true);

    try {
      const res = await api.chat({
        repo_id: selectedRepo.id,
        question,
        conversation_id: conversationId,
      });
      setConversationId(res.conversation_id);
      setMessages((prev) => [
        ...prev,
        { role: "assistant", content: res.answer, sources: res.sources, plan: res.plan },
      ]);
    } catch (err) {
      const message = (err as Error).message;
      setError(message);
      setMessages((prev) => [...prev, { role: "assistant", content: `⚠️ ${message}` }]);
    } finally {
      setBusy(false);
    }
  };

  const canChat = Boolean(selectedRepo) && chunkCount > 0 && !busy;
  const indexing = job?.status === "running";
  const account = profile?.username ?? profile?.full_name ?? email ?? profile?.id.slice(0, 8);
  const suggestions = [
    "How does authentication work?",
    "Where is the database schema defined?",
    "Explain the request flow for chat.",
  ];

  return (
    <div className="app-shell flex h-dvh min-h-0 overflow-hidden text-slate-100">
      <aside className="sidebar hidden w-[292px] shrink-0 flex-col border-r border-white/[0.07] p-5 lg:flex">
        <a href="#" className="brand-lockup mb-8 flex items-center gap-3">
          <span className="brand-mark"><Code2 size={20} /></span>
          <span>
            <span className="block text-[15px] font-semibold tracking-tight text-white">Codebase RAG</span>
            <span className="mt-0.5 block text-[11px] text-slate-500">Understand your code, faster</span>
          </span>
        </a>

        <div className="mb-3 flex items-center justify-between px-1">
          <span className="section-label">YOUR WORKSPACE</span>
          {signedIn && (
            <button onClick={() => void syncRepos()} disabled={busy} className="icon-button" aria-label="Sync repositories" title="Sync repositories">
              <RefreshCw size={14} className={busy ? "animate-spin" : ""} />
            </button>
          )}
        </div>

        {signedIn ? (
          <>
            <div className="mb-3 flex items-center gap-2 rounded-xl border border-white/[0.07] bg-white/[0.025] p-3">
              <div className="avatar">{(account ?? "U").slice(0, 1).toUpperCase()}</div>
              <div className="min-w-0 flex-1">
                <p className="truncate text-xs font-medium text-slate-200">{account ? `@${account}` : "GitHub account"}</p>
                <p className="mt-0.5 text-[10px] text-emerald-400">Connected</p>
              </div>
              <button onClick={() => void signOut()} className="text-[11px] text-slate-500 transition hover:text-white">Sign out</button>
            </div>
            <div className="mb-2 flex items-center justify-between px-1">
              <span className="section-label">Repositories</span>
              <span className="text-[10px] text-slate-600">{repos.length}</span>
            </div>
            <div className="flex-1 space-y-1 overflow-y-auto pr-1">
              {repos.length === 0 && (
                <div className="rounded-xl border border-dashed border-white/10 p-4 text-xs leading-5 text-slate-500">
                  No repositories yet. Sync your GitHub repositories to get started.
                </div>
              )}
              {repos.map((repo) => (
                <button
                  key={repo.id}
                  onClick={() => void selectRepo(repo)}
                  className={`repo-item group w-full rounded-xl px-3 py-3 text-left transition ${
                    selectedRepo?.id === repo.id ? "repo-item-active" : ""
                  }`}
                >
                  <span className="flex items-center gap-2">
                    <Code2 size={14} className={selectedRepo?.id === repo.id ? "text-cyan-300" : "text-slate-600 group-hover:text-slate-400"} />
                    <span className="truncate text-xs font-medium text-slate-200">{repo.owner}/{repo.name}</span>
                  </span>
                  <span className="mt-2 flex items-center gap-1.5 pl-[22px] text-[10px] text-slate-500">
                    <span className={`status-dot ${repo.chunk_count ? "status-dot-ready" : ""}`} />
                    {repo.chunk_count ? `${repo.chunk_count.toLocaleString()} chunks indexed` : "Not indexed"}
                  </span>
                </button>
              ))}
            </div>
            <div className="mt-4 border-t border-white/[0.07] pt-4 text-[10px] leading-5 text-slate-600">
              Your source code is indexed privately and stays in your workspace.
            </div>
          </>
        ) : (
          <div className="rounded-2xl border border-white/[0.08] bg-white/[0.025] p-4">
            <p className="text-sm font-medium text-slate-200">Connect your GitHub</p>
            <p className="mt-1 text-xs leading-5 text-slate-500">Choose a repository and ask questions about its code.</p>
            <button onClick={() => void signIn()} disabled={!isSupabaseConfigured} className="primary-button mt-4 w-full justify-center">
              <GitBranch size={15} /> Sign in with GitHub
            </button>
            {!isSupabaseConfigured && (
              <p className="mt-3 text-[10px] leading-4 text-amber-300/80">
                Configure <code>NEXT_PUBLIC_SUPABASE_URL</code> and <code>NEXT_PUBLIC_SUPABASE_ANON_KEY</code> in frontend/.env.local.
              </p>
            )}
          </div>
        )}
      </aside>

      <main className="flex min-h-0 min-w-0 flex-1 flex-col">
        <div className="mobile-topbar flex items-center justify-between gap-3 border-b border-white/[0.07] px-4 py-3 lg:hidden">
          <div className="flex items-center gap-2">
            <span className="brand-mark brand-mark-small"><Code2 size={16} /></span>
            <span className="text-sm font-semibold text-white">Codebase RAG</span>
          </div>
          {signedIn ? (
            <div className="flex min-w-0 items-center gap-2">
              <select
                aria-label="Choose repository"
                value={selectedRepo?.id ?? ""}
                onChange={(event) => {
                  const repo = repos.find((item) => item.id === event.target.value);
                  if (repo) void selectRepo(repo);
                }}
                className="mobile-repo-select max-w-[170px] rounded-lg px-2 py-1.5 text-xs"
              >
                <option value="">Select repository</option>
                {repos.map((repo) => <option key={repo.id} value={repo.id}>{repo.owner}/{repo.name}</option>)}
              </select>
              <button onClick={() => void syncRepos()} className="icon-button" aria-label="Sync repositories"><RefreshCw size={14} /></button>
              <button onClick={() => void signOut()} className="text-[11px] text-slate-400">Sign out</button>
            </div>
          ) : (
            <button onClick={() => void signIn()} disabled={!isSupabaseConfigured} className="primary-button px-3 py-2 text-xs">
              <GitBranch size={14} /> Sign in
            </button>
          )}
        </div>

        <header className="topbar flex min-h-[76px] items-center justify-between gap-4 border-b border-white/[0.07] px-5 sm:px-8">
          <div className="min-w-0">
            <div className="flex items-center gap-2">
              <h2 className="truncate text-sm font-semibold text-slate-100">
                {selectedRepo ? `${selectedRepo.owner}/${selectedRepo.name}` : "Your codebase, understood"}
              </h2>
              {selectedRepo && <ExternalLink size={13} className="shrink-0 text-slate-600" />}
            </div>
            <p className="mt-1 text-[11px] text-slate-500">
              {selectedRepo
                ? `${chunkCount.toLocaleString()} chunks · ${selectedRepo.default_branch} branch`
                : "Connect GitHub and select a repository to begin"}
            </p>
          </div>
          <div className="flex shrink-0 items-center gap-3">
            {job && (
              <span className={`hidden items-center gap-1.5 text-[11px] sm:flex ${
                job.status === "failed" ? "text-rose-300" : job.status === "completed" ? "text-emerald-300" : "text-amber-300"
              }`}>
                {job.status === "running" ? <LoaderCircle size={13} className="animate-spin" /> : <span className="status-dot status-dot-ready" />}
                {job.status === "running" ? `Indexing ${job.progress}%` : job.status}
              </span>
            )}
            {selectedRepo && (
              <button onClick={() => void indexRepo()} disabled={indexing} className="secondary-button">
                {indexing ? <LoaderCircle size={14} className="animate-spin" /> : <RefreshCw size={13} />}
                <span>{indexing ? "Indexing…" : chunkCount > 0 ? "Re-index" : "Index repository"}</span>
              </button>
            )}
          </div>
        </header>

        {needsGitHubReconnect && (
          <div
            role="alert"
            className="mx-4 mt-4 flex flex-wrap items-center justify-between gap-3 rounded-xl border border-amber-300/25 bg-amber-300/[0.07] px-4 py-3 text-xs text-amber-100 sm:mx-8"
          >
            <span>
              Your GitHub authorization has expired or repository access was not granted, so
              your repositories cannot be listed or indexed.
            </span>
            <button onClick={() => void signIn()} className="secondary-button">
              <GitBranch size={13} />
              Reconnect GitHub
            </button>
          </div>
        )}
        {error && (
          <div className="mx-4 mt-4 rounded-xl border border-rose-400/20 bg-rose-400/[0.07] px-4 py-3 text-xs text-rose-200 sm:mx-8">
            {error}
          </div>
        )}
        {job?.status === "failed" && job.error_message && (
          <div className="mx-4 mt-3 rounded-xl border border-rose-400/20 bg-rose-400/[0.07] px-4 py-3 text-xs text-rose-200 sm:mx-8">
            Indexing failed: {job.error_message}
          </div>
        )}
        {coverageNotice && coverageNotice.repoId === selectedRepo?.id && (
          <div
            role="status"
            className={`mx-4 mt-3 rounded-xl border px-4 py-3 text-xs sm:mx-8 ${
              coverageNotice.message.startsWith("Index coverage: indexed all ") &&
              coverageNotice.message.includes("; embeddings:") &&
              coverageNotice.message.endsWith("0 pending.")
                ? "border-emerald-300/20 bg-emerald-300/[0.06] text-emerald-100"
                : "border-amber-300/20 bg-amber-300/[0.06] text-amber-100"
            }`}
          >
            {coverageNotice.message}
          </div>
        )}

        <div className="chat-scroll min-h-0 flex-1 overflow-y-auto px-4 py-8 sm:px-8">
          {messages.length === 0 && (
            <div className="empty-state mx-auto flex min-h-full max-w-3xl flex-col justify-center pb-8">
              <div className="mb-5 flex h-12 w-12 items-center justify-center rounded-2xl border border-cyan-300/15 bg-cyan-300/[0.07] text-cyan-200">
                <Sparkles size={22} />
              </div>
              <p className="mb-2 text-xs font-medium uppercase tracking-[0.18em] text-cyan-300/80">Codebase intelligence</p>
              <h1 className="max-w-xl text-3xl font-semibold leading-tight tracking-tight text-white sm:text-4xl">
                Ask your codebase <span className="gradient-text">anything.</span>
              </h1>
              <p className="mt-4 max-w-lg text-sm leading-6 text-slate-400">
                {chunkCount > 0
                  ? "Explore architecture, trace how features work, and find the exact code behind the answer."
                  : signedIn
                    ? "Select a repository and index it to start exploring your code."
                    : "Connect your GitHub account, index a repository, and get clear answers grounded in source code."}
              </p>
              {chunkCount > 0 && (
                <div className="mt-8 grid max-w-2xl gap-2 sm:grid-cols-3">
                  {suggestions.map((suggestion) => (
                    <button
                      key={suggestion}
                      onClick={() => setInput(suggestion)}
                      className="suggestion-card rounded-xl p-3 text-left text-xs leading-5 text-slate-300 transition"
                    >
                      <MessageSquareText size={14} className="mb-2 text-cyan-300/80" />
                      {suggestion}
                    </button>
                  ))}
                </div>
              )}
            </div>
          )}

          <div className="mx-auto max-w-3xl space-y-7">
            {messages.map((msg, i) => (
              <article key={i} className={`message-row flex gap-3 ${msg.role === "user" ? "justify-end" : "justify-start"}`}>
                {msg.role === "assistant" && (
                  <div className="assistant-avatar mt-1 hidden h-8 w-8 shrink-0 items-center justify-center rounded-xl text-cyan-200 sm:flex">
                    <Bot size={17} />
                  </div>
                )}
                <div className={`min-w-0 ${msg.role === "user" ? "max-w-[85%] sm:max-w-[75%]" : "w-full max-w-[calc(100%-2.75rem)]"}`}>
                  <div className={`mb-2 flex items-center gap-2 text-[10px] font-medium uppercase tracking-[0.14em] ${
                    msg.role === "user" ? "justify-end text-slate-500" : "text-cyan-200/75"
                  }`}>
                    {msg.role === "user" ? "You" : "Codebase assistant"}
                  </div>
                  {msg.role === "user" ? (
                    <div className="user-bubble whitespace-pre-wrap rounded-2xl rounded-tr-md px-4 py-3 text-sm leading-6 text-slate-100">
                      {msg.content}
                    </div>
                  ) : (
                    <div className="assistant-answer markdown-body">
                      <ReactMarkdown
                        remarkPlugins={[remarkGfm]}
                        components={{
                          a: ({ href, children, ...props }) => (
                            <a href={href} target="_blank" rel="noreferrer" {...props}>{children}</a>
                          ),
                        }}
                      >
                        {msg.content}
                      </ReactMarkdown>
                    </div>
                  )}
                  {msg.role === "assistant" && msg.sources && msg.sources.length > 0 && (
                    <details className="sources-panel mt-4 overflow-hidden rounded-xl">
                      <summary className="flex cursor-pointer list-none items-center gap-2 px-3 py-2.5 text-xs text-slate-300">
                        <Code2 size={14} className="text-cyan-300" />
                        <span>{msg.sources.length} source{msg.sources.length === 1 ? "" : "s"}</span>
                        <ChevronDown size={13} className="ml-auto text-slate-500" />
                      </summary>
                      <ul className="border-t border-white/[0.06] px-3 py-2">
                        {msg.sources.map((source) => (
                          <li key={source.chunk_id} className="flex items-center gap-2 py-1.5 font-mono text-[11px] text-slate-400">
                            <span className="text-emerald-300"><Check size={12} /></span>
                            <span className="break-all">{source.file_path ?? "unknown"}:{source.line_number ?? "?"}</span>
                          </li>
                        ))}
                      </ul>
                    </details>
                  )}
                  {msg.role === "assistant" && msg.plan && msg.plan.length > 1 && (
                    <details className="mt-2 text-[10px] text-slate-600">
                      <summary className="w-fit cursor-pointer">Search strategy</summary>
                      <p className="mt-1 leading-5">{msg.plan.join(" · ")}</p>
                    </details>
                  )}
                </div>
              </article>
            ))}

            {busy && (
              <div className="flex gap-3">
                <div className="assistant-avatar flex h-8 w-8 shrink-0 items-center justify-center rounded-xl text-cyan-200"><Bot size={17} /></div>
                <div className="pt-1">
                  <p className="mb-2 text-[10px] font-medium uppercase tracking-[0.14em] text-cyan-200/75">Searching your code</p>
                  <div className="flex items-center gap-2 text-xs text-slate-400">
                    <LoaderCircle size={14} className="animate-spin text-cyan-300" />
                    Planning, retrieving, and checking relevant code…
                  </div>
                </div>
              </div>
            )}
            <div ref={bottomRef} />
          </div>
        </div>

        <div className="composer-wrap px-4 pb-5 pt-3 sm:px-8">
          <form onSubmit={send} className="composer mx-auto max-w-3xl rounded-2xl p-2">
            <textarea
              value={input}
              onChange={(event) => setInput(event.target.value)}
              onKeyDown={(event) => {
                if (event.key === "Enter" && !event.shiftKey) {
                  event.preventDefault();
                  event.currentTarget.form?.requestSubmit();
                }
              }}
              placeholder={
                !signedIn ? "Sign in with GitHub to start" : !selectedRepo ? "Select a repository first" :
                  chunkCount === 0 ? "Index the repository to ask questions" : "Ask a question about this codebase…"
              }
              disabled={!canChat}
              rows={2}
              className="w-full resize-none bg-transparent px-3 py-2 text-sm leading-6 text-slate-100 outline-none placeholder:text-slate-600 disabled:cursor-not-allowed"
            />
            <div className="flex items-center justify-between px-2 pb-1">
              <span className="text-[10px] text-slate-600">Answers are grounded in your indexed source code</span>
              <button type="submit" disabled={!canChat || !input.trim()} className="send-button flex h-9 w-9 items-center justify-center rounded-xl transition disabled:cursor-not-allowed disabled:opacity-35" aria-label="Send question">
                <ArrowUp size={18} />
              </button>
            </div>
          </form>
          <p className="mx-auto mt-2 max-w-3xl text-center text-[10px] text-slate-600">
            {selectedRepo ? `${selectedRepo.owner}/${selectedRepo.name}` : "Select a repository to begin"}
            {indexing && <span> · indexing in progress</span>}
          </p>
        </div>
      </main>
    </div>
  );
}
