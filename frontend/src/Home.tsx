import { ArrowRight, Check, LoaderCircle, RotateCw, Trash2, Waypoints } from "lucide-react";
import { useEffect, useRef, useState, type FormEvent } from "react";
import { api, type Config, type Repo } from "./api";

const STAGES: Record<string, [string, string]> = {
  clone: ["Clone", "Getting the latest commit from GitHub"],
  parse: ["Map", "Finding functions, classes, imports and calls"],
  embed: ["Embed", "Turning code into searchable vectors"],
  store: ["Store", "Saving vectors and the graph"],
};

interface Props { repos?: Repo[]; config?: Config; serverError: string; refresh: () => Promise<void> }

export default function Home({ repos, config, serverError, refresh }: Props) {
  const [url, setUrl] = useState("");
  const [error, setError] = useState("");
  const [sending, setSending] = useState(false);
  const waitingFor = useRef<string>(undefined);

  // Open the repository the user just submitted as soon as it is ready.
  useEffect(() => {
    const repo = repos?.find((r) => r.id === waitingFor.current);
    if (repo?.status === "ready") location.hash = `/${repo.id}`;
    if (repo?.status === "failed") waitingFor.current = undefined;
  }, [repos]);

  async function analyse(target: string) {
    setError("");
    setSending(true);
    try {
      const repo = await api.analyse(target);
      waitingFor.current = repo.id;
      setUrl("");
      await refresh();
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setSending(false);
    }
  }

  function submit(e: FormEvent) {
    e.preventDefault();
    if (url.trim()) analyse(url);
    else setError("Paste a GitHub repository URL first.");
  }

  return (
    <main className="home">
      <div className="brand"><Waypoints size={22} aria-hidden /> RepoIntel</div>
      <h1>Ask any GitHub repo how it works</h1>
      <p className="lede">
        RepoIntel maps how the functions, classes and files connect, then answers your questions with links to the exact lines.
      </p>

      <form onSubmit={submit} className="url-form">
        <label htmlFor="url" className="sr-only">GitHub repository URL</label>
        <input id="url" value={url} onChange={(e) => setUrl(e.target.value)} placeholder="https://github.com/owner/repo"
          autoComplete="off" spellCheck={false} autoFocus aria-describedby={error ? "url-error" : undefined} />
        <button className="primary" disabled={sending}>Analyze <ArrowRight size={16} aria-hidden /></button>
      </form>
      {error && <p id="url-error" role="alert" className="error-text">{error}</p>}
      {serverError && <p role="alert" className="error-text">{serverError}</p>}

      {repos && repos.length > 0 && (
        <section aria-label="Your repositories">
          <h2>Your repositories</h2>
          <ul className="repo-list">
            {repos.map((r) => (
              <RepoRow key={r.id} repo={r} refresh={refresh} retry={() => analyse(r.url)} onError={setError} />
            ))}
          </ul>
        </section>
      )}
      {repos?.length === 0 && (
        <p className="muted">
          Nothing analyzed yet. A small one to start with:{" "}
          <button className="link" onClick={() => setUrl("https://github.com/pallets/itsdangerous")}>pallets/itsdangerous</button>
        </p>
      )}

      {config && (
        <footer className="muted">
          Answers: {config.llm ? config.model : "off, no LLM key set"}. Vectors:{" "}
          {config.store === "pinecone" ? "Pinecone" : "stored on this computer, no Pinecone key set"}.
        </footer>
      )}
    </main>
  );
}

function RepoRow({ repo, refresh, retry, onError }: {
  repo: Repo; refresh: () => Promise<void>; retry: () => void; onError: (m: string) => void;
}) {
  const [confirming, setConfirming] = useState(false);
  const busy = repo.status === "queued" || repo.status === "running";
  const title = `${repo.owner}/${repo.name}`;

  async function remove() {
    try {
      await api.remove(repo.id);
    } catch (e) {
      onError((e as Error).message);
    }
    await refresh();
  }

  return (
    <li className="repo-row">
      <div className="repo-main">
        {repo.run ? <a href={`#/${repo.id}`}>{title}</a> : <strong>{title}</strong>}
        {busy && <Progress repo={repo} />}
        {!busy && repo.error && <p className="error-text">{repo.error}</p>}
        {!busy && repo.stats && (
          <p className="muted">
            {repo.stats.files} files, {repo.stats.classes} classes, {repo.stats.functions} functions
          </p>
        )}
      </div>
      {!busy && (
        <div className="row-actions">
          {confirming ? (
            <>
              <button className="danger" onClick={remove}>Remove</button>
              <button onClick={() => setConfirming(false)}>Keep</button>
            </>
          ) : (
            <>
              {repo.status === "failed" && (
                <button className="icon" onClick={retry} aria-label={`Try ${title} again`} title="Try again"><RotateCw size={16} /></button>
              )}
              <button className="icon" onClick={() => setConfirming(true)} aria-label={`Remove ${title}`} title="Remove"><Trash2 size={16} /></button>
            </>
          )}
        </div>
      )}
    </li>
  );
}

export function Progress({ repo }: { repo: Repo }) {
  const names = Object.keys(STAGES);
  const current = names.indexOf(repo.stage);
  return (
    <div className="progress" role="status">
      <ol>
        {names.map((name, i) => (
          <li key={name} className={i < current ? "done" : i === current ? "now" : ""}>
            {i < current ? <Check size={13} aria-hidden /> : i === current ? <LoaderCircle size={13} className="spin" aria-hidden /> : <span className="dot" />}
            {STAGES[name][0]}
          </li>
        ))}
      </ol>
      <p className="muted">
        {repo.status === "queued" ? "Waiting for the current analysis to finish" : STAGES[repo.stage]?.[1]}
        {repo.stage === "embed" && repo.status === "running" && ` (${Math.round(repo.progress * 100)}%)`}
      </p>
    </div>
  );
}
