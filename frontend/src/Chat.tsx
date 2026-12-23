import { ArrowUp, Square, Waypoints } from "lucide-react";
import { memo, useEffect, useRef, useState, type KeyboardEvent } from "react";
import Markdown from "react-markdown";
import remarkGfm from "remark-gfm";
import { ask, type Config, type Message, type Repo, type Source } from "./api";
import type { Evidence, Location } from "./Workspace";

type Open = (loc: Location, node?: string) => void;
interface Props {
  repo: Repo; config?: Config; onOpen: Open;
  onEvidence: (e: Evidence, reveal: boolean) => void; onShowGraph: (e: Evidence) => void;
}

/** Some models write citations as [3†L10-L20] or 【3】 whatever they are told. Reduce those to [3]. */
const plainCitations = (text: string) => text.replace(/[[【](\d+(?:\s*,\s*\d+)*)(?:†[^\]】]*)?[\]】]/g, "[$1]");

/** Turn [3] and [1, 4] into links, leaving code spans and blocks alone. */
export function linkCitations(text: string, valid: Set<number>) {
  return text.split(/(```[\s\S]*?(?:```|$)|`[^`\n]*`)/).map((part, i) => (i % 2 ? part : plainCitations(part).replace(
    /\[(\d+(?:\s*,\s*\d+)*)\](?!\()/g,
    (whole, list: string) => {
      const ns = list.split(",").map(Number);
      return ns.every((n) => valid.has(n)) ? ns.map((n) => `[${n}](#cite-${n})`).join("") : whole;
    },
  ))).join("");
}

function suggestions(repo: Repo) {
  const hubs = repo.stats?.hubs ?? [];
  const cls = hubs.find((h) => h.kind === "class");
  const fn = hubs.find((h) => h.kind !== "class");
  return [
    "What does this project do, and where should I start reading?",
    cls && `How does the ${cls.name} class work?`,
    fn && `What calls ${fn.name}, and why?`,
  ].filter((q): q is string => !!q);
}

function load(key: string): Message[] {
  try {
    return JSON.parse(localStorage.getItem(key) ?? "[]");
  } catch {
    return [];
  }
}

export default function Chat({ repo, config, onOpen, onEvidence, onShowGraph }: Props) {
  const key = `repointel:${repo.run}`;
  const [messages, setMessages] = useState<Message[]>(() => load(key));
  const [draft, setDraft] = useState("");
  const [busy, setBusy] = useState(false);
  const abort = useRef<AbortController>(undefined);
  const list = useRef<HTMLDivElement>(null);
  const pinned = useRef(true);

  useEffect(() => () => abort.current?.abort(), []);
  useEffect(() => {
    if (busy) return;
    try {
      localStorage.setItem(key, JSON.stringify(messages.slice(-40)));
    } catch { /* storage full or blocked: the chat still works for this visit */ }
  }, [messages, busy, key]);
  useEffect(() => {
    if (pinned.current) list.current?.scrollTo({ top: list.current.scrollHeight });
  }, [messages]);

  async function send(text: string) {
    const question = text.trim();
    if (!question || busy) return;
    // Failed or stopped exchanges would only confuse the model, so leave them out.
    const history = messages.filter((m, i) => (m.role === "assistant" ? m : messages[i + 1])?.content);
    const patch = (change: (m: Message) => Message) => setMessages((all) => [...all.slice(0, -1), change(all[all.length - 1])]);
    pinned.current = true;
    setDraft("");
    setBusy(true);
    setMessages((all) => [...all, { role: "user", content: question }, { role: "assistant", content: "" }]);
    abort.current = new AbortController();
    try {
      await ask(repo.id, question, history.slice(-6), abort.current.signal, (name, data) => {
        if (name === "sources") { patch((m) => ({ ...m, ...data })); onEvidence(data, true); }
        if (name === "token") patch((m) => ({ ...m, content: m.content + data }));
        if (name === "notice") patch((m) => ({ ...m, notice: data }));
        if (name === "error") patch((m) => ({ ...m, error: data }));
      });
    } catch (e) {
      const stopped = (e as Error).name === "AbortError";
      patch((m) => ({ ...m, stopped, error: stopped ? undefined : m.content ? "The connection dropped before the answer finished." : (e as Error).message }));
    } finally {
      setBusy(false);
    }
  }

  function onKey(e: KeyboardEvent) {
    if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing) {
      e.preventDefault();
      send(draft);
    }
  }

  return (
    <section className="chat" aria-label="Questions">
      <div className="messages" ref={list} onScroll={(e) => {
        const el = e.currentTarget;
        pinned.current = el.scrollHeight - el.scrollTop - el.clientHeight < 60;
      }}>
        {!messages.length && (
          <div className="welcome">
            <h2>What do you want to know?</h2>
            {repo.description && <p className="muted">{repo.description}</p>}
            {suggestions(repo).map((q) => <button key={q} className="suggestion" onClick={() => send(q)}>{q}</button>)}
          </div>
        )}
        {messages.map((m, i) => m.role === "user"
          ? <p key={i} className="question">{m.content}</p>
          : <Answer key={i} message={m} live={busy && i === messages.length - 1} onOpen={onOpen} onShowGraph={onShowGraph} />)}
      </div>
      <div className="composer">
        <textarea value={draft} onChange={(e) => setDraft(e.target.value)} onKeyDown={onKey} rows={2} maxLength={2000}
          placeholder={`Ask about ${repo.name}`} aria-label="Your question" />
        {busy
          ? <button className="primary round" onClick={() => abort.current?.abort()} aria-label="Stop"><Square size={14} /></button>
          : <button className="primary round" onClick={() => send(draft)} disabled={!draft.trim()} aria-label="Ask"><ArrowUp size={18} /></button>}
      </div>
      {config && !config.llm && <p className="hint muted">No LLM key set, so you'll see matching code without a written answer.</p>}
    </section>
  );
}

const Answer = memo(function Answer({ message: m, live, onOpen, onShowGraph }: {
  message: Message; live: boolean; onOpen: Open; onShowGraph: (e: Evidence) => void;
}) {
  const sources = m.sources ?? [];
  const cited = new Set([...plainCitations(m.content).matchAll(/\[([\d,\s]+)\]/g)].flatMap((x) => x[1].split(",").map(Number)));
  const open = (s: Source) => onOpen({ path: s.path, start: s.start, end: s.end }, s.id);

  return (
    <article className="answer" aria-busy={live}>
      {m.content && (
        <div className="prose">
          {/* Images are dropped: repository text must not be able to load remote URLs through an answer. */}
          <Markdown remarkPlugins={[remarkGfm]} disallowedElements={["img"]} components={{
            a({ href, children }) {
              const s = sources.find((x) => href === `#cite-${x.n}`);
              if (!s) return <a href={href} target="_blank" rel="noreferrer">{children}</a>;
              return <button className="cite" title={`${s.name}, ${s.path}:${s.start}-${s.end}`} aria-label={`Source ${s.n}: ${s.name}`} onClick={() => open(s)}>{s.n}</button>;
            },
          }}>{linkCitations(m.content, new Set(sources.map((s) => s.n)))}</Markdown>
        </div>
      )}
      {live && !m.content && <p className="muted thinking" role="status">{sources.length ? "Reading the code…" : "Searching the code…"}</p>}
      {m.notice && <p className="note">{m.notice}</p>}
      {m.error && <p role="alert" className="error-text">{m.error}</p>}
      {m.stopped && <p className="muted">Stopped.</p>}
      {sources.length > 0 && !(live && !m.content) && (
        <details className="sources" open={!m.content}>
          <summary>{sources.length} sources{cited.size > 0 && `, ${sources.filter((s) => cited.has(s.n)).length} cited`}</summary>
          <SourceGroup title="Found by search" items={sources.filter((s) => s.origin === "match")} open={open} />
          <SourceGroup title="Reached through the graph" items={sources.filter((s) => s.origin === "graph")} open={open} />
          <button onClick={() => onShowGraph({ sources, links: m.links ?? [] })}><Waypoints size={14} aria-hidden /> Show in graph</button>
        </details>
      )}
    </article>
  );
});

function SourceGroup({ title, items, open }: { title: string; items: Source[]; open: (s: Source) => void }) {
  if (!items.length) return null;
  return (
    <>
      <h3>{title}</h3>
      {items.map((s) => (
        <button key={s.n} className="source" onClick={() => open(s)}>
          <span className="cite">{s.n}</span>
          <span className="source-text">
            <span><i className={`kind ${s.kind}`} /> {s.name}</span>
            <small>{s.kind === "file" ? `lines ${s.start}-${s.end}` : `${s.path}:${s.start}`}, {s.reason}</small>
          </span>
        </button>
      ))}
    </>
  );
}
