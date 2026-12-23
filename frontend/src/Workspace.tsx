import { ArrowLeft, ExternalLink, RotateCw } from "lucide-react";
import { lazy, Suspense, useCallback, useEffect, useState } from "react";
import { api, type Config, type FileEntry, type GraphLink, type Repo, type Source } from "./api";
import Chat from "./Chat";
import CodeView from "./CodeView";
import Explorer from "./Explorer";
import { Progress } from "./Home";
import Inspector from "./Inspector";

const GraphView = lazy(() => import("./GraphView"));

export interface Evidence { sources: Source[]; links: GraphLink[] }
export interface Location { path: string; start?: number; end?: number }
type Pane = "files" | "graph" | "code" | "chat";

export default function Workspace({ repo, config, refresh }: { repo: Repo; config?: Config; refresh: () => Promise<void> }) {
  const [files, setFiles] = useState<FileEntry[]>([]);
  const [tab, setTab] = useState<"graph" | "code">("graph");
  const [mobile, setMobile] = useState<Pane>("chat"); // small screens show one pane at a time
  const [selected, setSelected] = useState<string>();
  const [location, setLocation] = useState<Location>();
  const [evidence, setEvidence] = useState<Evidence>();
  const [error, setError] = useState("");
  const busy = repo.status === "queued" || repo.status === "running";

  useEffect(() => { api.files(repo.id).then(setFiles, (e) => setError(e.message)); }, [repo.id]);

  const show = useCallback((pane: "graph" | "code") => { setTab(pane); setMobile(pane); }, []);
  const openCode = useCallback((loc: Location, node?: string) => {
    setLocation(loc);
    setSelected(node ?? loc.path);
    show("code");
  }, [show]);

  async function reindex() {
    try {
      await api.analyse(repo.url, true);
      await refresh();
    } catch (e) {
      setError((e as Error).message);
    }
  }

  const s = repo.stats!;
  return (
    <div className="workspace" data-pane={mobile}>
      <header className="topbar">
        <a href="#/" className="icon" aria-label="All repositories" title="All repositories"><ArrowLeft size={18} /></a>
        <h1>{repo.owner}/<b>{repo.name}</b></h1>
        <a href={repo.url} target="_blank" rel="noreferrer" className="icon" aria-label="Open on GitHub" title="Open on GitHub"><ExternalLink size={16} /></a>
        <p className="muted counts">
          {s.files} files, {s.classes} classes, {s.functions} functions, {s.relationships} relationships
          {s.skipped > 0 && `, ${s.skipped} files skipped`}{s.unparsed > 0 && `, ${s.unparsed} could not be parsed`}
        </p>
        {busy ? <Progress repo={repo} /> : (
          <button onClick={reindex} title={`Indexed at commit ${repo.commit?.slice(0, 7)}`}><RotateCw size={14} aria-hidden /> Update</button>
        )}
      </header>
      {(error || (!busy && repo.error)) && <p role="alert" className="banner">{error || repo.error}</p>}

      <nav className="mobile-nav" aria-label="Panels">
        {(["chat", "graph", "code", "files"] as Pane[]).map((p) => (
          <button key={p} aria-pressed={mobile === p} onClick={() => { setMobile(p); if (p === "graph" || p === "code") setTab(p); }}>
            {p[0].toUpperCase() + p.slice(1)}
          </button>
        ))}
      </nav>

      <div className="panes">
        <Explorer files={files} selected={selected} onOpen={openCode} />
        <section className="center" aria-label="Graph and code">
          <div className="tabs">
            <button aria-pressed={tab === "graph"} onClick={() => show("graph")}>Graph</button>
            <button aria-pressed={tab === "code"} onClick={() => show("code")}>Code</button>
          </div>
          <div className="center-body">
            <div className="stage" hidden={tab !== "graph"}>
              <Suspense fallback={<p className="empty">Loading graph…</p>}>
                <GraphView repoId={repo.id} evidence={evidence} selected={selected} onSelect={setSelected} />
              </Suspense>
            </div>
            <div className="stage" hidden={tab !== "code"}>
              <CodeView repo={repo} location={location} />
            </div>
            {selected && (
              <Inspector repoId={repo.id} nodeId={selected} onSelect={setSelected} onOpen={openCode} onClose={() => setSelected(undefined)} />
            )}
          </div>
        </section>
        <Chat repo={repo} config={config} onOpen={openCode}
          onEvidence={(e, reveal) => { setEvidence(e); if (reveal) { setSelected(undefined); setTab("graph"); } }}
          onShowGraph={(e) => { setEvidence(e); setSelected(undefined); show("graph"); }} />
      </div>
    </div>
  );
}
