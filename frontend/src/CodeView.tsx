import hljs from "highlight.js/lib/common";
import { ExternalLink } from "lucide-react";
import { useEffect, useMemo, useRef, useState } from "react";
import { api, type Repo } from "./api";
import type { Location } from "./Workspace";

const LINE = 20; // px; matches --line in styles.css

const encodePath = (p: string) => p.split("/").map(encodeURIComponent).join("/");

export default function CodeView({ repo, location }: { repo: Repo; location?: Location }) {
  const [file, setFile] = useState<{ path: string; content: string }>();
  const [error, setError] = useState("");
  const scroller = useRef<HTMLDivElement>(null);
  const path = location?.path;

  useEffect(() => {
    if (!path) return;
    let live = true;
    setError("");
    api.file(repo.id, path).then((f) => live && setFile(f), (e) => live && setError(e.message));
    return () => { live = false; };
  }, [repo.id, path]);

  const html = useMemo(() => {
    if (!file) return "";
    const ext = file.path.split(".").pop()!;
    return hljs.getLanguage(ext)
      ? hljs.highlight(file.content, { language: ext, ignoreIllegals: true }).value
      : hljs.highlight(file.content, { language: "plaintext" }).value;
  }, [file]);

  useEffect(() => {
    if (file?.path === path) scroller.current?.scrollTo({ top: Math.max(0, ((location?.start ?? 1) - 4) * LINE), left: 0 });
  }, [file, location, path]);

  if (!location) return <p className="empty muted">Pick a file, a symbol or a citation to read its code here.</p>;
  if (error) return <p role="alert" className="empty error-text">{error}</p>;
  if (!file || file.path !== path) return <p className="empty muted">Loading {path}…</p>;

  const count = file.content.split("\n").length;
  const { start, end } = location;
  const github = `${repo.url}/blob/${repo.commit}/${encodePath(file.path)}${start ? `#L${start}-L${end}` : ""}`;
  return (
    <div className="code">
      <div className="code-head">
        <span>{file.path}{start && <span className="muted">:{start}-{end}</span>}</span>
        <a href={github} target="_blank" rel="noreferrer">View on GitHub <ExternalLink size={13} aria-hidden /></a>
      </div>
      <div className="code-scroll" ref={scroller} tabIndex={0} aria-label={`Source of ${file.path}`}>
        <div className="code-inner">
          {start && <div className="code-band" style={{ top: (start - 1) * LINE, height: ((end ?? start) - start + 1) * LINE }} />}
          <pre className="gutter" aria-hidden>{Array.from({ length: count }, (_, i) => i + 1).join("\n")}</pre>
          <pre><code dangerouslySetInnerHTML={{ __html: html }} /></pre>
        </div>
      </div>
    </div>
  );
}
