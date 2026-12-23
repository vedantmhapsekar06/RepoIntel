import { ChevronRight, Search } from "lucide-react";
import { useMemo, useState } from "react";
import type { FileEntry, GraphNode } from "./api";
import type { Location } from "./Workspace";

interface Folder { name: string; path: string; folders: Map<string, Folder>; files: FileEntry[] }
type Open = (loc: Location, node?: string) => void;

function toTree(files: FileEntry[]): Folder {
  const root: Folder = { name: "", path: "", folders: new Map(), files: [] };
  for (const file of files) {
    let at = root;
    for (const part of file.path.split("/").slice(0, -1)) {
      if (!at.folders.has(part)) {
        at.folders.set(part, { name: part, path: at.path ? `${at.path}/${part}` : part, folders: new Map(), files: [] });
      }
      at = at.folders.get(part)!;
    }
    at.files.push(file);
  }
  return root;
}

const byName = (a: { path: string }, b: { path: string }) => a.path.localeCompare(b.path);

export default function Explorer({ files, selected, onOpen }: { files: FileEntry[]; selected?: string; onOpen: Open }) {
  const [query, setQuery] = useState("");
  const tree = useMemo(() => toTree(files), [files]);
  const hits = useMemo(() => {
    const q = query.trim().toLowerCase();
    if (!q) return undefined;
    const paths = files.filter((f) => f.path.toLowerCase().includes(q));
    const symbols = files.flatMap((f) => f.symbols).filter((s) => s.qualname.toLowerCase().includes(q));
    symbols.sort((a, b) => a.qualname.length - b.qualname.length);
    return { paths: paths.slice(0, 40), symbols: symbols.slice(0, 80) };
  }, [query, files]);

  return (
    <aside className="explorer" aria-label="Files and symbols">
      <div className="search">
        <Search size={14} aria-hidden />
        <input value={query} onChange={(e) => setQuery(e.target.value)} placeholder="Find a file or symbol" aria-label="Find a file or symbol" />
      </div>
      <div className="tree">
        {hits ? (
          <>
            {hits.symbols.map((s) => <SymbolRow key={s.id} s={s} selected={selected} onOpen={onOpen} showPath />)}
            {hits.paths.map((f) => (
              <button key={f.path} className="tree-row" aria-current={selected === f.path} onClick={() => onOpen({ path: f.path })}>
                <i className="kind file" /><span>{f.path}</span>
              </button>
            ))}
            {!hits.symbols.length && !hits.paths.length && <p className="muted empty">No file or symbol matches “{query}”.</p>}
          </>
        ) : <FolderBody folder={tree} selected={selected} onOpen={onOpen} />}
      </div>
    </aside>
  );
}

function FolderBody({ folder, selected, onOpen }: { folder: Folder; selected?: string; onOpen: Open }) {
  return (
    <>
      {[...folder.folders.values()].sort(byName).map((f) => <FolderRow key={f.path} folder={f} selected={selected} onOpen={onOpen} />)}
      {[...folder.files].sort(byName).map((f) => <FileRow key={f.path} file={f} selected={selected} onOpen={onOpen} />)}
    </>
  );
}

function FolderRow({ folder, selected, onOpen }: { folder: Folder; selected?: string; onOpen: Open }) {
  const [open, setOpen] = useState(["src", "lib", "app"].includes(folder.path));
  return (
    <>
      <button className="tree-row" aria-expanded={open} onClick={() => setOpen(!open)}>
        <ChevronRight size={13} className="chevron" aria-hidden /><span>{folder.name}</span>
      </button>
      {open && <div className="nested"><FolderBody folder={folder} selected={selected} onOpen={onOpen} /></div>}
    </>
  );
}

function FileRow({ file, selected, onOpen }: { file: FileEntry; selected?: string; onOpen: Open }) {
  const [open, setOpen] = useState(false);
  const name = file.path.split("/").pop();
  return (
    <>
      <div className="tree-line">
        {file.symbols.length > 0 ? (
          <button className="toggle" aria-expanded={open} aria-label={`Symbols in ${name}`} onClick={() => setOpen(!open)}>
            <ChevronRight size={13} className="chevron" aria-hidden />
          </button>
        ) : <span className="toggle" />}
        <button className="tree-row" aria-current={selected === file.path} title={file.path} onClick={() => onOpen({ path: file.path })}>
          <span>{name}</span>
        </button>
      </div>
      {open && <div className="nested">{file.symbols.map((s) => <SymbolRow key={s.id} s={s} selected={selected} onOpen={onOpen} />)}</div>}
    </>
  );
}

function SymbolRow({ s, selected, onOpen, showPath }: { s: GraphNode; selected?: string; onOpen: Open; showPath?: boolean }) {
  return (
    <button className="tree-row" aria-current={selected === s.id} title={`${s.kind} ${s.qualname}, ${s.path}:${s.start}`}
      onClick={() => onOpen({ path: s.path, start: s.start, end: s.end }, s.id)}>
      <i className={`kind ${s.kind}`} /><span>{s.qualname}{showPath && <small>{s.path}</small>}</span>
    </button>
  );
}
