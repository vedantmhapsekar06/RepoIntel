import { X } from "lucide-react";
import { useEffect, useState } from "react";
import { api, type EdgeType, type GraphNode, type NodeDetail } from "./api";
import type { Location } from "./Workspace";

const LABELS: Record<EdgeType, [string, string]> = {
  calls: ["Calls", "Called by"],
  inherits: ["Inherits from", "Subclasses"],
  references: ["Passes along", "Passed around in"],
  imports: ["Imports", "Imported by"],
  contains: ["Contains", "Defined in"],
};

interface Props {
  repoId: string; nodeId: string;
  onSelect: (id: string) => void; onOpen: (loc: Location, node?: string) => void; onClose: () => void;
}

export default function Inspector({ repoId, nodeId, onSelect, onOpen, onClose }: Props) {
  const [node, setNode] = useState<NodeDetail>();
  const [error, setError] = useState("");

  useEffect(() => {
    let live = true;
    setError("");
    api.node(repoId, nodeId).then((n) => live && setNode(n), (e) => live && setError(e.message));
    return () => { live = false; };
  }, [repoId, nodeId]);

  const groups = node ? (Object.keys(LABELS) as EdgeType[]).flatMap((type) => [
    { title: LABELS[type][1], nodes: node.incoming.filter((e) => e.type === type).map((e) => e.node) },
    { title: LABELS[type][0], nodes: node.outgoing.filter((e) => e.type === type).map((e) => e.node) },
  ]).filter((g) => g.nodes.length) : [];

  return (
    <aside className="inspector" aria-label="Selected symbol">
      <button className="icon close" onClick={onClose} aria-label="Close details"><X size={16} /></button>
      {error && <p className="error-text">{error}</p>}
      {node && (
        <>
          <p className="muted"><i className={`kind ${node.kind}`} /> {node.kind}</p>
          <h2>{node.qualname}</h2>
          {node.signature && <code className="signature">{node.signature}</code>}
          {node.doc && <p className="doc">{node.doc}</p>}
          {node.path && (
            <button onClick={() => onOpen(node.kind === "file" ? { path: node.path } : { path: node.path, start: node.start, end: node.end }, node.id)}>
              Read the code
            </button>
          )}
          {groups.map((g) => <Group key={g.title} {...g} onSelect={onSelect} />)}
          {!groups.length && <p className="muted">No relationships found for this one.</p>}
        </>
      )}
    </aside>
  );
}

function Group({ title, nodes, onSelect }: { title: string; nodes: GraphNode[]; onSelect: (id: string) => void }) {
  const [all, setAll] = useState(false);
  return (
    <section>
      <h3>{title} <span className="muted">{nodes.length}</span></h3>
      {(all ? nodes : nodes.slice(0, 8)).map((n) => (
        <button key={n.id} className="tree-row" title={n.path} onClick={() => onSelect(n.id)}>
          <i className={`kind ${n.kind}`} /><span>{n.qualname}</span>
        </button>
      ))}
      {!all && nodes.length > 8 && <button className="link" onClick={() => setAll(true)}>Show {nodes.length - 8} more</button>}
    </section>
  );
}
