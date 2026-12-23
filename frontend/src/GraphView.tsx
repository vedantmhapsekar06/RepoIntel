import { forceCollide, forceX, forceY } from "d3-force";
import { Maximize } from "lucide-react";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import ForceGraph, { type ForceGraphMethods } from "react-force-graph-2d";
import { api, type GraphData, type GraphNode, type Kind } from "./api";
import type { Evidence } from "./Workspace";

type Mode = "answer" | "files" | "symbols";
type Drawn = GraphNode & { x?: number; y?: number; r: number; origin?: "match" | "graph" };

const KIND_NAMES: Partial<Record<Kind, string>> = { file: "File", class: "Class", function: "Function", method: "Method" };

/** Canvas cannot use CSS variables, so read them, and read them again when the theme changes. */
function useColors() {
  const read = () => {
    const css = getComputedStyle(document.documentElement);
    const v = (n: string) => css.getPropertyValue(n).trim();
    return {
      file: v("--file"), class: v("--class"), function: v("--function"), method: v("--method"), external: v("--file"),
      ink: v("--ink"), line: v("--edge"), accent: v("--accent"), bg: v("--bg"),
    };
  };
  const [colors, setColors] = useState(read);
  useEffect(() => {
    const media = matchMedia("(prefers-color-scheme: dark)");
    const update = () => setColors(read());
    media.addEventListener("change", update);
    return () => media.removeEventListener("change", update);
  }, []);
  return colors;
}

const endId = (end: unknown) => (typeof end === "object" && end ? (end as { id: string }).id : (end as string));

interface Props { repoId: string; evidence?: Evidence; selected?: string; onSelect: (id?: string) => void }

export default function GraphView({ repoId, evidence, selected, onSelect }: Props) {
  const [mode, setMode] = useState<Mode>("files");
  const [tests, setTests] = useState(false);
  const [data, setData] = useState<GraphData>();
  const [error, setError] = useState("");
  const [size, setSize] = useState({ width: 0, height: 0 });
  const [hover, setHover] = useState<string>();
  const box = useRef<HTMLDivElement>(null);
  const fg = useRef<ForceGraphMethods<any, any>>(undefined);
  const fitted = useRef(false);
  const colors = useColors();

  useEffect(() => { if (evidence) setMode("answer"); }, [evidence]);

  useEffect(() => {
    if (mode === "answer") return;
    let live = true;
    setData(undefined);
    setError("");
    api.graph(repoId, mode, tests).then((g) => live && setData(g), (e) => live && setError(e.message));
    return () => { live = false; };
  }, [repoId, mode, tests]);

  useEffect(() => {
    const observer = new ResizeObserver(([entry]) => {
      const { width, height } = entry.contentRect;
      if (width && height) setSize({ width, height });
    });
    observer.observe(box.current!);
    return () => observer.disconnect();
  }, []);

  // The simulation mutates what it is given, so hand it fresh copies.
  const drawn = useMemo(() => {
    fitted.current = false;
    if (mode === "answer") {
      const nodes: Drawn[] = (evidence?.sources ?? []).map((s) => ({
        id: s.id, kind: s.kind, name: s.name.split("/").pop()!, qualname: s.name, path: s.path, start: s.start, end: s.end,
        origin: s.origin, r: s.origin === "match" ? 8 : 5,
      }));
      return { nodes, links: (evidence?.links ?? []).map((l) => ({ ...l })) };
    }
    return {
      nodes: (data?.nodes ?? []).map((n): Drawn => ({ ...n, r: Math.min(14, 2.5 + Math.sqrt(n.degree ?? 0)) })),
      links: (data?.links ?? []).map((l) => ({ ...l })),
    };
  }, [mode, data, evidence]);

  const neighbours = useMemo(() => {
    const map = new Map<string, Set<string>>();
    const add = (a: string, b: string) => map.set(a, (map.get(a) ?? new Set()).add(b));
    for (const l of drawn.links) { add(endId(l.source), endId(l.target)); add(endId(l.target), endId(l.source)); }
    return map;
  }, [drawn]);

  // A handful of labels is readable; a label on everything is not.
  const landmarks = useMemo(
    () => new Set([...drawn.nodes].sort((a, b) => b.r - a.r).slice(0, mode === "answer" ? 99 : 14).map((n) => n.id)), [drawn, mode]);

  useEffect(() => {
    const charge = fg.current?.d3Force("charge");
    charge?.strength(mode === "answer" ? -420 : -130).distanceMax(400);
    fg.current?.d3Force("link")?.distance(mode === "answer" ? 80 : 40);
    // A gentle pull inwards keeps unconnected nodes in view.
    fg.current?.d3Force("x", forceX(0).strength(0.07));
    fg.current?.d3Force("y", forceY(0).strength(0.1));
    fg.current?.d3Force("collide", forceCollide<any>((n) => n.r + (mode === "answer" ? 14 : 3)));
    fg.current?.d3ReheatSimulation();
  }, [drawn, mode, size.width]);

  const focus = hover ?? (drawn.nodes.some((n) => n.id === selected) ? selected : undefined);
  const lit = useCallback((id: string) => !focus || id === focus || !!neighbours.get(focus)?.has(id), [focus, neighbours]);

  const paint = useCallback((n: Drawn, ctx: CanvasRenderingContext2D, scale: number) => {
    const x = n.x!, y = n.y!, on = lit(n.id);
    ctx.globalAlpha = on ? 1 : 0.15;
    ctx.beginPath();
    if (n.kind === "class") ctx.rect(x - n.r * 0.9, y - n.r * 0.9, n.r * 1.8, n.r * 1.8);
    else if (n.kind === "file") ctx.roundRect(x - n.r * 0.75, y - n.r, n.r * 1.5, n.r * 2, 2);
    else ctx.arc(x, y, n.r, 0, 2 * Math.PI);
    ctx.fillStyle = colors[n.kind];
    ctx.fill();
    if (n.id === selected || n.origin === "match") {
      ctx.beginPath();
      ctx.arc(x, y, n.r * 1.35 + 3, 0, 2 * Math.PI);
      ctx.strokeStyle = n.id === selected ? colors.ink : colors.accent;
      ctx.lineWidth = 2 / Math.max(scale, 0.6);
      ctx.stroke();
    }
    ctx.globalAlpha = 1;
  }, [colors, lit, selected]);

  /** Labels go on top of every node, most important first, skipping any that would overlap. */
  const paintLabels = useCallback((ctx: CanvasRenderingContext2D, scale: number) => {
    const px = 11.5 / scale;
    const rank = (n: Drawn) => (n.id === focus ? 1000 : 0) + (n.id === selected ? 500 : 0) + (n.origin === "match" ? 100 : 0) + n.r;
    const wanted = (drawn.nodes as Drawn[])
      .filter((n) => n.x !== undefined && lit(n.id) && (focus || landmarks.has(n.id) || scale * n.r > 14))
      .sort((a, b) => rank(b) - rank(a));
    const placed: [number, number, number, number][] = [];
    ctx.font = `500 ${px}px "Inter Variable", sans-serif`;
    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    ctx.lineJoin = "round";
    ctx.lineWidth = 3 / scale;
    ctx.strokeStyle = colors.bg;
    ctx.fillStyle = colors.ink;
    for (const n of wanted) {
      const label = mode === "answer" ? n.qualname.split("/").pop()! : n.name;
      const ring = n.id === selected || n.origin === "match" ? n.r * 0.35 + 3 : 0;
      const top = n.y! + n.r + ring + 3 / scale;
      const half = ctx.measureText(label).width / 2 + 3 / scale;
      const rect: [number, number, number, number] = [n.x! - half, top, n.x! + half, top + px * 1.15];
      if (placed.some((p) => rect[0] < p[2] && rect[2] > p[0] && rect[1] < p[3] && rect[3] > p[1])) continue;
      placed.push(rect);
      ctx.strokeText(label, n.x!, top);
      ctx.fillText(label, n.x!, top);
    }
  }, [colors, drawn, focus, landmarks, lit, mode, selected]);

  const empty = mode === "answer" ? !drawn.nodes.length : data && !data.nodes.length;
  const kinds = (Object.keys(KIND_NAMES) as Kind[]).filter((k) => drawn.nodes.some((n) => n.kind === k));

  return (
    <div className="graph" ref={box}>
      {size.width > 0 && (
        <ForceGraph
          ref={fg} width={size.width} height={size.height} graphData={drawn} nodeId="id"
          nodeLabel={() => ""} nodeCanvasObject={paint as any} onRenderFramePost={paintLabels}
          nodePointerAreaPaint={(n: any, color, ctx) => {
            ctx.fillStyle = color;
            ctx.beginPath();
            ctx.arc(n.x, n.y, n.r + 4, 0, 2 * Math.PI);
            ctx.fill();
          }}
          linkColor={(l: any) => {
            const touches = focus && (endId(l.source) === focus || endId(l.target) === focus);
            return touches ? colors.accent : focus ? "transparent" : colors.line;
          }}
          linkLineDash={(l: any) => (l.type === "contains" ? [2, 3] : l.type === "inherits" ? [6, 3] : null)}
          linkWidth={(l: any) => (mode === "answer" ? 1.5 : Math.min(3, 0.8 + (l.weight ?? 1) / 8))}
          linkDirectionalArrowLength={(l: any) => (l.type === "contains" ? 0 : mode === "answer" ? 7 : 3)}
          linkDirectionalArrowRelPos={0.75} linkDirectionalArrowColor={() => (focus ? colors.accent : colors.file)}
          onNodeClick={(n: any) => onSelect(n.id)} onBackgroundClick={() => onSelect(undefined)}
          onNodeHover={(n: any) => setHover(n?.id)}
          warmupTicks={60} cooldownTicks={90} cooldownTime={2500}
          onEngineStop={() => { if (!fitted.current && drawn.nodes.length) { fitted.current = true; fg.current?.zoomToFit(300, 60); } }}
        />
      )}
      <div className="graph-tools">
        <div className="segmented" role="group" aria-label="What to draw">
          {evidence && <button aria-pressed={mode === "answer"} onClick={() => setMode("answer")}>Answer</button>}
          <button aria-pressed={mode === "files"} onClick={() => setMode("files")}>Files</button>
          <button aria-pressed={mode === "symbols"} onClick={() => setMode("symbols")}>Symbols</button>
        </div>
        {mode !== "answer" && (
          <label className="check"><input type="checkbox" checked={tests} onChange={(e) => setTests(e.target.checked)} /> Tests</label>
        )}
        <button className="icon" onClick={() => fg.current?.zoomToFit(300, 60)} aria-label="Fit graph to view" title="Fit to view"><Maximize size={15} /></button>
      </div>
      <div className="legend">
        {kinds.map((k) => <span key={k}><i className={`kind ${k}`} /> {KIND_NAMES[k]}</span>)}
        {mode === "answer" && <span><i className="ring" /> Matched your question</span>}
        {mode !== "answer" && data && data.total > data.nodes.length && (
          <span>Showing the {data.nodes.length} most connected of {data.total}</span>
        )}
      </div>
      {error && <p role="alert" className="empty over error-text">{error}</p>}
      {!error && mode !== "answer" && !data && <p className="empty over muted">Loading graph…</p>}
      {empty && <p className="empty over muted">Nothing to draw here. Try turning tests on.</p>}
    </div>
  );
}
