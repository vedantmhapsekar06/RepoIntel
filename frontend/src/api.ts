export type Kind = "file" | "class" | "function" | "method" | "external";
export type EdgeType = "calls" | "imports" | "inherits" | "references" | "contains";

export interface GraphNode {
  id: string; kind: Kind; name: string; qualname: string; path: string; start: number; end: number; degree?: number;
}
export interface GraphLink { source: string; target: string; type: EdgeType; weight?: number }
export interface GraphData { nodes: GraphNode[]; links: GraphLink[]; total: number }
export interface NodeDetail extends GraphNode {
  signature: string; doc: string;
  outgoing: { type: EdgeType; node: GraphNode }[];
  incoming: { type: EdgeType; node: GraphNode }[];
}
export interface Stats {
  files: number; classes: number; functions: number; externals: number; relationships: number; chunks: number;
  skipped: number; unparsed: number; languages: Record<string, number>;
  hubs: { id: string; name: string; kind: Kind; count: number }[];
}
export interface Repo {
  id: string; owner: string; name: string; url: string; status: "queued" | "running" | "ready" | "failed";
  stage: string; progress: number; error: string | null; run: string | null;
  commit?: string; description?: string; store?: string; seconds?: number; stats?: Stats;
}
export interface Config { llm: boolean; model: string; store: string; embedding_model: string; stages: string[] }
export interface FileEntry { path: string; symbols: GraphNode[] }
export interface Source {
  n: number; id: string; origin: "match" | "graph"; reason: string; score: number; kind: Kind;
  name: string; path: string; start: number; end: number;
}
export interface Message {
  role: "user" | "assistant"; content: string;
  sources?: Source[]; links?: GraphLink[]; notice?: string; error?: string; stopped?: boolean;
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let res: Response;
  try {
    res = await fetch(`/api${path}`, init);
  } catch {
    throw new Error("Can't reach the RepoIntel server. Check that it is running.");
  }
  if (!res.ok) throw new Error(await errorText(res));
  return res.status === 204 ? (undefined as T) : res.json();
}

async function errorText(res: Response) {
  try {
    const { detail } = await res.json();
    if (typeof detail === "string") return detail;
  } catch { /* not JSON: usually the dev proxy with no server behind it */ }
  return res.status >= 500 ? "The RepoIntel server isn't responding. Check that it is running." : `Request failed (${res.status}).`;
}

const post = (body: unknown): RequestInit => ({
  method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
});
const at = (id: string) => `/repos/${encodeURIComponent(id)}`;

export const api = {
  config: () => request<Config>("/config"),
  repos: () => request<Repo[]>("/repos"),
  repo: (id: string) => request<Repo>(at(id)),
  analyse: (url: string, force = false) => request<Repo>("/repos", post({ url, force })),
  remove: (id: string) => request<void>(at(id), { method: "DELETE" }),
  graph: (id: string, level: "files" | "symbols", tests: boolean) =>
    request<GraphData>(`${at(id)}/graph?level=${level}&tests=${tests}`),
  files: (id: string) => request<FileEntry[]>(`${at(id)}/files`),
  file: (id: string, path: string) =>
    request<{ path: string; content: string; language: string }>(`${at(id)}/file?path=${encodeURIComponent(path)}`),
  node: (id: string, node: string) => request<NodeDetail>(`${at(id)}/node?id=${encodeURIComponent(node)}`),
};

export async function ask(
  id: string, question: string, history: Message[], signal: AbortSignal,
  onEvent: (name: string, data: any) => void,
) {
  const res = await fetch(`/api${at(id)}/ask`, {
    ...post({ question, history: history.map(({ role, content }) => ({ role, content })) }), signal,
  });
  if (!res.ok || !res.body) throw new Error(await errorText(res));
  const reader = res.body.pipeThrough(new TextDecoderStream()).getReader();
  let buffer = "";
  for (;;) {
    const { done, value } = await reader.read();
    if (done) return;
    buffer += value;
    const blocks = buffer.split("\n\n");
    buffer = blocks.pop()!;
    for (const block of blocks) {
      const [event, data] = block.split("\n");
      onEvent(event.slice(7), JSON.parse(data.slice(6)));
    }
  }
}
