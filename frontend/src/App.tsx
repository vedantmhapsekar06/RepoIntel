import { useCallback, useEffect, useState } from "react";
import { api, type Config, type Repo } from "./api";
import Home from "./Home";
import Workspace from "./Workspace";

const readHash = () => decodeURIComponent(location.hash.replace(/^#\/?/, ""));

export default function App() {
  const [config, setConfig] = useState<Config>();
  const [repos, setRepos] = useState<Repo[]>();
  const [error, setError] = useState("");
  const [openId, setOpenId] = useState(readHash);

  const refresh = useCallback(async () => {
    try {
      setRepos(await api.repos());
      setError("");
    } catch (e) {
      setError((e as Error).message);
    }
  }, []);

  useEffect(() => {
    const onHash = () => setOpenId(readHash());
    addEventListener("hashchange", onHash);
    return () => removeEventListener("hashchange", onHash);
  }, []);

  useEffect(() => { refresh(); }, [refresh]);
  useEffect(() => { if (repos && !config) api.config().then(setConfig, () => {}); }, [repos, config]);

  // Poll while something is being analysed, or while the server is unreachable.
  const busy = repos?.some((r) => r.status === "queued" || r.status === "running");
  useEffect(() => {
    if (!busy && !error) return;
    const timer = setInterval(refresh, busy ? 700 : 3000);
    return () => clearInterval(timer);
  }, [busy, error, refresh]);

  const open = repos?.find((r) => r.id === openId && r.run);
  useEffect(() => {
    document.title = open ? `${open.owner}/${open.name} · RepoIntel` : "RepoIntel";
  }, [open?.id]);

  if (open) return <Workspace key={open.run} repo={open} config={config} refresh={refresh} />;
  return <Home repos={repos} config={config} serverError={error} refresh={refresh} />;
}
