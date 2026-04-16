"use client";

import { useCallback, useEffect, useMemo, useState } from "react";
import JSZip from "jszip";

const API = process.env.NEXT_PUBLIC_API_URL ?? "http://127.0.0.1:8000";

type PrismGroupDef = { name: string; wells: string };

type PrismAnalyzeResult = {
  value_col: string;
  plot_png_base64: string;
  anova: Record<string, unknown>[];
  anova_error: string | null;
  anova_format?: string | null;
  anova_columns?: string[] | null;
  anova_settings?: Record<string, unknown> | null;
  sig_records?: Record<string, unknown>[] | null;
};

type PrismAnalyzeResponse = {
  matched_columns: string[];
  results: PrismAnalyzeResult[];
  anova_format?: string | null;
  anova_settings?: Record<string, unknown> | null;
};

type Band = "Delta" | "Theta" | "Alpha";

export default function Home() {
  const [files, setFiles] = useState<File[]>([]);
  const [timeLabels, setTimeLabels] = useState<string[]>([]);
  const [title, setTitle] = useState("");
  const [wellCol, setWellCol] = useState("Well_name");
  const [dark, setDark] = useState(false);
  const [showPoints, setShowPoints] = useState(true);
  const [showSignificance, setShowSignificance] = useState(true);
  const [selectedBands, setSelectedBands] = useState<Set<Band>>(new Set(["Delta", "Theta", "Alpha"]));
  const [stat, setStat] = useState("Mean");
  const [features, setFeatures] = useState<string[]>(["Offset"]);
  const [featureDraft, setFeatureDraft] = useState("");
  const [groups, setGroups] = useState<PrismGroupDef[]>([
    { name: "Vehicle", wells: "" },
    { name: "PTX", wells: "" },
  ]);
  const [loadingRun, setLoadingRun] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [response, setResponse] = useState<PrismAnalyzeResponse | null>(null);
  const [activeBand, setActiveBand] = useState<Band>("Delta");
  const [downloadingAll, setDownloadingAll] = useState(false);

  const fileKey = (f: File) => `${f.name}::${f.size}::${f.lastModified}`;

  const addFiles = useCallback((incoming: File[]) => {
    if (!incoming.length) return;
    setResponse(null);
    setError(null);
    setFiles((prev) => {
      const map = new Map<string, File>();
      for (const f of prev) map.set(fileKey(f), f);
      for (const f of incoming) map.set(fileKey(f), f);
      const next = Array.from(map.values());
      // Keep stable ordering: existing first, then new in picker order.
      next.sort((a, b) => {
        const ai = prev.findIndex((x) => fileKey(x) === fileKey(a));
        const bi = prev.findIndex((x) => fileKey(x) === fileKey(b));
        if (ai !== -1 && bi !== -1) return ai - bi;
        if (ai !== -1) return -1;
        if (bi !== -1) return 1;
        return 0;
      });
      return next;
    });
    setTimeLabels((prev) => {
      const prevByKey = new Map<string, string>();
      files.forEach((f, i) => prevByKey.set(fileKey(f), prev[i] ?? f.name.replace(/\.[^/.]+$/, "")));
      const incomingByKey = new Map<string, string>();
      incoming.forEach((f) => incomingByKey.set(fileKey(f), f.name.replace(/\.[^/.]+$/, "")));

      const all: File[] = [];
      const existingKeys = new Set(files.map(fileKey));
      for (const f of files) all.push(f);
      for (const f of incoming) if (!existingKeys.has(fileKey(f))) all.push(f);

      return all.map((f) => prevByKey.get(fileKey(f)) ?? incomingByKey.get(fileKey(f)) ?? f.name.replace(/\.[^/.]+$/, ""));
    });
  }, [files]);

  const removeFileAt = useCallback((idx: number) => {
    setResponse(null);
    setError(null);
    setFiles((prev) => prev.filter((_, i) => i !== idx));
    setTimeLabels((prev) => prev.filter((_, i) => i !== idx));
  }, []);

  const runAnalyze = useCallback(async () => {
    if (files.length < 2) {
      setError("Upload all CSV files (at least 2 timepoints) to run a 2-way analysis.");
      return;
    }
    setLoadingRun(true);
    setError(null);
    try {
      const fd = new FormData();
      for (const f of files) fd.append("files", f);
      fd.append("time_labels", JSON.stringify(timeLabels));
      fd.append("well_col", wellCol);
      fd.append("groups", JSON.stringify(groups));
      fd.append("stat", stat);
      fd.append("features", JSON.stringify(features.filter((f) => f.trim())));
      fd.append("bands", JSON.stringify(Array.from(selectedBands)));
      fd.append("title", title);
      fd.append("dark", String(dark));
      fd.append("show_points", String(showPoints));
      fd.append("show_significance", String(showSignificance));

      const res = await fetch(`${API}/prism-analyze-multi`, { method: "POST", body: fd });
      if (!res.ok) {
        const t = await res.text();
        throw new Error(t || res.statusText);
      }
      setResponse((await res.json()) as PrismAnalyzeResponse);
    } catch (e) {
      setError(e instanceof Error ? e.message : "Analysis failed");
    } finally {
      setLoadingRun(false);
    }
  }, [files, timeLabels, wellCol, groups, stat, features, selectedBands, title, dark, showPoints, showSignificance]);

  const resultsByBand = useMemo(() => {
    const out: Record<Band, PrismAnalyzeResult[]> = { Delta: [], Theta: [], Alpha: [] };
    const rs = response?.results ?? [];
    for (const r of rs) {
      const name = String(r.value_col ?? "").toLowerCase();
      if (name.startsWith("delta")) out.Delta.push(r);
      else if (name.startsWith("theta")) out.Theta.push(r);
      else if (name.startsWith("alpha")) out.Alpha.push(r);
      else {
        // If band isn't encoded in the column name, include in all currently selected bands
        for (const b of selectedBands) out[b].push(r);
      }
    }
    return out;
  }, [response, selectedBands]);

  useEffect(() => {
    if (!selectedBands.has(activeBand)) {
      const first = Array.from(selectedBands)[0];
      if (first) setActiveBand(first);
    }
  }, [activeBand, selectedBands]);

  const downloadAllGraphs = useCallback(async () => {
    if (!response?.results?.length) return;
    setDownloadingAll(true);
    setError(null);
    try {
      const zip = new JSZip();
      const folder = zip.folder("prism graph");
      if (!folder) throw new Error("Failed to create zip folder");

      const safeName = (s: string) =>
        (s || "graph")
          .trim()
          .replace(/[\\/:*?"<>|]+/g, "_")
          .replace(/\s+/g, "_")
          .slice(0, 160) || "graph";

      for (const r of response.results) {
        if (!r.plot_png_base64) continue;
        const bytes = Uint8Array.from(atob(r.plot_png_base64), (c) => c.charCodeAt(0));
        folder.file(`${safeName(r.value_col)}.png`, bytes, { binary: true });
      }

      const blob = await zip.generateAsync({ type: "blob" });
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = "prism graph.zip";
      document.body.appendChild(a);
      a.click();
      a.remove();
      URL.revokeObjectURL(url);
    } catch (e) {
      setError(e instanceof Error ? e.message : "Download failed");
    } finally {
      setDownloadingAll(false);
    }
  }, [response]);

  return (
    <div className="min-h-screen bg-zinc-50 text-zinc-900">
      <main className="mx-auto max-w-5xl px-4 py-10 sm:px-6">
        <header className="mb-10 border-b border-zinc-200 pb-8">
          <h1 className="text-2xl font-semibold tracking-tight sm:text-3xl">
            Prism-style grouped plot + two-way ANOVA
          </h1>
        </header>

        <section className="space-y-6 rounded-xl border border-zinc-200 bg-white p-6 shadow-sm">
          <div>
            <div className="flex flex-wrap items-end justify-between gap-3">
              <div className="min-w-[260px] flex-1">
                <label className="block text-sm font-medium text-zinc-800">Import CSV files</label>
                <input
                  type="file"
                  accept=".csv,text/csv"
                  multiple
                  className="mt-2 block w-full text-sm text-zinc-600 file:mr-4 file:rounded-md file:border-0 file:bg-zinc-800 file:px-4 file:py-2 file:text-sm file:font-medium file:text-white hover:file:bg-zinc-700"
                  onChange={(e) => {
                    addFiles(Array.from(e.target.files ?? []));
                    // allow re-picking same file again if needed
                    e.currentTarget.value = "";
                  }}
                />
              </div>
            </div>
          </div>

          {files.length > 0 ? (
            <div className="rounded-lg border border-zinc-200 bg-zinc-50 p-3">
              <div className="flex items-center justify-between">
                <p className="text-sm font-medium text-zinc-800">Timepoints (one per CSV)</p>
                <p className="text-xs text-zinc-500">
                  Type the timepoint for each CSV (e.g. 0, 5min, 10min).
                </p>
              </div>
              <div className="mt-3 grid gap-2">
                {files.map((f, idx) => (
                  <div key={f.name + idx} className="grid gap-2 sm:grid-cols-[1fr_220px_auto]">
                    <div className="truncate text-xs text-zinc-600">{f.name}</div>
                    <input
                      className="w-full rounded-md border border-zinc-300 bg-white px-2 py-1 text-sm"
                      value={timeLabels[idx] ?? ""}
                      onChange={(e) => {
                        const next = [...timeLabels];
                        next[idx] = e.target.value;
                        setTimeLabels(next);
                      }}
                      placeholder="e.g. 5min"
                    />
                    <button
                      type="button"
                      className="rounded-md border border-zinc-300 bg-white px-2 py-1 text-xs font-medium text-zinc-800 hover:bg-zinc-50"
                      onClick={() => removeFileAt(idx)}
                    >
                      Delete
                    </button>
                  </div>
                ))}
              </div>
            </div>
          ) : null}

          <div className="grid gap-4 sm:grid-cols-3">
            <div>
              <label className="block text-sm font-medium text-zinc-800">Well column</label>
              <input
                className="mt-1 w-full rounded-md border border-zinc-300 bg-white px-3 py-2 text-sm"
                value={wellCol}
                onChange={(e) => setWellCol(e.target.value)}
                placeholder="Well_name"
              />
              <p className="mt-1 text-xs text-zinc-500">Column that contains A1/A2/etc.</p>
            </div>
            <div>
              <label className="block text-sm font-medium text-zinc-800">Statistic</label>
              <input
                className="mt-1 w-full rounded-md border border-zinc-300 bg-white px-3 py-2 text-sm"
                value={stat}
                onChange={(e) => setStat(e.target.value)}
                placeholder="e.g. Mean, Median, Burst_Mean"
              />
              <p className="mt-1 text-xs text-zinc-500">
                Matches columns containing this token (leave blank to not filter by statistic).
              </p>
            </div>
            <div>
              <label className="block text-sm font-medium text-zinc-800">Feature</label>
              <div className="mt-1 flex gap-2">
                <input
                  className="w-full rounded-md border border-zinc-300 bg-white px-3 py-2 text-sm"
                  value={featureDraft}
                  onChange={(e) => setFeatureDraft(e.target.value)}
                  placeholder="Add feature (Offset, Exponent, Peak_Freq, ...)"
                />
                <button
                  type="button"
                  className="rounded-md bg-zinc-900 px-3 py-2 text-sm font-medium text-white disabled:cursor-not-allowed disabled:bg-zinc-400"
                  disabled={!featureDraft.trim()}
                  onClick={() => {
                    const v = featureDraft.trim();
                    if (!v) return;
                    if (!features.some((f) => f.toLowerCase() === v.toLowerCase())) {
                      setFeatures([...features, v]);
                    }
                    setFeatureDraft("");
                  }}
                >
                  Add
                </button>
              </div>
              <div className="mt-2 flex flex-wrap gap-2">
                {features.map((f) => (
                  <span key={f} className="inline-flex items-center gap-2 rounded-md bg-zinc-100 px-2 py-1 text-xs text-zinc-700">
                    {f}
                    <button
                      type="button"
                      className="text-xs font-semibold text-zinc-500 hover:text-zinc-800"
                      onClick={() => setFeatures(features.filter((x) => x !== f))}
                      aria-label={`Remove feature ${f}`}
                    >
                      ×
                    </button>
                  </span>
                ))}
              </div>
              <p className="mt-1 text-xs text-zinc-500">
                The app will match columns containing any of these features and generate graphs for all matches.
              </p>
            </div>
          </div>

          <div className="rounded-lg border border-zinc-200 bg-zinc-50 p-3">
            <p className="text-sm font-medium text-zinc-800">Bands</p>
            <div className="mt-2 flex flex-wrap gap-4 text-sm">
              {(["Delta", "Theta", "Alpha"] as Band[]).map((b) => (
                <label key={b} className="flex items-center gap-2">
                  <input
                    type="checkbox"
                    checked={selectedBands.has(b)}
                    onChange={(e) => {
                      const next = new Set(selectedBands);
                      if (e.target.checked) next.add(b);
                      else next.delete(b);
                      setSelectedBands(next);
                    }}
                  />
                  {b}
                </label>
              ))}
            </div>
          </div>

          <div className="rounded-lg border border-zinc-200 bg-zinc-50 p-3">
            <div className="flex items-center justify-between">
              <p className="text-sm font-medium text-zinc-800">Groups (type wells for each group)</p>
              <button
                type="button"
                className="text-xs font-medium text-blue-700 underline-offset-2 hover:underline"
                onClick={() => setGroups([...groups, { name: `Group ${groups.length + 1}`, wells: "" }])}
              >
                + Add group
              </button>
            </div>
            <div className="mt-3 grid gap-3">
              {groups.map((g, idx) => (
                <div key={idx} className="rounded-md border border-zinc-200 bg-white p-3">
                  <div className="grid gap-3 sm:grid-cols-3">
                    <div>
                      <label className="block text-xs font-medium text-zinc-700">Group name</label>
                      <input
                        className="mt-1 w-full rounded-md border border-zinc-300 px-2 py-1 text-sm"
                        value={g.name}
                        onChange={(e) => {
                          const next = [...groups];
                          next[idx] = { ...next[idx]!, name: e.target.value };
                          setGroups(next);
                        }}
                        placeholder="Vehicle / PTX / ..."
                      />
                    </div>
                    <div className="sm:col-span-2">
                      <label className="block text-xs font-medium text-zinc-700">Wells</label>
                      <input
                        className="mt-1 w-full rounded-md border border-zinc-300 px-2 py-1 text-sm"
                        value={g.wells}
                        onChange={(e) => {
                          const next = [...groups];
                          next[idx] = { ...next[idx]!, wells: e.target.value };
                          setGroups(next);
                        }}
                        placeholder="e.g. A1 A2 A3 or A1-A8 or A1, B2, C3"
                      />
                      <p className="mt-1 text-[11px] text-zinc-500">
                        Assign wells to this group (these define the treatment groups).
                      </p>
                    </div>
                  </div>
                  <div className="mt-2">
                    <button
                      type="button"
                      className="text-xs font-medium text-red-700 underline-offset-2 hover:underline"
                      onClick={() => setGroups(groups.filter((_, i) => i !== idx))}
                      disabled={groups.length <= 1}
                    >
                      Remove group
                    </button>
                  </div>
                </div>
              ))}
            </div>
          </div>

          <div className="grid gap-4 sm:grid-cols-3">
            <div className="sm:col-span-2">
              <label className="block text-sm font-medium text-zinc-800">Graph title (optional)</label>
              <input
                type="text"
                className="mt-1 w-full rounded-md border border-zinc-300 px-3 py-2 text-sm"
                value={title}
                onChange={(e) => setTitle(e.target.value)}
                placeholder="Optional overall title"
              />
            </div>
            <div>
              <label className="block text-sm font-medium text-zinc-800">Style</label>
              <div className="mt-2 space-y-3 rounded-md border border-zinc-200 bg-zinc-50 p-3 text-sm">
                <label className="flex items-center gap-2">
                  <input type="checkbox" checked={dark} onChange={(e) => setDark(e.target.checked)} />
                  Dark (Prism-like) theme
                </label>
                <label className="flex items-center gap-2">
                  <input
                    type="checkbox"
                    checked={showPoints}
                    onChange={(e) => setShowPoints(e.target.checked)}
                  />
                  Show individual points
                </label>
                <label className="flex items-center gap-2">
                  <input
                    type="checkbox"
                    checked={showSignificance}
                    onChange={(e) => setShowSignificance(e.target.checked)}
                  />
                  Show significance brackets
                </label>
              </div>
            </div>
          </div>

          <div className="flex flex-wrap gap-3">
            <button
              type="button"
              disabled={
                files.length === 0 ||
                loadingRun ||
                timeLabels.some((t) => !t.trim()) ||
                groups.length === 0 ||
                groups.every((g) => !g.wells.trim()) ||
                selectedBands.size === 0 ||
                features.filter((f) => f.trim()).length === 0
              }
              onClick={() => void runAnalyze()}
              className="rounded-md bg-zinc-900 px-4 py-2 text-sm font-medium text-white disabled:cursor-not-allowed disabled:bg-zinc-400"
            >
              {loadingRun ? "Running…" : "Generate Prism graphs"}
            </button>
            <button
              type="button"
              onClick={() => void downloadAllGraphs()}
              disabled={downloadingAll || !(response?.results?.length ?? 0)}
              className="rounded-md border border-zinc-300 bg-white px-4 py-2 text-sm font-medium text-zinc-900 hover:bg-zinc-50 disabled:cursor-not-allowed disabled:opacity-50"
              title="Downloads a ZIP containing a folder named 'prism graph' with all PNGs"
            >
              {downloadingAll ? "Downloading…" : "Download all graphs"}
            </button>
          </div>

          {error ? (
            <div className="rounded-md border border-red-200 bg-red-50 px-3 py-2 text-sm text-red-800">
              {error}
            </div>
          ) : null}
        </section>

        {response?.results?.length ? (
          <div className="mt-10 space-y-10">
            <section className="rounded-lg border border-zinc-200 bg-white p-4">
              <p className="text-sm font-medium text-zinc-900">View band</p>
              <p className="mt-1 text-xs text-zinc-500">Switch between Delta/Theta/Alpha outputs.</p>
              <div className="mt-3 flex flex-wrap gap-2">
                {(["Delta", "Theta", "Alpha"] as Band[]).map((b) => {
                  const enabled = selectedBands.has(b);
                  const active = activeBand === b;
                  return (
                    <button
                      key={b}
                      type="button"
                      onClick={() => setActiveBand(b)}
                      disabled={!enabled}
                      className={[
                        "rounded-full px-3 py-1 text-sm font-medium border",
                        !enabled ? "border-zinc-200 text-zinc-400" : "",
                        enabled && active ? "border-zinc-900 bg-zinc-900 text-white" : "",
                        enabled && !active ? "border-zinc-300 bg-white text-zinc-900 hover:bg-zinc-50" : "",
                      ].join(" ")}
                    >
                      {b}
                    </button>
                  );
                })}
              </div>
            </section>

            <section className="rounded-lg border border-zinc-200 bg-white p-4">
              <p className="text-sm font-medium text-zinc-900">Matched columns</p>
              <p className="mt-1 text-xs text-zinc-500">
                These columns matched your Band/Statistic/Feature selections.
              </p>
              <div className="mt-2 flex flex-wrap gap-2">
                {response.matched_columns.map((c) => (
                  <span key={c} className="rounded-md bg-zinc-100 px-2 py-1 text-xs text-zinc-700">
                    {c}
                  </span>
                ))}
              </div>
            </section>

            {(resultsByBand[activeBand] ?? []).map((r) => {
              const src = `data:image/png;base64,${r.plot_png_base64}`;
              return (
                <section key={r.value_col} className="space-y-4">
                  <div className="flex flex-wrap items-center justify-between gap-3">
                    <h2 className="text-lg font-semibold text-zinc-900">{r.value_col}</h2>
                    <a
                      href={src}
                      download={`${r.value_col}.png`}
                      className="text-sm font-medium text-blue-700 underline-offset-2 hover:underline"
                    >
                      Download PNG
          </a>
        </div>
                  {/* eslint-disable-next-line @next/next/no-img-element */}
                  <img
                    src={src}
                    alt={`${r.value_col} plot`}
                    className="max-w-full rounded-lg border border-zinc-200 bg-white"
                  />
                  <div>
                    <h3 className="text-sm font-semibold text-zinc-900">Two-way ANOVA (Prism, matching)</h3>
                    {r.anova_error ? (
                      <p className="text-sm text-amber-800">{r.anova_error}</p>
                    ) : (
                      <div className="mt-2 overflow-x-auto rounded-lg border border-zinc-200">
                        <table className="min-w-full text-left text-sm">
                          <thead className="bg-zinc-100 text-zinc-700">
                            <tr>
                              {(r.anova_columns ?? (r.anova[0] ? Object.keys(r.anova[0]) : [])).map((k) => (
                                <th key={k} className="px-3 py-2 font-medium">
                                  {k}
                                </th>
                              ))}
                            </tr>
                          </thead>
                          <tbody>
                            {r.anova.map((row, i) => (
                              <tr key={i} className="border-t border-zinc-200 odd:bg-white even:bg-zinc-50">
                                {(r.anova_columns ?? Object.keys(row)).map((k) => {
                                  const v = row[k];
                                  return (
                                    <td key={k} className="px-3 py-2">
                                      {v == null ? "" : typeof v === "number" ? v.toPrecision(4) : String(v)}
                                    </td>
                                  );
                                })}
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      </div>
                    )}
                  </div>
                </section>
              );
            })}
          </div>
        ) : null}
      </main>
    </div>
  );
}
