"use client";
import TutorialDrawer from "@/components/TutorialDrawer";

import { useEffect, useState } from "react";

import MriSliceGrid from "./components/MriSliceGrid";

interface Study {
  id: string;
  patient_label: string;
  modality: "DICOM" | "MRI" | "Pathology" | "Retina" | "ECG" | "Signal";
  qc_passed: boolean;
  qc_notes: string[];
  severity: "high" | "review" | "routine";
  status: string;
  description: string;
}

interface ModelCard {
  model_id: string;
  name: string;
  modality: string;
  dataset: string;
  metrics: Record<string, number>;
  intended_use: string;
  limitations: string[];
  weights_present: boolean;
  disclaimer: string;
}

interface Measurement {
  label: string;
  value: number;
  unit: string;
}

interface InferenceResponse {
  modality: string;
  model_id: string;
  label: string;
  confidence: number;
  top3: Record<string, number>;
  coverage_pct?: number;
  mask_base64?: string;
  overlay_base64?: string;
  measurements: Measurement[];
  warnings: string[];
  disclaimer: string;
}

interface SignalAnalysisResponse {
  estimated_bpm: number;
  alarm_status: string;
  alarm_message: string;
  time_s: number[];
  noisy: number[];
  filtered: number[];
}

const API = "http://localhost:8000";

export default function MedSuiteHome() {
  const [tutorialOpen, setTutorialOpen] = useState(false);
  const [tab, setTab] = useState<"worklist" | "reading" | "signals" | "models">("reading");
  const [studies, setStudies] = useState<Study[]>([]);
  const [models, setModels] = useState<ModelCard[]>([]);
  const [selectedId, setSelectedId] = useState("");
  const [apiStatus, setApiStatus] = useState<"connected" | "offline">("offline");

  const [modality, setModality] = useState<"mri" | "tissue" | "retina" | "ecg">("mri");
  const [file, setFile] = useState<File | null>(null);
  const [threshold, setThreshold] = useState(0.5);
  const [hrBpm, setHrBpm] = useState(75);
  const [viewMode, setViewMode] = useState<"overlay" | "mask">("overlay");
  const [result, setResult] = useState<InferenceResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const [notes, setNotes] = useState("");
  const [reportMd, setReportMd] = useState("");

  const [sigData, setSigData] = useState<SignalAnalysisResponse | null>(null);
  const [cutoffHz, setCutoffHz] = useState(25);
  const [noiseAmp, setNoiseAmp] = useState(0.25);

  useEffect(() => {
    Promise.all([
      fetch(`${API}/api/studies`).then((r) => r.json()),
      fetch(`${API}/api/models`).then((r) => r.json()),
    ])
      .then(([sData, mData]) => {
        setStudies(sData);
        setModels(mData);
        if (sData.length) setSelectedId(sData[0].id);
        setApiStatus("connected");
      })
      .catch(() => setApiStatus("offline"));
  }, []);

  const selectedStudy = studies.find((s) => s.id === selectedId);

  function selectStudyAndSync(s: Study) {
    setSelectedId(s.id);
    setFile(null);
    setResult(null);
    setError(null);
    if (s.modality === "MRI") setModality("mri");
    else if (s.modality === "Pathology") setModality("tissue");
    else if (s.modality === "Retina") setModality("retina");
    else if (s.modality === "ECG") setModality("ecg");
  }

  async function runInference() {
    setError(null);
    if (modality !== "ecg" && !file) {
      setError("Select an image file first.");
      return;
    }
    setLoading(true);
    try {
      const form = new FormData();
      if (file) form.append("file", file);
      if (modality === "mri") form.append("threshold", String(threshold));
      if (modality === "ecg") form.append("hr_bpm", String(hrBpm));

      const res = await fetch(`${API}/api/infer/${modality}`, { method: "POST", body: form });
      if (!res.ok) {
        const body = await res.json().catch(() => ({}));
        throw new Error(body.detail || `Request failed (${res.status})`);
      }
      const data: InferenceResponse = await res.json();
      setResult(data);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Inference failed");
    } finally {
      setLoading(false);
    }
  }

  async function runSignalQc() {
    setError(null);
    const res = await fetch(`${API}/api/signal/analyze`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        fs: 250,
        duration_s: 5,
        hr_bpm: hrBpm,
        noise_amp: noiseAmp,
        cutoff_hz: cutoffHz,
        low_bpm: 50,
        high_bpm: 120,
      }),
    });
    if (res.ok) setSigData(await res.json());
  }

  async function exportMarkdownReport() {
    const res = await fetch(`${API}/api/report/markdown`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        study_id: selectedId || "STU-001",
        reviewer_notes: notes,
        sign_off_status: "acknowledged_prototype",
        last_inference: result,
      }),
    });
    if (res.ok) setReportMd(await res.text());
  }

  return (
    <div className="min-h-screen bg-[#0B0F14] text-slate-100 flex flex-col">
      <header className="border-b border-slate-800 px-5 py-3 flex flex-wrap items-center justify-between gap-3 bg-[#0F151D]">
        <div className="flex items-center gap-3 min-w-0">
          <span className="font-semibold text-base tracking-tight text-white">Med-Suite</span>
          <span className="text-xs px-2 py-0.5 rounded bg-cyan-500/15 text-cyan-300 border border-cyan-500/30">
            v2
          </span>
          <span className="hidden sm:inline text-xs text-slate-400 truncate">
            Research &amp; educational prototype — not for clinical use
          </span>
        </div>
        <nav className="flex items-center gap-1.5">
          {(["worklist", "reading", "signals", "models"] as const).map((t) => (
            <button
              key={t}
              onClick={() => setTab(t)}
              className={`px-3 py-1.5 rounded text-xs sm:text-sm capitalize transition ${
                tab === t
                  ? "bg-cyan-500/20 text-cyan-300 border border-cyan-500/40"
                  : "text-slate-400 hover:text-white border border-transparent"
              }`}
            >
              {t}
            </button>
          ))}
          <span
            className={`ml-2 text-xs px-2.5 py-1 rounded-full ${
              apiStatus === "connected"
                ? "bg-emerald-500/15 text-emerald-300"
                : "bg-amber-500/15 text-amber-300"
            }`}
          >
            API: {apiStatus}
          </span>
        </nav>
              <button type="button" onClick={() => setTutorialOpen(true)} className="rounded-lg border border-slate-700 bg-slate-800/80 px-3 py-1.5 text-xs font-medium text-slate-200 hover:bg-slate-700">Tutorial</button>
      </header>

      <main className="flex-1 p-5 max-w-7xl w-full mx-auto space-y-4">
        {error && (
          <div className="rounded-lg border border-rose-500/40 bg-rose-500/10 px-4 py-2.5 text-sm text-rose-200">
            {error}
          </div>
        )}

        {tab === "worklist" && (
          <div className="bg-[#121821] border border-slate-800 rounded-xl overflow-x-auto">
            <table className="w-full text-sm text-left">
              <thead className="bg-[#0F151D] text-slate-400 border-b border-slate-800">
                <tr>
                  <th className="px-4 py-3">Study ID</th>
                  <th className="px-4 py-3">Case</th>
                  <th className="px-4 py-3">Modality</th>
                  <th className="px-4 py-3">QC</th>
                  <th className="px-4 py-3">Severity</th>
                  <th className="px-4 py-3">Status</th>
                </tr>
              </thead>
              <tbody>
                {studies.map((s) => (
                  <tr
                    key={s.id}
                    onClick={() => {
                      selectStudyAndSync(s);
                      setTab("reading");
                    }}
                    className="border-b border-slate-800/60 hover:bg-slate-800/40 cursor-pointer"
                  >
                    <td className="px-4 py-3 font-mono text-cyan-300">{s.id}</td>
                    <td className="px-4 py-3">{s.patient_label}</td>
                    <td className="px-4 py-3">{s.modality}</td>
                    <td className="px-4 py-3 text-emerald-300">
                      {s.qc_passed ? "PASS" : "FLAG"}
                    </td>
                    <td className="px-4 py-3 capitalize">{s.severity}</td>
                    <td className="px-4 py-3 capitalize text-slate-400">{s.status}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}

        {tab === "reading" && (
          <div className="grid grid-cols-1 xl:grid-cols-12 gap-4">
            <aside className="xl:col-span-3 bg-[#121821] border border-slate-800 rounded-xl p-4 space-y-2">
              <h2 className="text-xs font-semibold uppercase tracking-wider text-slate-400 mb-2">
                Worklist Queue
              </h2>
              {studies.map((s) => (
                <button
                  key={s.id}
                  onClick={() => selectStudyAndSync(s)}
                  className={`w-full text-left p-3 rounded-lg border transition ${
                    s.id === selectedId
                      ? "bg-slate-800/80 border-cyan-500/50"
                      : "bg-slate-900/40 border-slate-800 hover:border-slate-700"
                  }`}
                >
                  <div className="flex justify-between text-xs mb-1">
                    <span className="font-mono text-cyan-300">{s.id}</span>
                    <span className="text-slate-400">{s.modality}</span>
                  </div>
                  <div className="text-sm font-medium">{s.patient_label}</div>
                </button>
              ))}
            </aside>

            <section className="xl:col-span-6 bg-[#121821] border border-slate-800 rounded-xl p-5 flex flex-col gap-4">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <h2 className="font-semibold">
                  {selectedStudy ? `${selectedStudy.id} - ${selectedStudy.modality}` : "Reading Room"}
                </h2>
                <div className="flex gap-1.5">
                  {(["mri", "tissue", "retina", "ecg"] as const).map((m) => (
                    <button
                      key={m}
                      onClick={() => {
                        setModality(m);
                        setResult(null);
                      }}
                      className={`px-2.5 py-1 rounded text-xs uppercase border ${
                        modality === m
                          ? "bg-cyan-500/20 text-cyan-300 border-cyan-500/40"
                          : "bg-slate-900 text-slate-400 border-slate-800"
                      }`}
                    >
                      {m}
                    </button>
                  ))}
                </div>
              </div>

              <div className="flex flex-wrap items-center gap-3 text-sm">
                <input
                  key={modality} type="file"
                  accept={modality === "ecg" ? ".csv,.npy" : "image/png,image/jpeg"}
                  onChange={(e) => setFile(e.target.files?.[0] ?? null)}
                  className="text-xs text-slate-300 file:mr-3 file:py-1.5 file:px-3 file:rounded file:border-0 file:bg-slate-800 file:text-slate-100 hover:file:bg-slate-700"
                />

                {modality === "mri" && (
                  <label className="flex items-center gap-2 text-xs text-slate-400">
                    Threshold: {threshold.toFixed(2)}
                    <input
                      type="range"
                      min="0.1"
                      max="0.9"
                      step="0.05"
                      value={threshold}
                      onChange={(e) => setThreshold(Number(e.target.value))}
                    />
                  </label>
                )}

                {modality === "ecg" && (
                  <label className="flex items-center gap-2 text-xs text-slate-400">
                    Synth HR: {hrBpm} BPM
                    <input
                      type="range"
                      min="40"
                      max="180"
                      step="5"
                      value={hrBpm}
                      onChange={(e) => setHrBpm(Number(e.target.value))}
                    />
                  </label>
                )}

                <button
                  onClick={runInference}
                  disabled={loading || (modality !== "ecg" && !file)}
                  className="px-3.5 py-1.5 rounded bg-cyan-500 text-slate-950 font-medium text-xs disabled:opacity-40"
                >
                  {loading ? "Running..." : `Run ${modality.toUpperCase()}`}
                </button>
              </div>

              {result?.mask_base64 && (
                <div className="flex items-center gap-2 text-xs">
                  <button
                    onClick={() => setViewMode("overlay")}
                    className={`px-2.5 py-1 rounded border ${
                      viewMode === "overlay"
                        ? "bg-cyan-500/20 text-cyan-300 border-cyan-500/40"
                        : "bg-slate-900 text-slate-400 border-slate-800"
                    }`}
                  >
                    Overlay
                  </button>
                  <button
                    onClick={() => setViewMode("mask")}
                    className={`px-2.5 py-1 rounded border ${
                      viewMode === "mask"
                        ? "bg-cyan-500/20 text-cyan-300 border-cyan-500/40"
                        : "bg-slate-900 text-slate-400 border-slate-800"
                    }`}
                  >
                    Binary Mask
                  </button>
                </div>
              )}

              <div className="min-h-75 rounded-lg bg-[#0B0F14] border border-slate-800 flex items-center justify-center p-4">
                {result?.mask_base64 ? (
                  <img
                    src={`data:image/png;base64,${
                      viewMode === "overlay" && result.overlay_base64
                        ? result.overlay_base64
                        : result.mask_base64
                    }`}
                    alt="Model segmentation output"
                    className="max-h-90 rounded border border-slate-700"
                  />
                ) : result ? (
                  <div className="w-full max-w-md space-y-3">
                    <div className="text-xs font-mono text-cyan-300">{result.model_id}</div>
                    <div className="text-xl font-semibold">{result.label}</div>
                    <div className="text-xs text-slate-400">
                      Confidence: {(result.confidence * 100).toFixed(1)}%
                    </div>
                    <div className="space-y-1.5 pt-2">
                      {Object.entries(result.top3).map(([k, v]) => (
                        <div
                          key={k}
                          className="flex justify-between text-xs bg-slate-900/80 px-3 py-2 rounded"
                        >
                          <span>{k}</span>
                          <span className="font-mono text-cyan-300">{(v * 100).toFixed(1)}%</span>
                        </div>
                      ))}
                    </div>
                  </div>
                ) : (
                  <p className="text-sm text-slate-500">
                    Upload an input (or run synthetic ECG) to inspect model output.
                  </p>
                )}
              </div>
            </section>

            <aside className="xl:col-span-3 bg-[#121821] border border-slate-800 rounded-xl p-4 space-y-4">
              <h2 className="text-xs font-semibold uppercase tracking-wider text-slate-400">
                Findings &amp; Report
              </h2>
              {selectedStudy && (
                <p className="text-xs text-slate-300 leading-relaxed">{selectedStudy.description}</p>
              )}
              {result && (
                <div className="p-3 rounded-lg bg-[#0B0F14] border border-slate-800 space-y-1.5 text-sm">
                  <div className="text-xs text-slate-400">{result.modality}</div>
                  <div className="font-semibold text-cyan-300">{result.label}</div>
                  {result.warnings.map((w) => (
                    <p key={w} className="text-[11px] text-amber-300/90">
                      {w}
                    </p>
                  ))}
                </div>
              )}

              <div className="space-y-2 pt-2 border-t border-slate-800">
                <textarea
                  value={notes}
                  onChange={(e) => setNotes(e.target.value)}
                  placeholder="Reviewer notes for thesis / audit trail..."
                  rows={3}
                  className="w-full rounded bg-[#0B0F14] border border-slate-800 p-2 text-xs text-slate-100"
                />
                <button
                  onClick={exportMarkdownReport}
                  className="w-full py-1.5 rounded bg-slate-800 hover:bg-slate-700 text-xs font-medium"
                >
                  Generate Markdown Report
                </button>
                {reportMd && (
                  <pre className="max-h-48 overflow-auto rounded bg-[#0B0F14] border border-slate-800 p-2.5 text-[11px] font-mono text-slate-300 whitespace-pre-wrap">
                    {reportMd}
                  </pre>
                )}
              </div>
            </aside>
          </div>
        )}

        {tab === "signals" && (
          <div className="bg-[#121821] border border-slate-800 rounded-xl p-5 space-y-4">
            <div className="flex flex-wrap items-center gap-4 text-xs">
              <label className="flex items-center gap-2">
                HR: {hrBpm} BPM
                <input
                  type="range"
                  min="30"
                  max="180"
                  value={hrBpm}
                  onChange={(e) => setHrBpm(Number(e.target.value))}
                />
              </label>
              <label className="flex items-center gap-2">
                Noise: {noiseAmp.toFixed(2)}
                <input
                  type="range"
                  min="0"
                  max="1"
                  step="0.05"
                  value={noiseAmp}
                  onChange={(e) => setNoiseAmp(Number(e.target.value))}
                />
              </label>
              <label className="flex items-center gap-2">
                Low-pass: {cutoffHz} Hz
                <input
                  type="range"
                  min="5"
                  max="60"
                  value={cutoffHz}
                  onChange={(e) => setCutoffHz(Number(e.target.value))}
                />
              </label>
              <button
                onClick={runSignalQc}
                className="px-3.5 py-1.5 rounded bg-cyan-500 text-slate-950 font-medium"
              >
                Analyze Signal
              </button>
            </div>
            {sigData && (
              <div className="grid grid-cols-1 md:grid-cols-3 gap-3 text-sm">
                <div className="p-3 rounded bg-[#0B0F14] border border-slate-800">
                  <div className="text-xs text-slate-400">Estimated HR</div>
                  <div className="text-lg font-semibold text-cyan-300">
                    {sigData.estimated_bpm} BPM
                  </div>
                </div>
                <div className="p-3 rounded bg-[#0B0F14] border border-slate-800">
                  <div className="text-xs text-slate-400">Alarm State</div>
                  <div className="text-lg font-semibold">{sigData.alarm_status}</div>
                </div>
                <div className="p-3 rounded bg-[#0B0F14] border border-slate-800">
                  <div className="text-xs text-slate-400">Summary</div>
                  <div className="text-xs text-slate-300 mt-1">{sigData.alarm_message}</div>
                </div>
              </div>
            )}
          </div>
        )}

        {tab === "models" && (
          <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
            {models.map((m) => (
              <div
                key={m.model_id}
                className="bg-[#121821] border border-slate-800 rounded-xl p-5 flex flex-col gap-3"
              >
                <div className="flex items-center justify-between">
                  <span className="text-xs text-cyan-300 font-mono">{m.modality}</span>
                  <span
                    className={`text-[11px] px-2 py-0.5 rounded ${
                      m.weights_present
                        ? "bg-emerald-500/15 text-emerald-300"
                        : "bg-amber-500/15 text-amber-300"
                    }`}
                  >
                    {m.weights_present ? "weights loaded" : "missing weights"}
                  </span>
                </div>
                <div>
                  <h3 className="font-semibold text-base">{m.name}</h3>
                  <p className="text-xs text-slate-400">{m.dataset}</p>
                </div>
                <p className="text-xs text-slate-300">{m.intended_use}</p>
                <div className="flex flex-wrap gap-2">
                  {Object.entries(m.metrics).map(([k, v]) => (
                    <span
                      key={k}
                      className="text-xs px-2 py-0.5 rounded bg-slate-800 text-slate-200 font-mono"
                    >
                      {k}: {v}
                    </span>
                  ))}
                </div>
                <ul className="text-xs text-slate-400 list-disc pl-4 space-y-1">
                  {m.limitations.map((lim) => (
                    <li key={lim}>{lim}</li>
                  ))}
                </ul>
                <p className="text-[11px] text-slate-500 border-t border-slate-800 pt-2">
                  {m.disclaimer}
                </p>
              </div>
            ))}
          </div>
        )}
      </main>
      <TutorialDrawer open={tutorialOpen} onClose={() => setTutorialOpen(false)} />
    </div>
  );
}

