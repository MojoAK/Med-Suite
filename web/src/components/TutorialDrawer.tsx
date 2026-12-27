"use client";

import React, { useState } from "react";

interface TutorialStep {
  id: string;
  title: string;
  badge: string;
  summary: string;
  checklist: string[];
  command?: string;
  commandLabel?: string;
}

const STEPS: TutorialStep[] = [
  {
    id: "boot",
    title: "1. Start Backend & Frontend",
    badge: "Ports 8000 & 3000",
    summary:
      "Keep FastAPI (uvicorn) running with .venv313 in one terminal and Next.js in a second terminal so the header stays on API: connected.",
    checklist: [
      "Confirm uvicorn is bound to 127.0.0.1:8000 with --reload.",
      "Confirm npm run dev reports Ready on http://localhost:3000.",
      "Refresh the browser if switching modalities leaves stale UI state.",
    ],
    commandLabel: "PowerShell — Backend (.venv313)",
    command: `Set-Location "C:\\Users\\jodin\\OneDrive\\Desktop\\Med-Suite"
..\\.venv313\\Scripts\\Activate.ps1
uvicorn api.main:app --reload --port 8000`,
  },
  {
    id: "run",
    title: "2. Run Synthetic ECG & Image Checks",
    badge: "Inference",
    summary:
      "Test the synthetic ECG generator with no file selected first, then run an MRI, Pathology, or Retina upload to verify SHA-256 provenance.",
    checklist: [
      "Click Run ECG with the file input empty (uses_upload: false).",
      "Select a sample PNG/image for MRI or Pathology and run inference.",
      "Watch for modality warnings or low-confidence flags before trusting output.",
    ],
    commandLabel: "PowerShell — Tail Audit Log",
    command: `Get-Content -Tail 5 "C:\\Users\\jodin\\OneDrive\\Desktop\\Med-Suite\\logs\\inference_audit.jsonl"`,
  },
  {
    id: "audit",
    title: "3. Inspect Privacy-Safe Audit Entries",
    badge: "SHA-256",
    summary:
      "Every run appends metadata and an input SHA-256 digest to logs/inference_audit.jsonl without persisting raw medical files.",
    checklist: [
      "Verify ts_utc, modality, model_id, input_sha256, and warnings exist.",
      "Confirm raw upload bytes are never written to disk or tracked in Git.",
    ],
  },
  {
    id: "contracts",
    title: "4. Run Contract Tests in .venv313",
    badge: "pytest",
    summary:
      "Always invoke pytest via .venv313\\Scripts\\python.exe so you don't accidentally hit a global Python install missing fastapi.",
    checklist: [
      "Verify /api/health, /api/studies, /api/models, /api/signal/analyze, and /api/report/markdown.",
      "Keep logs/inference_audit.jsonl out of git add.",
    ],
    commandLabel: "PowerShell — Contract Suite",
    command: `.\\.venv313\\Scripts\\python.exe -m pytest tests\\test_api_v2.py`,
  },
  {
    id: "governance",
    title: "5. Governance & v3 Labs Boundary",
    badge: "Scope",
    summary:
      "Keep MODEL_CARDS.md metrics honest (replace placeholder targets with measured runs) and isolate experimental detectors under labs/.",
    checklist: [
      "Treat Med-Suite v2 as a research and educational prototype—not clinical care.",
      "Tag any v3 forensic or contradiction detector as unvalidated until benchmarked.",
    ],
  },
];

export interface TutorialDrawerProps {
  open: boolean;
  onClose: () => void;
}

export default function TutorialDrawer({ open, onClose }: TutorialDrawerProps) {
  const [activeIndex, setActiveIndex] = useState(0);
  const [copiedId, setCopiedId] = useState<string | null>(null);

  if (!open) return null;

  const step = STEPS[activeIndex];

  const handleCopy = async (id: string, text: string) => {
    try {
      await navigator.clipboard.writeText(text);
      setCopiedId(id);
      window.setTimeout(() => setCopiedId((prev) => (prev === id ? null : prev)), 1600);
    } catch {
      setCopiedId(null);
    }
  };

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-slate-950/80 p-4 backdrop-blur-sm"
      role="dialog"
      aria-modal="true"
      aria-labelledby="medsuite-tutorial-title"
    >
      <div className="flex max-h-[88vh] w-full max-w-4xl flex-col overflow-hidden rounded-2xl border border-slate-800 bg-slate-900 text-slate-100 shadow-2xl">
        <div className="flex items-center justify-between border-b border-slate-800 px-6 py-4">
          <div>
            <div className="flex items-center gap-2">
              <h2 id="medsuite-tutorial-title" className="text-lg font-semibold tracking-tight">
                Med-Suite v2 Interactive Walkthrough
              </h2>
              <span className="rounded-full border border-amber-500/40 bg-amber-500/10 px-2.5 py-0.5 text-xs font-medium text-amber-300">
                Research / Educational Only
              </span>
            </div>
            <p className="mt-0.5 text-xs text-slate-400">
              Quick in-app guide covering servers, inference checks, SHA-256 audit logs, and contract tests.
            </p>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="rounded-lg border border-slate-700 bg-slate-800 px-3 py-1.5 text-xs font-medium text-slate-200 transition hover:bg-slate-700"
          >
            Close
          </button>
        </div>

        <div className="grid min-h-0 flex-1 grid-cols-1 md:grid-cols-[240px_1fr]">
          <nav className="flex gap-1.5 overflow-x-auto border-b border-slate-800 bg-slate-950/50 p-3 md:flex-col md:overflow-y-auto md:border-b-0 md:border-r">
            {STEPS.map((item, idx) => {
              const active = idx === activeIndex;
              return (
                <button
                  key={item.id}
                  type="button"
                  onClick={() => setActiveIndex(idx)}
                  className={`flex shrink-0 items-center justify-between rounded-xl px-3 py-2.5 text-left text-xs transition md:shrink ${
                    active
                      ? "border border-cyan-500/40 bg-cyan-500/15 text-cyan-200"
                      : "border border-transparent text-slate-400 hover:bg-slate-800/70 hover:text-slate-200"
                  }`}
                >
                  <span className="font-medium">{item.title}</span>
                  <span className="ml-2 rounded bg-slate-800 px-1.5 py-0.5 text-[10px] text-slate-300">
                    {item.badge}
                  </span>
                </button>
              );
            })}
          </nav>

          <div className="flex flex-col justify-between overflow-y-auto p-6">
            <div className="space-y-4">
              <div className="flex items-center justify-between">
                <h3 className="text-base font-semibold text-white">{step.title}</h3>
                <span className="text-xs text-slate-400">
                  Step {activeIndex + 1} of {STEPS.length}
                </span>
              </div>

              <p className="text-sm leading-relaxed text-slate-300">{step.summary}</p>

              <ul className="space-y-2 rounded-xl border border-slate-800 bg-slate-950/60 p-4 text-sm text-slate-200">
                {step.checklist.map((point) => (
                  <li key={point} className="flex items-start gap-2.5">
                    <span className="mt-1.5 h-1.5 w-1.5 shrink-0 rounded-full bg-cyan-400" />
                    <span>{point}</span>
                  </li>
                ))}
              </ul>

              {step.command && (
                <div className="overflow-hidden rounded-xl border border-slate-800 bg-slate-950">
                  <div className="flex items-center justify-between border-b border-slate-800 px-3.5 py-2">
                    <span className="text-xs font-medium text-slate-400">
                      {step.commandLabel ?? "Command"}
                    </span>
                    <button
                      type="button"
                      onClick={() => handleCopy(step.id, step.command!)}
                      className="rounded-md border border-slate-700 bg-slate-800 px-2.5 py-1 text-xs text-slate-200 transition hover:bg-slate-700"
                    >
                      {copiedId === step.id ? "Copied" : "Copy"}
                    </button>
                  </div>
                  <pre className="overflow-x-auto p-3.5 font-mono text-xs leading-relaxed text-emerald-300">
                    <code>{step.command}</code>
                  </pre>
                </div>
              )}
            </div>

            <div className="mt-6 flex items-center justify-between border-t border-slate-800 pt-4">
              <button
                type="button"
                disabled={activeIndex === 0}
                onClick={() => setActiveIndex((i) => Math.max(0, i - 1))}
                className="rounded-lg border border-slate-700 bg-slate-800 px-3.5 py-1.5 text-xs font-medium text-slate-200 transition hover:bg-slate-700 disabled:cursor-not-allowed disabled:opacity-40"
              >
                Previous
              </button>

              <div className="flex items-center gap-2">
                {activeIndex < STEPS.length - 1 ? (
                  <button
                    type="button"
                    onClick={() => setActiveIndex((i) => Math.min(STEPS.length - 1, i + 1))}
                    className="rounded-lg bg-cyan-500 px-4 py-1.5 text-xs font-semibold text-slate-950 transition hover:bg-cyan-400"
                  >
                    Next Step
                  </button>
                ) : (
                  <button
                    type="button"
                    onClick={onClose}
                    className="rounded-lg bg-emerald-400 px-4 py-1.5 text-xs font-semibold text-slate-950 transition hover:bg-emerald-300"
                  >
                    Done
                  </button>
                )}
              </div>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
