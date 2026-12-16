// The window around every page: navigation on the left, status along the bottom.

import type { ReactNode } from "react";
import { memory, tokens } from "../lib/format";
import { currentCard, useLive } from "../lib/live";
import { go, SECTIONS } from "../lib/router";

export function Shell({ active, children }: { active: string; children: ReactNode }) {
  const benchmark = useLive((s) => s.live !== null);
  const comparison = useLive((s) => s.comparison !== null);
  return (
    <div className="shell">
      <nav className="nav" aria-label="Sections">
        <div className="brand">
          <img src="/cas-logo.webp" alt="" width="58" height="38" />
          <span>
            Model Lab
            <small>Common Adaptive Systems</small>
          </span>
        </div>
        <ul>
          {SECTIONS.map(({ path, label }) => (
            <li key={path}>
              <a href={`#/${path}`} aria-current={active === path ? "page" : undefined}>
                {label}
                {((path === "live" && benchmark) || (path === "comparison" && comparison)) && (
                  <span className="nav-live">Running</span>
                )}
              </a>
            </li>
          ))}
        </ul>
      </nav>
      <main className="page" id="page">
        {children}
      </main>
      <StatusBar />
    </div>
  );
}

function StatusBar() {
  const sample = useLive((s) => s.samples.at(-1));
  const gpu = useLive(currentCard);
  const hidden = useLive((s) => s.engine?.hidden ?? false);
  return (
    <footer className="status" aria-label="Status">
      <div className="status-left">
        <Activity />
      </div>
      {hidden ? (
        // The amount of memory in use would give away which model is loaded.
        <div className="status-right">Hardware readings are hidden during a blind comparison</div>
      ) : (
        sample && (
          <div className="status-right">
            {gpu && gpu.utilization !== null && <span>GPU {gpu.utilization}%</span>}
            {gpu && gpu.vram_used !== null && (
              <span>
                VRAM {memory(gpu.vram_used)} of {memory(gpu.vram_total, 0)}
              </span>
            )}
            {gpu && gpu.temperature !== null && <span>{gpu.temperature} °C</span>}
            <span>CPU {Math.round(sample.cpu)}%</span>
            <span>
              RAM {memory(sample.ram_used)} of {memory(sample.ram_total, 0)}
            </span>
          </div>
        )
      )}
    </footer>
  );
}

/** What the engine is doing, with a way to the page that shows it. */
function Activity() {
  const engine = useLive((s) => s.engine);
  const live = useLive((s) => s.live);
  const comparison = useLive((s) => s.comparison);
  const connected = useLive((s) => s.connected);
  if (!connected || !engine) return "Connecting to the evaluation backend";
  if (live) {
    const name = fullName(live.model);
    return (
      <button type="button" onClick={() => go("live")}>
        Benchmark:{" "}
        {live.phase === "loading"
          ? `loading ${name}`
          : `${name}, question ${tokens(Math.min(live.done + 1, live.total))} of ${tokens(live.total)}`}
      </button>
    );
  }
  const name = engine.model ? fullName(engine.model) : engine.loading;
  if (comparison) {
    return (
      <button type="button" onClick={() => go(`comparison/${comparison.id}`)}>
        {comparison.blind || !name
          ? `Comparison: writing answer ${comparison.done + 1}`
          : `Comparison: ${comparison.phase === "loading" ? `loading ${name}` : `${name} is answering`}`}
      </button>
    );
  }
  if (engine.state === "loading") return `Loading ${engine.loading}`;
  if (engine.model) return `${name} ${engine.state === "answering" ? "is answering" : "is loaded"}`;
  return "No model loaded";
}

const fullName = (model: { name: string; quantization: string | null }) => `${model.name} ${model.quantization ?? ""}`.trim();
