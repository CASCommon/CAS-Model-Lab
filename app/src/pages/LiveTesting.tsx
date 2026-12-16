import { useMutation, useQuery } from "@tanstack/react-query";
import { useEffect, useState } from "react";
import { Strips } from "../components/Strips";
import { TimeChart } from "../components/TimeChart";
import { Button, ErrorNotice, Meter, PageHead } from "../components/ui";
import { get, post } from "../lib/api";
import { duration, joinNames, memory, modelTitle, speed, tokens } from "../lib/format";
import { currentCard, useLive } from "../lib/live";
import { go } from "../lib/router";
import type { Live, Run, RunListItem } from "../lib/types";

export function LiveTesting() {
  const live = useLive((s) => s.live);
  const runs = useQuery({ queryKey: ["runs"], queryFn: () => get<RunListItem[]>("/api/runs") });
  const waiting = runs.data?.filter((r) => r.state === "queued") ?? [];
  if (!live) return runs.data ? <Idle runs={runs.data} /> : <ErrorNotice error={runs.error} />;
  return (
    <>
      <Running live={live} key={live.run_id} />
      {waiting.length > 0 && (
        <section className="panel">
          <h2>Waiting in line</h2>
          <ul className="plain-list">
            {waiting.map((run) => (
              <li key={run.id}>
                <a href={`#/history/${run.id}`}>{run.name}</a>
              </li>
            ))}
          </ul>
        </section>
      )}
    </>
  );
}

function Idle({ runs }: { runs: RunListItem[] }) {
  const stopped = runs.find((r) => r.state === "paused" || r.state === "interrupted");
  const starting = runs.some((r) => r.state === "running" || r.state === "queued");
  const last = runs[0];
  if (starting) return <PageHead title="Starting the benchmark" />;
  return (
    <section className="empty">
      <h1>Nothing is running</h1>
      {stopped ? (
        <>
          <p>
            A run with {joinNames(stopped.models.map((m) => modelTitle(m, stopped.models)))} was {stopped.state}. Its answers
            are saved, and it continues with the next question.
          </p>
          <Button kind="primary" onClick={() => go(`history/${stopped.id}`)}>
            Open the {stopped.state} run
          </Button>
        </>
      ) : (
        <>
          <p>When a benchmark runs, this page shows each question, the answer as it is written, and the hardware.</p>
          <Button kind="primary" onClick={() => go("benchmark")}>
            Set up a benchmark
          </Button>
          {last && <Button onClick={() => go(`history/${last.id}`)}>Open the latest run</Button>}
        </>
      )}
    </section>
  );
}

function Running({ live }: { live: Live }) {
  const run = useQuery({ queryKey: ["run", live.run_id], queryFn: () => get<Run>(`/api/runs/${live.run_id}`) });
  const samples = useLive((s) => s.samples);
  const control = useMutation({
    mutationFn: (action: "pause" | "cancel") => post(`/api/runs/${live.run_id}/${action}`),
    onSuccess: (_, action) => action === "pause" && go(`history/${live.run_id}`),
  });
  const clock = useClock();
  const modelCount = run.data?.models.length ?? 1;
  const elapsed = clock - live.started_at;
  const answeredNow = live.done - live.done_before;
  const perQuestion = answeredNow > 0 ? elapsed / answeredNow : null;
  const left = perQuestion === null ? null : perQuestion * (live.total - live.done);
  const name = `${live.model.name} ${live.model.quantization ?? ""}`.trim();
  const gpu = useLive(currentCard);
  const card = useLive((s) => s.card);

  return (
    <>
      <PageHead
        title={live.phase === "loading" ? `Loading ${name}` : `Testing ${name}`}
        actions={
          <>
            <Button disabled={control.isPending} onClick={() => control.mutate("pause")}>
              Pause
            </Button>
            <Button kind="danger" disabled={control.isPending} onClick={() => control.mutate("cancel")}>
              Cancel
            </Button>
          </>
        }
      >
        Model {live.position + 1} of {modelCount}. {tokens(live.done)} of {tokens(live.total)} questions answered,{" "}
        {tokens(live.total - live.done)} to go.
      </PageHead>
      <ErrorNotice error={control.error ?? run.error} />
      <Meter value={live.done / live.total} label="Questions answered" />

      {run.data && (
        <section className="panel">
          <Strips
            run={run.data}
            now={live.item && live.phase === "answering" ? { modelId: live.run_model_id, index: live.item.index } : null}
          />
        </section>
      )}

      <div className="live">
        <section className="panel live-answer" aria-live="off">
          {live.phase === "answering" && live.item ? (
            <>
              <h2>{live.item.category}</h2>
              <pre className="question">{live.item.text}</pre>
              <pre className="output">
                {live.output.trimStart()}
                <span className="caret" />
              </pre>
            </>
          ) : (
            <>
              <h2>{live.phase === "loading" ? "Loading the model" : "Warming up"}</h2>
              <p>
                {live.phase === "loading"
                  ? "Reading the weights into memory. Large models on a network drive can take a few minutes."
                  : "One short practice answer that isn’t counted, so the first question is timed fairly."}
              </p>
            </>
          )}
          <dl className="live-numbers">
            <div>
              <dt>Elapsed for this model</dt>
              <dd>{duration(elapsed)}</dd>
            </div>
            <div>
              <dt>Left for this model</dt>
              <dd>{left === null ? "working it out" : `about ${duration(left)}`}</dd>
            </div>
            <div>
              <dt>Speed, last answer</dt>
              <dd>{speed(live.speed)}</dd>
            </div>
          </dl>
        </section>
        <section className="panel live-charts" aria-label="Hardware">
          {gpu && gpu.vram_total !== null ? (
            <>
              <TimeChart
                title="GPU load"
                max={100}
                format={(v) => `${Math.round(v)}%`}
                points={samples.map((s) => ({ time: s.time, value: s.gpus[card]?.utilization ?? null }))}
              />
              <TimeChart
                title="VRAM"
                max={gpu.vram_total}
                format={(v) => memory(v)}
                points={samples.map((s) => ({ time: s.time, value: s.gpus[card]?.vram_used ?? null }))}
              />
            </>
          ) : (
            <>
              <TimeChart
                title="Processor load"
                max={100}
                format={(v) => `${Math.round(v)}%`}
                points={samples.map((s) => ({ time: s.time, value: s.cpu }))}
              />
              <TimeChart
                title="Memory in use"
                max={samples.at(-1)?.ram_total ?? 1}
                format={(v) => memory(v)}
                points={samples.map((s) => ({ time: s.time, value: s.ram_used }))}
              />
            </>
          )}
        </section>
      </div>
    </>
  );
}

function useClock(): number {
  const [now, setNow] = useState(Date.now() / 1000);
  useEffect(() => {
    const timer = setInterval(() => setNow(Date.now() / 1000), 1000);
    return () => clearInterval(timer);
  }, []);
  return now;
}
