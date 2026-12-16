import { useQuery } from "@tanstack/react-query";
import { CppRuntimeNotice, EngineInstall } from "../components/EngineInstall";
import { Strips } from "../components/Strips";
import { Button, ErrorNotice, Facts, Notice, PageHead } from "../components/ui";
import { get } from "../lib/api";
import { memory, when } from "../lib/format";
import { useLive } from "../lib/live";
import { go } from "../lib/router";
import type { Hardware, Model, Run, RunListItem, Status } from "../lib/types";

export function Overview() {
  const status = useQuery({ queryKey: ["status"], queryFn: () => get<Status>("/api/status") });
  const models = useQuery({ queryKey: ["models"], queryFn: () => get<Model[]>("/api/models") });
  const runs = useQuery({ queryKey: ["runs"], queryFn: () => get<RunListItem[]>("/api/runs") });
  const finished = runs.data?.find((r) => r.state === "done");
  const latest = useQuery({
    queryKey: ["run", finished?.id],
    queryFn: () => get<Run>(`/api/runs/${finished!.id}`),
    enabled: !!finished,
  });
  if (!status.data || !models.data || !runs.data) {
    return <ErrorNotice error={status.error ?? models.error ?? runs.error} />;
  }

  return (
    <>
      <PageHead
        title={latest.data ? latest.data.headline : "Set up your first comparison"}
        actions={
          finished && (
            <>
              <Button onClick={() => go(`history/${finished.id}`)}>Open this run</Button>
              <Button kind="primary" onClick={() => go("benchmark")}>
                New benchmark
              </Button>
            </>
          )
        }
      >
        {latest.data
          ? latest.data.detail
          : "Three steps take you from here to two models tested on the same questions."}
      </PageHead>

      <CppRuntimeNotice hardware={status.data.hardware} />

      {latest.data ? (
        <section className="panel">
          <Strips run={latest.data} onPick={(index) => go(`history/${latest.data.id}/${index + 1}`)} />
          <p className="panel-foot">
            {latest.data.pack.name} {latest.data.pack.version}, {when(latest.data.created_at)}
          </p>
        </section>
      ) : (
        <FirstSteps status={status.data} modelCount={models.data.length} />
      )}

      <ThisComputer hardware={status.data.hardware} />
    </>
  );
}

function FirstSteps({ status, modelCount }: { status: Status; modelCount: number }) {
  const running = useLive((s) => s.live !== null);
  const steps = [
    {
      title: "Install llama.cpp",
      done: status.runtime.installed,
      body: status.runtime.installed ? (
        <p>Version {status.runtime.version} is ready. It runs GGUF models.</p>
      ) : (
        <EngineInstall engine="llama.cpp" status={status} />
      ),
    },
    {
      title: "Add two models",
      done: modelCount >= 2,
      body: (
        <>
          <p>
            {modelCount === 0
              ? "Download them from Hugging Face, or add files you already have. Model Lab reads your files where they are and never copies them."
              : `You have added ${modelCount} ${modelCount === 1 ? "model" : "models"}.`}
          </p>
          <Button kind={modelCount < 2 ? "primary" : "plain"} onClick={() => go(modelCount ? "models" : "models/add")}>
            {modelCount ? "Open the model library" : "Add a model"}
          </Button>
        </>
      ),
    },
    {
      title: "Run the CAS Core Check on both",
      done: false,
      body: (
        <>
          <p>Sixty short questions with one checkable answer each. Both models get exactly the same ones.</p>
          <Button
            kind={modelCount >= 2 ? "primary" : "plain"}
            disabled={modelCount === 0}
            onClick={() => go(running ? "live" : "benchmark")}
          >
            {running ? "Watch the running benchmark" : "Set up the benchmark"}
          </Button>
        </>
      ),
    },
  ];
  return (
    <ol className="steps">
      {steps.map((step) => (
        <li key={step.title} className={step.done ? "step-done" : undefined}>
          <h2>
            {step.title}
            {step.done && <span className="tag tag-good">Done</span>}
          </h2>
          {step.body}
        </li>
      ))}
    </ol>
  );
}

function ThisComputer({ hardware }: { hardware: Hardware }) {
  return (
    <section className="panel">
      <h2>This computer</h2>
      <p className="lead">{hardware.advice.headline}</p>
      {hardware.advice.notes.map((note) => (
        <Notice key={note}>{note}</Notice>
      ))}
      <Facts
        rows={[
          ...hardware.gpus.map((gpu): [string, string] => [
            "Graphics card",
            [
              `${gpu.name}, ${memory(gpu.vram_total, 0)}`,
              gpu.driver && `driver ${gpu.driver}`,
              gpu.cuda_driver && `CUDA ${gpu.cuda_driver}`,
            ]
              .filter(Boolean)
              .join(", "),
          ]),
          ["Processor", `${hardware.cpu.name}, ${hardware.cpu.cores} cores`],
          ["Memory", memory(hardware.ram_total, 0)],
          ["System", hardware.os],
          ["PyTorch", hardware.packages.torch ?? "Not installed. Only original Hugging Face weights need it, and Settings can install it."],
        ]}
      />
    </section>
  );
}
