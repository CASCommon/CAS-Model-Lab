import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { TimeChart } from "../components/TimeChart";
import { Button, ErrorNotice, Facts, Notice, PageHead } from "../components/ui";
import { get, post } from "../lib/api";
import { memory } from "../lib/format";
import { useLive } from "../lib/live";
import type { Sample, Status } from "../lib/types";

export function HardwarePage() {
  const queries = useQueryClient();
  const status = useQuery({ queryKey: ["status"], queryFn: () => get<Status>("/api/status") });
  const samples = useLive((s) => s.samples);
  const refresh = useMutation({
    mutationFn: () => post("/api/hardware/refresh"),
    onSuccess: () => queries.invalidateQueries({ queryKey: ["status"] }),
  });
  if (!status.data) return <ErrorNotice error={status.error} />;
  const { hardware } = status.data;
  const last = samples.at(-1);
  const series = (pick: (s: Sample) => number | null | undefined) =>
    samples.map((s) => ({ time: s.time, value: pick(s) ?? null }));
  const percent = (v: number) => `${Math.round(v)}%`;

  return (
    <>
      <PageHead
        title="Hardware Monitor"
        actions={
          <Button disabled={refresh.isPending} onClick={() => refresh.mutate()}>
            Detect again
          </Button>
        }
      >
        {hardware.advice.headline}
      </PageHead>
      {hardware.advice.notes.map((note) => (
        <Notice key={note}>{note}</Notice>
      ))}
      <ErrorNotice error={refresh.error} />

      {hardware.gpus
        .filter((gpu) => gpu.usable)
        .map((gpu) => {
          const now = last?.gpus[gpu.index];
          return (
            <section key={gpu.index} className="panel">
              <h2>{gpu.name}</h2>
              <div className="charts">
                <TimeChart title="Load" max={100} format={percent} points={series((s) => s.gpus[gpu.index]?.utilization)} />
                <TimeChart
                  title="VRAM in use"
                  max={gpu.vram_total}
                  format={(v) => memory(v)}
                  points={series((s) => s.gpus[gpu.index]?.vram_used)}
                />
                <TimeChart
                  title="Temperature"
                  max={100}
                  format={(v) => `${Math.round(v)} °C`}
                  points={series((s) => s.gpus[gpu.index]?.temperature)}
                />
                <TimeChart
                  title="Power"
                  max={now?.power_limit_w ?? 600}
                  format={(v) => `${Math.round(v)} W`}
                  points={series((s) => s.gpus[gpu.index]?.power_w)}
                />
              </div>
            </section>
          );
        })}

      <section className="panel">
        <h2>{hardware.cpu.name}</h2>
        <div className="charts">
          <TimeChart title="Load" max={100} format={percent} points={series((s) => s.cpu)} />
          <TimeChart title="Memory in use" max={hardware.ram_total} format={(v) => memory(v)} points={series((s) => s.ram_used)} />
        </div>
      </section>

      <section className="panel">
        <h2>Details</h2>
        <Facts
          rows={[
            ...hardware.gpus.map((gpu): [string, string] => [
              gpu.name,
              [
                memory(gpu.vram_total, 0),
                gpu.generation,
                gpu.driver && `driver ${gpu.driver}`,
                gpu.cuda_driver && `supports CUDA ${gpu.cuda_driver}`,
                !gpu.usable && "no live readings for this card",
              ]
                .filter(Boolean)
                .join(", "),
            ]),
            ["Processor", `${hardware.cpu.cores} cores, ${hardware.cpu.threads} threads`],
            ["Memory", memory(hardware.ram_total, 0)],
            ["System", hardware.os],
            ["llama.cpp", status.data.runtime.version ?? "Not installed"],
            ["PyTorch", hardware.packages.torch ?? "Not installed"],
            ["Transformers", hardware.packages.transformers ?? "Not installed"],
          ]}
        />
      </section>
    </>
  );
}
