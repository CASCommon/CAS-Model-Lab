import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useState } from "react";
import { CppRuntimeNotice, MissingEngines } from "../components/EngineInstall";
import { ModelChoices } from "../components/ModelChoices";
import { Button, ErrorNotice, Notice, PageHead, Segmented, Select } from "../components/ui";
import { get, post } from "../lib/api";
import { missingEngines } from "../lib/engines";
import { joinNames, tokens } from "../lib/format";
import { goLive, useLive } from "../lib/live";
import { useRemembered } from "../lib/remember";
import { marginOf, sizesOf } from "../lib/sizes";
import type { Model, OfferedPack, Status } from "../lib/types";

const CONTEXTS = [2048, 4096, 8192, 16384, 32768];

export function BenchmarkLab({ route }: { route: string[] }) {
  const models = useQuery({ queryKey: ["models"], queryFn: () => get<Model[]>("/api/models") });
  const packs = useQuery({ queryKey: ["packs"], queryFn: () => get<OfferedPack[]>("/api/packs") });
  const status = useQuery({ queryKey: ["status"], queryFn: () => get<Status>("/api/status") });
  const queries = useQueryClient();
  const busy = useLive((s) => s.live !== null);
  const [chosen, setChosen] = useState<string[]>(route[1] ? [route[1]] : []);
  const [packId, setPackId] = useRemembered<string | null>("lab.pack", null);
  const [perCategory, setPerCategory] = useState<number | null | undefined>(undefined);
  const [context, setContext] = useState(4096);
  const pack = packs.data?.find((p) => p.sha256 === packId) ?? packs.data?.[0];
  const sizes = pack ? sizesOf(pack) : [];
  // Without a choice, a large benchmark starts with a sample that is done in a reasonable time.
  const size =
    sizes.find((s) => s.perCategory === perCategory) ?? (pack && pack.items > 500 ? sizes[1] : undefined) ?? sizes.at(-1);
  const needed = pack?.context_needed ?? 0;
  const longEnough = CONTEXTS.filter((n) => n >= needed);
  const used = context >= needed ? context : (longEnough[0] ?? CONTEXTS.at(-1)!);
  const start = useMutation({
    mutationFn: () =>
      post<{ id: string }>("/api/runs", {
        pack_sha256: pack!.sha256,
        model_ids: chosen,
        context: used,
        per_category: size!.perCategory,
      }),
    onSuccess: () => goLive(queries),
  });
  if (!models.data || !pack || !size) return <ErrorNotice error={models.error ?? packs.error} />;

  const picked = chosen.map((id) => models.data.find((m) => m.id === id)).filter((m): m is Model => !!m);
  const mixed = new Set(picked.map((m) => m.variant)).size > 1;
  const precision = new Set(picked.map((m) => m.quantization)).size > 1;
  const missing = missingEngines(picked, status.data).length > 0;
  const tooBig = picked.filter((m) => m.fit?.verdict === "too_big");
  const tooShort = picked.filter((m) => m.context_length !== null && m.context_length < needed);

  return (
    <>
      <PageHead title="Benchmark Lab">
        Every model gets the same questions, in the same order, with the same settings. Models run one after the other, so
        they don’t have to fit in memory together.
      </PageHead>
      <div className="lab">
        <section className="panel">
          <h2>Models</h2>
          <ModelChoices models={models.data} chosen={chosen} onChange={setChosen} />
        </section>

        <section className="panel">
          <h2>Benchmark</h2>
          <div className="packs" role="radiogroup" aria-label="Benchmark">
            {packs.data!.map((p) => (
              <label key={p.sha256} className="pack">
                <input
                  type="radio"
                  name="pack"
                  checked={p.sha256 === pack.sha256}
                  onChange={() => {
                    setPackId(p.sha256);
                    setPerCategory(undefined);
                  }}
                />
                <span>
                  <strong>
                    {p.name}
                    {packs.data!.some((o) => o !== p && o.name === p.name) && ` ${p.version}`}
                  </strong>
                  <span>{p.description || "Your own benchmark."}</span>
                </span>
                <span className="pack-size">{tokens(p.items)}</span>
              </label>
            ))}
          </div>
          <div className="lab-options">
            <Segmented
              label="Number of questions"
              value={String(size.perCategory)}
              onChange={(value) => setPerCategory(value === "null" ? null : Number(value))}
              options={sizes.map((s) => ({
                value: String(s.perCategory),
                label: s.perCategory === null ? `All ${tokens(s.questions)}` : tokens(s.questions),
              }))}
            />
            <label className="inline-label">
              Context
              <Select value={used} onChange={(e) => setContext(Number(e.target.value))}>
                {CONTEXTS.map((n) => (
                  <option key={n} value={n} disabled={n < needed && longEnough.length > 0}>
                    {tokens(n)} tokens
                  </option>
                ))}
              </Select>
            </label>
          </div>
          <p className="field-hint">
            {size.perCategory !== null && pack.categories.length > 1 && `${size.perCategory} from each of ${pack.categories.length} categories. `}
            A score from {tokens(size.questions)} questions is accurate to about {marginOf(size.questions)} percentage points.
            {size.perCategory !== null && " A larger run later includes the same questions."}
          </p>
          <p className="field-hint">
            Version {pack.version}, {pack.license === "not stated" ? "license not stated" : `license ${pack.license}`}, fingerprint{" "}
            <code>{pack.sha256.slice(0, 12)}</code>
            {pack.source && `. Questions from ${pack.source.name}, fetched from ${new URL(pack.source.url).host}`}.
          </p>
        </section>
      </div>

      {picked.length > 0 && status.data && <CppRuntimeNotice hardware={status.data.hardware} />}
      <MissingEngines models={picked} status={status.data} />
      {mixed && (
        <Notice tone="warning">
          You chose both base and instruction-tuned models. They are built for different jobs, so judge each kind on its own.
        </Notice>
      )}
      {precision && (
        <Notice>
          These files have different precision. For a fair comparison, use the same one for every model, for example all
          Q4_K_M or all BF16.
        </Notice>
      )}
      {tooBig.length > 0 && (
        <Notice tone="warning">
          {joinNames(tooBig.map((m) => m.name))} will probably not fit on this computer. The run continues with the other
          models if one fails to load.
        </Notice>
      )}
      {tooShort.length > 0 && (
        <Notice tone="warning">
          Some questions are too long for {joinNames(tooShort.map((m) => m.name))}. They will count as unanswered.
        </Notice>
      )}
      <ErrorNotice error={start.error} />
      <div className="lab-start">
        <Button kind="primary" disabled={picked.length === 0 || missing || start.isPending} onClick={() => start.mutate()}>
          {busy ? "Add to the queue" : "Start benchmark"}
        </Button>
        <span>
          {picked.length === 0
            ? "Choose at least one model."
            : missing
              ? "Install what is missing first, or leave those models out."
              : `${tokens(size.questions)} questions for ${joinNames(picked.map((m) => m.name))}, ${tokens(size.questions * picked.length)} answers in total.`}
        </span>
      </div>
    </>
  );
}
