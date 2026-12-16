import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Fragment, useState, type CSSProperties } from "react";
import { Exports } from "../components/Exports";
import { modelColor, Strips } from "../components/Strips";
import { Button, Confirm, ErrorNotice, Facts, Notice, PageHead } from "../components/ui";
import { get, post, remove } from "../lib/api";
import {
  deviceName,
  joinNames,
  memory,
  milliseconds,
  parameters,
  percent,
  pValue,
  speed,
  tokens,
  variantLabel,
  when,
} from "../lib/format";
import { goLive } from "../lib/live";
import { nextTelling } from "../lib/marks";
import { go } from "../lib/router";
import type { QuestionDetail, Run, RunModel, Score } from "../lib/types";
import { StateTag } from "./History";

const MANY_CATEGORIES = 12;

export function RunPage({ runId, question }: { runId: string; question?: string }) {
  const queries = useQueryClient();
  const run = useQuery({ queryKey: ["run", runId], queryFn: () => get<Run>(`/api/runs/${runId}`) });
  const [deleting, setDeleting] = useState(false);
  const control = useMutation({
    mutationFn: (action: "resume" | "pause" | "cancel") => post(`/api/runs/${runId}/${action}`),
    onSuccess: async (_, action) => {
      await queries.invalidateQueries({ queryKey: ["run", runId] });
      if (action === "resume") await goLive(queries);
    },
  });
  const destroy = useMutation({
    mutationFn: () => remove(`/api/runs/${runId}`),
    onSuccess: async () => {
      go("history");
      await queries.invalidateQueries({ queryKey: ["runs"] });
    },
  });
  if (!run.data) return <ErrorNotice error={run.error} />;

  const data = run.data;
  const selected = question === undefined ? null : Number(question) - 1;
  const unanswered = data.models.some((m) => !m.complete);
  const answered = data.models.some((m) => m.score.total > 0);
  const active = data.state === "running" || data.state === "queued";
  const resumable = !active && unanswered;
  const remarks = [...data.differences, ...engineNotes(data)];
  const select = (index: number | null) => go(`history/${runId}${index === null ? "" : `/${index + 1}`}`);

  return (
    <>
      <PageHead
        title={data.headline}
        actions={
          <>
            {data.state === "running" && <Button onClick={() => go("live")}>Watch live</Button>}
            {resumable && (
              <Button kind="primary" disabled={control.isPending} onClick={() => control.mutate("resume")}>
                {data.state === "done" || data.state === "failed" ? "Retry what failed" : "Continue"}
              </Button>
            )}
            {answered && !resumable && <Button onClick={() => go(`reports/${runId}`)}>Create a report</Button>}
          </>
        }
      >
        {data.detail}
      </PageHead>
      <ErrorNotice error={control.error ?? (data.error ? new Error(data.error) : null)} />
      {data.models
        .filter((m) => m.error)
        .map((m) => (
          <Notice key={m.id} tone="error">
            {m.title}: {m.error}
          </Notice>
        ))}

      <section className="panel">
        <Strips
          run={data}
          selected={selected}
          onPick={answered ? (index) => select(index === selected ? null : index) : undefined}
        />
        {selected !== null && <Answers run={data} index={selected} onSelect={select} />}
      </section>

      {remarks.length > 0 && (
        <section className="notes">
          <h2>Keep in mind{data.models.length > 1 && " when comparing"}</h2>
          <ul>
            {remarks.map((line) => (
              <li key={line}>{line}</li>
            ))}
          </ul>
        </section>
      )}

      {answered && (
        <>
          <section className="panel">
            <h2>Correct answers</h2>
            <ScoreTable run={data} />
            <Pairs run={data} />
          </section>

          <section className="panel">
            <h2>Speed and memory</h2>
            <SpeedTable run={data} />
          </section>
        </>
      )}

      <section className="panel">
        <h2>How this run was made</h2>
        <Facts
          rows={[
            ["State", <StateTag state={data.state} />],
            ["Started", data.started_at ? when(data.started_at) : "not yet"],
            [
              "Questions",
              `${data.pack.name} ${data.pack.version}, ${tokens(data.questions.count)} of ${tokens(data.pack.items)}, fingerprint ${data.pack.sha256.slice(0, 12)}`,
            ],
            [
              "Settings",
              `plain-text prompts, most likely answer (temperature 0), ${tokens(data.settings.context)} tokens of context`,
            ],
            [
              "Hardware",
              data.hardware &&
                [...data.hardware.gpus.map((g) => g.name), data.hardware.cpu.name, `${memory(data.hardware.ram_total, 0)} RAM`, data.hardware.os].join(", "),
            ],
            ["Model Lab", data.app_version],
            ...data.models.map((m): [string, string] => [
              m.title,
              [
                m.model.repo_id ?? "local files",
                m.model.revision && `revision ${m.model.revision.slice(0, 12)}`,
                m.engine && `${m.engine.engine} ${m.engine.version ?? ""} ${deviceName(m.engine.settings.device)}`.replace("  ", " "),
              ]
                .filter(Boolean)
                .join(", "),
            ]),
          ]}
        />
        {answered && <Exports run={data} formats={["json", "csv"]} />}
        {!active && (
          <Button kind="danger" onClick={() => setDeleting(true)}>
            Delete this run
          </Button>
        )}
      </section>
      {deleting && (
        <Confirm
          title="Delete this run?"
          action="Delete run"
          busy={destroy.isPending}
          onConfirm={() => destroy.mutate()}
          onClose={() => setDeleting(false)}
        >
          <p>All of its answers and measurements are deleted from this computer. This can’t be undone.</p>
          <ErrorNotice error={destroy.error} />
        </Confirm>
      )}
    </>
  );
}

/** What the engines reported, with the models that each remark applies to. */
function engineNotes(run: Run): string[] {
  const owners = new Map<string, string[]>();
  for (const { engine, title } of run.models) {
    for (const note of engine?.notes ?? []) owners.set(note, [...(owners.get(note) ?? []), title]);
  }
  return [...owners].map(([note, models]) => (run.models.length > 1 ? `${joinNames(models)}: ${note}` : note));
}

// -- one question ---------------------------------------------------------------------------------------

function Answers({ run, index, onSelect }: { run: Run; index: number; onSelect: (index: number) => void }) {
  const [whole, setWhole] = useState(false);
  const detail = useQuery({
    queryKey: ["run", run.id, "question", index],
    queryFn: () => get<QuestionDetail>(`/api/runs/${run.id}/questions/${index}`),
    placeholderData: (previous) => previous, // keeps the page in place while the next question loads
  });
  const { count } = run.questions;
  const telling = nextTelling(run.models.map((m) => m.marks), index);
  if (detail.isError) return <ErrorNotice error={detail.error} />;
  if (!detail.data) return <div className="answers" />;
  const { category, text, prompt, expected, answers } = detail.data;
  return (
    <div className="answers">
      <div className="answers-head">
        <h2>
          Question {tokens(index + 1)} of {tokens(count)}
          <span>{category}</span>
        </h2>
        <Button disabled={index === 0} onClick={() => onSelect(index - 1)}>
          Previous
        </Button>
        <Button disabled={index === count - 1} onClick={() => onSelect(index + 1)}>
          Next
        </Button>
        <Button disabled={telling === null || telling === index} onClick={() => telling !== null && onSelect(telling)}>
          {run.models.length > 1 ? "Next disagreement" : "Next wrong answer"}
        </Button>
      </div>
      <div className="answers-question">
        <pre className="question">{whole ? prompt : text}</pre>
        <p>
          Expected: <strong>{expected}</strong>
          <button type="button" className="link" onClick={() => setWhole(!whole)}>
            {whole ? "Show only the question" : "Show the exact prompt"}
          </button>
        </p>
      </div>
      <div className="answers-grid" style={{ "--columns": Math.min(run.models.length, 4) } as CSSProperties}>
        {answers.map((answer, i) => (
          <article key={answer.run_model_id} style={{ "--model": modelColor(i) } as CSSProperties}>
            <h3>
              {run.models[i]?.title}
              {answer.state === "ok" && (
                <span className={`tag ${answer.passed ? "tag-good" : "tag-bad"}`}>{answer.passed ? "Right" : "Wrong"}</span>
              )}
            </h3>
            {answer.state === null && <p>Not asked yet.</p>}
            {answer.state === "error" && <p className="field-error">{answer.error}</p>}
            {answer.state === "ok" && (
              <>
                <pre className="output">{answer.output?.trim() || "(empty answer)"}</pre>
                <p className="field-hint">
                  {[
                    answer.completion_tokens !== null && `${answer.completion_tokens} tokens`,
                    milliseconds(answer.total_ms),
                    answer.gen_tps !== null && speed(answer.gen_tps),
                    answer.finish_reason === "length" && "cut off at the length limit",
                  ]
                    .filter(Boolean)
                    .join(", ")}
                </p>
              </>
            )}
          </article>
        ))}
      </div>
    </div>
  );
}

// -- tables ---------------------------------------------------------------------------------------------

function ScoreTable({ run }: { run: Run }) {
  const { categories } = run.questions;
  const many = categories.length > MANY_CATEGORIES;
  const [all, setAll] = useState(false);
  const asked = categories.filter((c) => run.models.some((m) => m.categories.some((x) => x.id === c.id)));
  const areas = [...new Set(categories.map((c) => c.group))];
  return (
    <>
      <table className="table score-table">
        <thead>
          <tr>
            <th>{many && !all ? "Area" : "Category"}</th>
            {run.models.map((m) => (
              <th key={m.id} className="num">
                {m.title}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {many && !all
            ? areas.map((area) => (
                <ScoreRow key={area} name={area} run={run} pick={(m) => m.areas.find((a) => a.name === area)} />
              ))
            : asked.map((category, i) => (
                <Fragment key={category.id}>
                  {areas.length > 1 && category.group !== asked[i - 1]?.group && (
                    <tr className="group-row">
                      <th colSpan={run.models.length + 1}>{category.group}</th>
                    </tr>
                  )}
                  <ScoreRow
                    name={category.name}
                    run={run}
                    pick={(m) => m.categories.find((c) => c.id === category.id)}
                  />
                </Fragment>
              ))}
          <tr className="total-row">
            <th>All questions</th>
            {run.models.map((m) => (
              <td key={m.id} className="num">
                {m.score.total === 0
                  ? "none"
                  : `${tokens(m.score.passed)} of ${tokens(m.score.total)}, ${percent(m.score.rate)}`}
                {m.score.total > 0 && (
                  <small>
                    likely range {percent(m.score.low)} to {percent(m.score.high)}
                  </small>
                )}
              </td>
            ))}
          </tr>
        </tbody>
      </table>
      {many && (
        <button type="button" className="link" onClick={() => setAll(!all)}>
          {all ? `Show only the ${areas.length} areas` : `Show all ${categories.length} subjects`}
        </button>
      )}
    </>
  );
}

function ScoreRow({ name, run, pick }: { name: string; run: Run; pick: (model: RunModel) => Score | undefined }) {
  const scores = run.models.map(pick);
  const best = Math.max(...scores.map((s) => s?.rate ?? 0));
  return (
    <tr>
      <td>{name}</td>
      {scores.map((score, position) => (
        <td key={run.models[position]!.id} className="num">
          {score && score.total > 0 ? (
            <span className="score-cell" style={{ "--model": modelColor(position), "--rate": score.rate ?? 0 } as CSSProperties}>
              <span className="score-bar" />
              <span className={score.rate === best && scores.length > 1 ? "score-best" : undefined}>
                {tokens(score.passed)} of {tokens(score.total)}
              </span>
            </span>
          ) : (
            <span className="muted">none</span>
          )}
        </td>
      ))}
    </tr>
  );
}

function Pairs({ run }: { run: Run }) {
  const title = (id: string) => run.models.find((m) => m.id === id)!.title;
  return run.pairs.map((pair) =>
    pair.shared === 0 ? null : (
      <p key={pair.a + pair.b} className="pair">
        {tokens(pair.both)} of {tokens(pair.shared)} shared questions were answered correctly by both. {title(pair.a)}{" "}
        alone got {tokens(pair.only_a)}, {title(pair.b)} alone got {tokens(pair.only_b)}, and {tokens(pair.neither)} were
        missed by both. If the two were equally good, a split like this would happen by chance with probability{" "}
        {pValue(pair.p_value)}.
      </p>
    ),
  );
}

function SpeedTable({ run }: { run: Run }) {
  const gpu = run.models.some((m) => m.memory.vram_peak != null || (m.memory.gpu_allocated ?? 0) > 0);
  const rows: [string, (m: RunModel) => string][] = [
    ["Writing speed", (m) => speed(m.speed.gen_tps)],
    ["Reading speed", (m) => speed(m.speed.prompt_tps)],
    ["Time to first token", (m) => milliseconds(m.speed.ttft_ms)],
    ["Time to load", (m) => milliseconds(m.load_ms)],
    ["Time answering", (m) => (m.speed.total_ms ? milliseconds(m.speed.total_ms) : "not measured")],
    ...(gpu
      ? ([
          ["VRAM used by the model", (m) => memory(m.memory.gpu_allocated ?? m.memory.torch_allocated)],
          ["Highest VRAM use, whole card", (m) => memory(m.memory.vram_peak)],
        ] as [string, (m: RunModel) => string][])
      : []),
    ["System memory of the engine", (m) => memory(m.memory.process_ram)],
    ["Model", (m) => [variantLabel[m.model.variant], parameters(m.model.param_count), m.model.quantization].join(", ")],
  ];
  return (
    <table className="table">
      <thead>
        <tr>
          <th>Median per answer</th>
          {run.models.map((m) => (
            <th key={m.id} className="num">
              {m.title}
            </th>
          ))}
        </tr>
      </thead>
      <tbody>
        {rows.map(([label, value]) => (
          <tr key={label}>
            <td>{label}</td>
            {run.models.map((m) => (
              <td key={m.id} className="num">
                {value(m)}
              </td>
            ))}
          </tr>
        ))}
      </tbody>
    </table>
  );
}
