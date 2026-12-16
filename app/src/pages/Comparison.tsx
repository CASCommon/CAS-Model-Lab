// Ask two to four models the same thing and judge the answers, without knowing who wrote which.

import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useState, type CSSProperties } from "react";
import { MissingEngines } from "../components/EngineInstall";
import { ModelChoices } from "../components/ModelChoices";
import { Numbers, SamplingFields, START } from "../components/Sampling";
import { modelColor } from "../components/Strips";
import { Button, Confirm, ErrorNotice, Field, Notice, PageHead, Segmented } from "../components/ui";
import { get, post, remove } from "../lib/api";
import { missingEngines } from "../lib/engines";
import { pValue, when } from "../lib/format";
import { useLive } from "../lib/live";
import { remember, useRemembered } from "../lib/remember";
import { go } from "../lib/router";
import type {
  Comparison as Result,
  ComparisonAnswer,
  ComparisonOverview,
  Model,
  SamplingOptions,
  Status,
} from "../lib/types";

const TIE = "tie";
const LETTERS = ["A", "B", "C", "D"];

interface Form {
  models: string[];
  mode: "raw" | "chat" | null;
  system: string;
  prompt: string;
  blind: boolean;
  options: SamplingOptions;
}

const EMPTY: Form = { models: [], mode: null, system: "", prompt: "", blind: true, options: START };

export function Comparison({ id }: { id?: string }) {
  return id ? <OneComparison id={id} /> : <NewComparison />;
}

// -- asking -----------------------------------------------------------------------------------------------

function NewComparison() {
  const queries = useQueryClient();
  const models = useQuery({ queryKey: ["models"], queryFn: () => get<Model[]>("/api/models") });
  const status = useQuery({ queryKey: ["status"], queryFn: () => get<Status>("/api/status") });
  const [form, setForm] = useRemembered<Form>("comparison", EMPTY);
  const busyWith = useLive((s) => s.engine?.busy_with ?? null);
  const change = (changes: Partial<Form>) => setForm({ ...form, ...changes });

  const picked = form.models.map((id) => models.data?.find((m) => m.id === id)).filter((m): m is Model => !!m);
  const canChat = picked.length > 0 && picked.every((m) => m.has_chat_template);
  const mode = form.mode ?? (canChat && picked.every((m) => m.variant === "instruct") ? "chat" : "raw");
  const without = picked.filter((m) => !m.has_chat_template);
  const start = useMutation({
    mutationFn: () =>
      post<{ id: string }>("/api/comparisons", {
        model_ids: picked.map((m) => m.id),
        mode,
        system: form.system,
        prompt: form.prompt,
        blind: form.blind,
        ...form.options,
      }),
    onSuccess: async ({ id }) => {
      go(`comparison/${id}`);
      await queries.invalidateQueries({ queryKey: ["comparisons"] });
    },
  });
  if (!models.data) return <ErrorNotice error={models.error} />;
  const problem =
    picked.length < 2
      ? "Choose two to four models."
      : missingEngines(picked, status.data).length > 0
        ? "Install what is missing first, or leave those models out."
        : mode === "chat" && without.length > 0
          ? `${without[0]!.name} has no chat template, so it can only continue text.`
          : !form.prompt.trim()
            ? "Write a prompt."
            : busyWith === "benchmark"
              ? "A benchmark is using the graphics card. Pause it, or wait until it has finished."
              : busyWith === "comparison"
                ? "Another comparison is still running."
                : null;

  return (
    <>
      <PageHead title="Model Comparison">
        Send the same prompt to two to four models and judge the answers side by side. The models run one after the other, so
        they don’t have to fit in memory together.
      </PageHead>
      <div className="lab">
        <section className="panel">
          <h2>Models</h2>
          <ModelChoices models={models.data} chosen={form.models} onChange={(m) => change({ models: m })} most={4} />
        </section>
        <section className="panel">
          <h2>Prompt</h2>
          <Segmented
            label="Mode"
            value={mode}
            onChange={(m) => change({ mode: m })}
            options={[
              { value: "raw", label: "Raw completion" },
              { value: "chat", label: "Chat" },
            ]}
          />
          {mode === "chat" && (
            <Field label="System prompt">
              {(id) => (
                <textarea id={id} className="input" rows={2} value={form.system} onChange={(e) => change({ system: e.target.value })} />
              )}
            </Field>
          )}
          <Field label={mode === "chat" ? "Message" : "Text to continue"}>
            {(id) => (
              <textarea
                id={id}
                className="input"
                rows={8}
                value={form.prompt}
                onChange={(e) => change({ prompt: e.target.value })}
              />
            )}
          </Field>
          <details className="more">
            <summary>Generation settings</summary>
            <div className="stack">
              <SamplingFields value={form.options} onChange={(options) => change({ options })} />
            </div>
          </details>
          <label className="check">
            <input type="checkbox" checked={form.blind} onChange={(e) => change({ blind: e.target.checked })} />
            <span>
              Compare blind
              <span>The answers come in random order, and the names appear after your vote.</span>
            </span>
          </label>
        </section>
      </div>
      <MissingEngines models={picked} status={status.data} />
      <ErrorNotice error={start.error} />
      <div className="lab-start">
        <Button kind="primary" disabled={problem !== null || start.isPending} onClick={() => start.mutate()}>
          Compare
        </Button>
        <span>{problem}</span>
      </div>
      <Earlier />
    </>
  );
}

function Earlier() {
  const overview = useQuery({ queryKey: ["comparisons"], queryFn: () => get<ComparisonOverview>("/api/comparisons") });
  if (!overview.data || overview.data.comparisons.length === 0) return <ErrorNotice error={overview.error} />;
  const { comparisons, tally, longest_won } = overview.data;
  return (
    <>
      {tally.length > 0 && (
        <section className="panel">
          <h2>Your blind votes</h2>
          <ul className="tally">
            {tally.map((pair) => {
              const total = pair.wins_a + pair.wins_b + pair.ties;
              return (
                <li key={pair.a + pair.b}>
                  <span>{pair.a}</span>
                  <span
                    className="tally-bar"
                    role="img"
                    aria-label={`${pair.wins_a} votes to ${pair.wins_b}, ${pair.ties} without a winner`}
                    style={{ "--a": pair.wins_a / total, "--b": pair.wins_b / total } as CSSProperties}
                  >
                    <span>{pair.wins_a}</span>
                    <span>{pair.ties > 0 && `${pair.ties} equal`}</span>
                    <span>{pair.wins_b}</span>
                  </span>
                  <span>{pair.b}</span>
                  <small>
                    {pair.p_value < 0.05
                      ? `A clear preference (p = ${pValue(pair.p_value)}).`
                      : "Too few votes or too close to call."}
                  </small>
                </li>
              );
            })}
          </ul>
          {longest_won.total >= 5 && (
            <p className="field-hint">
              The longest answer won {longest_won.won} of {longest_won.total} votes. Length alone can make an answer look better.
            </p>
          )}
        </section>
      )}
      <section className="panel">
        <h2>Earlier comparisons</h2>
        <table className="table table-pick">
          <thead>
            <tr>
              <th>Prompt</th>
              <th>Models</th>
              <th>Your vote</th>
              <th>When</th>
            </tr>
          </thead>
          <tbody>
            {comparisons.map((comparison) => {
              const winner = comparison.answers.find((a) => a.id === comparison.vote);
              return (
                <tr key={comparison.id}>
                  <td>
                    <a href={`#/comparison/${comparison.id}`} className="one-line">
                      {comparison.prompt}
                    </a>
                  </td>
                  <td>
                    {comparison.hidden
                      ? `${comparison.answers.length} models, names hidden`
                      : comparison.answers.map((a) => a.model).join(", ")}
                  </td>
                  <td>
                    {comparison.vote === TIE
                      ? "No clear winner"
                      : winner
                        ? winner.model
                        : comparison.state === "running"
                          ? "Still running"
                          : comparison.state === "stopped" && !comparison.hidden
                            ? "Stopped"
                            : "Not yet"}
                  </td>
                  <td>{when(comparison.created_at)}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </section>
    </>
  );
}

// -- judging ----------------------------------------------------------------------------------------------

function OneComparison({ id }: { id: string }) {
  const queries = useQueryClient();
  const comparison = useQuery({ queryKey: ["comparison", id], queryFn: () => get<Result>(`/api/comparisons/${id}`) });
  const live = useLive((s) => (s.comparison?.id === id ? s.comparison : null));
  const [deleting, setDeleting] = useState(false);
  const refresh = () =>
    Promise.all([
      queries.invalidateQueries({ queryKey: ["comparison", id] }),
      queries.invalidateQueries({ queryKey: ["comparisons"] }),
    ]);
  const vote = useMutation({ mutationFn: (choice: string) => post(`/api/comparisons/${id}/vote`, { choice }), onSuccess: refresh });
  const stop = useMutation({ mutationFn: () => post(`/api/comparisons/${id}/stop`) });
  const destroy = useMutation({
    mutationFn: () => remove(`/api/comparisons/${id}`),
    onSuccess: async () => {
      go("comparison");
      await queries.invalidateQueries({ queryKey: ["comparisons"] });
    },
  });
  if (!comparison.data) return <ErrorNotice error={comparison.error} />;

  const { answers, state, hidden, blind, mode, prompt, system, settings } = comparison.data;
  const running = state === "running";
  const ready = answers.filter((a) => a.state === "done");
  const canVote = !running && ready.length >= 2 && (hidden || !blind);
  const { title, text } = heading(comparison.data, live?.done ?? 0);
  const again = () => {
    const { context: _, ...options } = settings;
    remember<Form>("comparison", {
      models: answers.map((a) => a.model?.id).filter((m) => m !== undefined),
      mode,
      system,
      prompt,
      blind,
      options,
    });
    go("comparison");
  };

  return (
    <>
      <PageHead
        title={title}
        actions={
          <>
            {running && (
              <Button disabled={stop.isPending} onClick={() => stop.mutate()}>
                Stop
              </Button>
            )}
            {!running && !hidden && <Button onClick={again}>Ask again</Button>}
            {!running && (
              <Button kind="danger" onClick={() => setDeleting(true)}>
                Delete
              </Button>
            )}
          </>
        }
      >
        {text}
      </PageHead>
      <ErrorNotice error={vote.error ?? stop.error} />

      <section className="panel">
        {system && <pre className="question muted">{system}</pre>}
        <pre className="question">{prompt}</pre>
      </section>

      <div className="compare" style={{ "--columns": answers.length } as CSSProperties}>
        {answers.map((answer, i) => (
          <article
            key={answer.id}
            className={comparison.data.vote === answer.id ? "compare-chosen" : undefined}
            style={hidden ? undefined : ({ "--model": modelColor(i) } as CSSProperties)}
          >
            <h2>
              {answer.model ? answer.model.name : `Answer ${LETTERS[i]}`}
              {comparison.data.vote === answer.id && <span className="tag tag-good">Your choice</span>}
            </h2>
            {answer.model && (
              <p className="numbers">{[answer.model.quantization, blind && `answer ${LETTERS[i]}`].filter(Boolean).join(", ")}</p>
            )}
            <AnswerText answer={answer} running={running} now={live?.answer === answer.id ? live.phase : null} />
            <Numbers value={answer.numbers ?? null} used={answer.memory} />
            {canVote && answer.state === "done" && comparison.data.vote !== answer.id && (
              <Button kind={comparison.data.vote ? "plain" : "primary"} disabled={vote.isPending} onClick={() => vote.mutate(answer.id)}>
                {hidden ? `${LETTERS[i]} is better` : "This one is better"}
              </Button>
            )}
          </article>
        ))}
      </div>
      {canVote && comparison.data.vote !== TIE && (
        <div className="compare-tie">
          <Button disabled={vote.isPending} onClick={() => vote.mutate(TIE)}>
            No clear winner
          </Button>
        </div>
      )}
      {!blind && comparison.data.vote && (
        <Notice>You knew the names, so this vote isn’t part of your blind votes.</Notice>
      )}
      {deleting && (
        <Confirm
          title="Delete this comparison?"
          action="Delete comparison"
          busy={destroy.isPending}
          onConfirm={() => destroy.mutate()}
          onClose={() => setDeleting(false)}
        >
          <p>The answers and your vote are deleted from this computer. This can’t be undone.</p>
          <ErrorNotice error={destroy.error} />
        </Confirm>
      )}
    </>
  );
}

function AnswerText({ answer, running, now }: { answer: ComparisonAnswer; running: boolean; now: "loading" | "answering" | null }) {
  if (answer.state === "failed") return <p className="field-error">{answer.error}</p>;
  if (answer.state === "done" || answer.output) {
    return (
      <div className="compare-text">
        {answer.output.trim() || "(empty answer)"}
        {now === "answering" && <span className="caret" />}
      </div>
    );
  }
  return <p className="muted">{now === "loading" ? "Loading the model" : now ? "Writing" : running ? "Waiting" : "Not asked"}</p>;
}

function heading(comparison: Result, done: number): { title: string; text: string } {
  const { state, hidden, blind, vote, answers } = comparison;
  const winner = answers.find((a) => a.id === vote);
  if (state === "running") {
    return {
      title: `Writing answer ${Math.min(done + 1, answers.length)} of ${answers.length}`,
      text: blind
        ? "All answers appear together at the end. Otherwise the time that each one takes could give the model away."
        : "The models answer one after the other.",
    };
  }
  if (winner) return { title: `You chose ${winner.model?.name}`, text: "" };
  if (vote === TIE) return { title: "You saw no clear winner", text: "" };
  if (answers.filter((a) => a.state === "done").length < 2) {
    return { title: state === "stopped" ? "This comparison was stopped" : "There is nothing to compare", text: "It needs at least two answers." };
  }
  return { title: "Which answer is better?", text: hidden ? "The order is random. The names appear after your vote." : "" };
}
