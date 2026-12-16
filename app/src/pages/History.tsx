import { useQuery } from "@tanstack/react-query";
import { Button, ErrorNotice, PageHead } from "../components/ui";
import { get } from "../lib/api";
import { modelTitle, stateLabel, tokens, when } from "../lib/format";
import { go } from "../lib/router";
import type { RunListItem, RunState } from "../lib/types";

export function History() {
  const runs = useQuery({ queryKey: ["runs"], queryFn: () => get<RunListItem[]>("/api/runs") });
  if (!runs.data) return <ErrorNotice error={runs.error} />;
  if (runs.data.length === 0) {
    return (
      <section className="empty">
        <h1>No runs yet</h1>
        <p>Every benchmark you start is kept here with its questions, answers, settings and hardware.</p>
        <Button kind="primary" onClick={() => go("benchmark")}>
          Set up a benchmark
        </Button>
      </section>
    );
  }
  return (
    <>
      <PageHead title="Evaluation History" />
      <table className="table table-pick">
        <thead>
          <tr>
            <th>Models</th>
            <th>Benchmark</th>
            <th>Started</th>
            <th>State</th>
          </tr>
        </thead>
        <tbody>
          {runs.data.map((run) => (
            <tr key={run.id}>
              <td>
                <a href={`#/history/${run.id}`}>
                  {run.models.map((model) => (
                    <span key={model.id} className="history-model">
                      {modelTitle(model, run.models)}
                      <span>{model.answered > 0 ? `${model.passed} of ${model.answered} right` : "no answers"}</span>
                    </span>
                  ))}
                </a>
              </td>
              <td>
                {run.pack_name} {run.pack_version}, {tokens(run.settings.question_count)} questions
              </td>
              <td>{when(run.created_at)}</td>
              <td>
                <StateTag state={run.state} />
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </>
  );
}

export function StateTag({ state }: { state: RunState }) {
  const tone = { done: "tag-good", failed: "tag-bad", paused: "tag-warn", interrupted: "tag-warn" }[state as string] ?? "";
  return <span className={`tag ${tone}`}>{stateLabel[state]}</span>;
}
