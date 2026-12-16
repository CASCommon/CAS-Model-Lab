import { useQuery } from "@tanstack/react-query";
import { useEffect, useState } from "react";
import { Exports } from "../components/Exports";
import { Button, ErrorNotice, Notice, PageHead } from "../components/ui";
import { fetchFile, get } from "../lib/api";
import { modelTitle, tokens, when } from "../lib/format";
import { go } from "../lib/router";
import type { RunListItem } from "../lib/types";

export function Reports({ runId }: { runId?: string }) {
  const runs = useQuery({ queryKey: ["runs"], queryFn: () => get<RunListItem[]>("/api/runs") });
  if (!runs.data) return <ErrorNotice error={runs.error} />;
  const usable = runs.data.filter((r) => r.models.some((m) => m.answered > m.errors) && r.state !== "running");
  const chosen = usable.find((r) => r.id === runId) ?? usable[0];
  if (!chosen) {
    return (
      <section className="empty">
        <h1>Nothing to report yet</h1>
        <p>Finish a benchmark, and you can turn it into a report, a scorecard or a file for your own analysis here.</p>
        <Button kind="primary" onClick={() => go("benchmark")}>
          Set up a benchmark
        </Button>
      </section>
    );
  }
  return (
    <>
      <PageHead title="Reports">
        Reports are made from the saved answers of one run. They name the exact models, settings and hardware, and say what
        the result doesn’t show.
      </PageHead>
      <div className="reports">
        <nav aria-label="Runs">
          <ul className="report-runs">
            {usable.map((run) => (
              <li key={run.id}>
                <a href={`#/reports/${run.id}`} aria-current={run === chosen ? "true" : undefined}>
                  <strong>{run.models.map((m) => modelTitle(m, run.models)).join(", ")}</strong>
                  <span>
                    {run.pack_name}, {tokens(run.settings.question_count)} questions. {when(run.created_at)}
                  </span>
                </a>
              </li>
            ))}
          </ul>
        </nav>
        <section className="panel" key={chosen.id}>
          <Scorecard runId={chosen.id} />
          <div>
            <h2>Share it</h2>
            <p className="lead">
              The report has every score, the method and the answers. The scorecard is a picture in the format that
              websites use for previews.
            </p>
          </div>
          <Exports run={chosen} formats={["pdf", "html", "png"]} primary />
          <div>
            <h2>Use the data</h2>
            <p className="lead">
              JSON has everything that is needed to check or repeat the run, without your folder names. CSV is a table with
              one answer per line.
            </p>
          </div>
          <Exports run={chosen} formats={["json", "csv"]} />
        </section>
      </div>
    </>
  );
}

function Scorecard({ runId }: { runId: string }) {
  const picture = useQuery({
    queryKey: ["run", runId, "scorecard"],
    queryFn: () => fetchFile(`/api/runs/${runId}/export`, { format: "png" }),
    retry: false,
  });
  const [address, setAddress] = useState<string | null>(null);
  useEffect(() => {
    if (!picture.data) return;
    const url = URL.createObjectURL(picture.data);
    setAddress(url);
    return () => URL.revokeObjectURL(url);
  }, [picture.data]);
  if (picture.error) return <Notice>{picture.error.message}</Notice>;
  return (
    <div className="scorecard" aria-busy={!address}>
      {address && <img src={address} alt="Scorecard of this run" />}
    </div>
  );
}
