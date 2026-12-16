import { useMutation } from "@tanstack/react-query";
import { saveFile } from "../lib/api";
import type { Run } from "../lib/types";
import { Button, ErrorNotice, Notice } from "./ui";

export type Format = "pdf" | "html" | "png" | "json" | "csv";

const LABELS: Record<Format, string> = {
  pdf: "Save as PDF",
  html: "Save as web page",
  png: "Save the scorecard",
  json: "Export JSON",
  csv: "Export CSV",
};

// Countries that use Letter paper. Everybody else uses A4.
const PAPER = /-(US|CA|MX|PH|CL|CO|VE|PR)$/i.test(navigator.language) ? "letter" : "a4";

/** Buttons that save a run as a file. The first one is the main one if `primary` is set. */
export function Exports({ run, formats, primary }: { run: Pick<Run, "id" | "created_at">; formats: Format[]; primary?: boolean }) {
  const save = useMutation({
    mutationFn: (format: Format) =>
      saveFile(`/api/runs/${run.id}/export`, `model-lab-${run.created_at.slice(0, 10)}-${run.id}.${format}`, {
        format,
        paper: PAPER,
      }),
  });
  return (
    <div className="exports">
      <div className="button-row">
        {formats.map((format, i) => (
          <Button
            key={format}
            kind={primary && i === 0 ? "primary" : "plain"}
            disabled={save.isPending}
            onClick={() => save.mutate(format)}
          >
            {save.isPending && save.variables === format ? "Working on it" : LABELS[format]}
          </Button>
        ))}
      </div>
      <ErrorNotice error={save.error} />
      {save.data && <Notice>Saved to {save.data}.</Notice>}
    </div>
  );
}
