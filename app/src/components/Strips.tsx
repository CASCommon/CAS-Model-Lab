// The answer strips: one row per model, with the questions from left to right.
//
// A bar lights up when the answer was right and stays dark when it was wrong, so a row reads like a test
// readout. Rows share the same questions in the same order, which puts every disagreement between two
// models directly above one another. In long runs a bar stands for several questions, and its height is the
// share that was right.

import { useState, type CSSProperties } from "react";
import { percent, tokens } from "../lib/format";
import { columnsOf, tally, type Column } from "../lib/marks";
import type { Run } from "../lib/types";

export function modelColor(position: number): string {
  return `var(--model-${(position % 4) + 1})`;
}

export function Strips(props: {
  run: Run;
  now?: { modelId: string; index: number } | null;
  selected?: number | null;
  onPick?: (index: number) => void;
}) {
  const { run, now, selected } = props;
  const [pointed, setPointed] = useState<Column | null>(null);
  const { texts, per_column: step } = run.questions;
  const groups = columnsOf(run.questions);
  const holds = (column: Column, index: number | null | undefined) =>
    index != null && index >= column.start && index < column.end;

  const describe = (column: Column) =>
    run.models
      .map((model) => {
        const { right, asked, errors } = tally(model.marks, column.start, column.end);
        if (step > 1) return `${model.title} ${asked ? `${right} of ${asked} right` : "not asked yet"}`;
        return `${model.title} ${errors ? "no answer" : !asked ? "not asked yet" : right ? "right" : "wrong"}`;
      })
      .join(", ");
  const name = (column: Column) => {
    if (column.end - column.start > 1) return `Questions ${column.start + 1} to ${column.end}`;
    return (texts?.[column.start] ?? `Question ${tokens(column.start + 1)}`).replace(/\s+/g, " ");
  };

  return (
    <figure className={step > 1 ? "strips strips-bundled" : "strips"}>
      <div className="strips-grid">
        <div className="strips-names">
          {run.models.map((model, i) => {
            const { right, asked } = tally(model.marks);
            const state = model.state === "failed" ? "could not run" : model.state === "running" ? "running" : "waiting";
            return (
              <div key={model.id} className="strips-name" style={{ "--model": modelColor(i) } as CSSProperties}>
                <span className="strips-title" title={model.title}>
                  {model.title}
                </span>
                <span className="strips-score">{asked ? `${tokens(right)} of ${tokens(asked)} right` : state}</span>
              </div>
            );
          })}
        </div>
        {groups.map(({ name: label, columns }) => (
          <div key={label} className="strips-group" style={{ flexGrow: columns.length }}>
            <div className="strips-category" title={label}>
              {label}
            </div>
            <div className="strips-columns">
              {columns.map((column) => (
                <button
                  key={column.start}
                  type="button"
                  className="strips-column"
                  aria-label={`${name(column).slice(0, 90)}. ${describe(column)}`}
                  aria-pressed={props.onPick ? holds(column, selected) : undefined}
                  onMouseEnter={() => setPointed(column)}
                  onMouseLeave={() => setPointed(null)}
                  onFocus={() => setPointed(column)}
                  onBlur={() => setPointed(null)}
                  onClick={() => props.onPick?.(column.start)}
                >
                  {run.models.map((model, i) => {
                    const { right, asked, errors } = tally(model.marks, column.start, column.end);
                    const busy = now?.modelId === model.id && holds(column, now.index);
                    const look = busy ? "now" : asked ? "asked" : errors ? "error" : "waiting";
                    return (
                      <span key={model.id} className="strips-cell">
                        <span
                          className={`bar bar-${look}`}
                          data-lit={right > 0 || undefined}
                          style={{ "--model": modelColor(i), "--share": asked ? right / asked : 0 } as CSSProperties}
                        />
                      </span>
                    );
                  })}
                </button>
              ))}
            </div>
          </div>
        ))}
      </div>
      <figcaption className="strips-caption" aria-hidden="true">
        {pointed ? (
          <>
            <span className="strips-question">{name(pointed)}</span>
            <span className="strips-marks">{describe(pointed)}</span>
          </>
        ) : (
          <span className="strips-legend">
            <span className="legend-right" /> right
            <span className="legend-wrong" /> wrong
            <span className="strips-tip">
              {step > 1 && `Each bar stands for ${step} questions, its height for the share of right ones. `}
              {props.onPick && "Choose a bar to read the answers."}
            </span>
          </span>
        )}
      </figcaption>
    </figure>
  );
}

/** A score on a line from 0 to 100%, with the range in which the true rate probably lies. */
export function ScoreRange({ score, color }: { score: { rate: number | null; low: number; high: number }; color?: string }) {
  if (score.rate === null) return null;
  const style = { "--rate": score.rate, "--low": score.low, "--high": score.high, "--model": color };
  return (
    <span
      className="range"
      role="img"
      aria-label={`likely between ${percent(score.low)} and ${percent(score.high)}`}
      style={style as CSSProperties}
    />
  );
}
