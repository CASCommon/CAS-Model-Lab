import { keepPreviousData, useQuery } from "@tanstack/react-query";
import { ScoreRange } from "../components/Strips";
import { Button, ErrorNotice, Field, PageHead, Segmented, Select } from "../components/ui";
import { get } from "../lib/api";
import { memory, parameters, percent, pValue, speed, tokens, variantLabel, when } from "../lib/format";
import { useRemembered } from "../lib/remember";
import { go } from "../lib/router";
import type { Facet, Leaderboard as Board, LeaderboardEntry, Variant } from "../lib/types";

const FILTERS: [Facet, string][] = [
  ["kind", "Any kind"],
  ["size", "Any size"],
  ["memory", "Any memory"],
  ["precision", "Any precision"],
  ["architecture", "Any architecture"],
  ["license", "Any license"],
  ["engine", "Any engine"],
];
const AREAS_SHOWN = 4;

type Filters = Partial<Record<Facet, string>>;

export function Leaderboard() {
  const [choice, setChoice] = useRemembered<{ pack: string; per_category: number | null } | null>("board", null);
  const [filters, setFilters] = useRemembered<Filters>("board.filters", {});
  const [sort, setSort] = useRemembered("board.sort", "score");
  const board = useQuery({
    queryKey: ["runs", "leaderboard", choice, filters],
    queryFn: () => get<Board>(`/api/leaderboard?${query(choice, filters)}`),
    placeholderData: keepPreviousData,
  });
  if (!board.data) return <ErrorNotice error={board.error} />;
  const { benchmarks, chosen, entries, notes, unfinished } = board.data;
  if (!chosen) return <Empty unfinished={unfinished} />;

  const benchmark = benchmarks.find((b) => b.sha256 === chosen.sha256)!;
  const sizes = [...benchmark.sizes].sort((a, b) => a.questions - b.questions);
  const areas = (entries[0]?.areas ?? []).map((a) => a.name);
  const shownAreas = areas.length > 1 && areas.length <= AREAS_SHOWN ? areas : [];
  const columns = measures(shownAreas);
  const measure = columns.find((m) => m.key === sort) ?? columns[0]!;
  const ranked = [...entries].sort((a, b) => measure.compare(a, b));
  const filtered = Object.values(filters).some(Boolean);
  const change = (pack: string, per_category: number | null) => {
    setChoice({ pack, per_category });
    setFilters({});
  };

  return (
    <>
      <PageHead title="Leaderboard">
        Every model you have tested on {chosen.name}, ranked on the same {tokens(chosen.questions)} questions. Nothing here
        comes from anywhere else.
      </PageHead>
      <ErrorNotice error={board.error} />

      <div className="board-choice">
        <Field label="Benchmark">
          {(id) => (
            <Select
              id={id}
              value={chosen.sha256}
              onChange={(e) => change(e.target.value, benchmarks.find((b) => b.sha256 === e.target.value)!.sizes[0]!.per_category)}
            >
              {benchmarks.map((b) => (
                <option key={b.sha256} value={b.sha256}>
                  {b.name} {b.version}
                </option>
              ))}
            </Select>
          )}
        </Field>
        {sizes.length > 1 && (
          <Segmented
            label="Sample"
            value={String(chosen.per_category)}
            onChange={(value) => change(chosen.sha256, value === "null" ? null : Number(value))}
            options={sizes.map((s) => ({
              value: String(s.per_category),
              label: `${tokens(s.questions)} questions, ${s.models} ${s.models === 1 ? "model" : "models"}`,
            }))}
          />
        )}
      </div>

      <div className="filters">
        {FILTERS.filter(([facet]) => board.data.filters[facet].length > 1 || filters[facet]).map(([facet, any]) => (
          <Select
            key={facet}
            aria-label={any}
            value={filters[facet] ?? ""}
            onChange={(e) => setFilters({ ...filters, [facet]: e.target.value })}
          >
            <option value="">{any}</option>
            {board.data.filters[facet].map(({ value, models }) => (
              <option key={value} value={value}>
                {facetLabel(facet, value)} ({models})
              </option>
            ))}
          </Select>
        ))}
        {filtered && (
          <Button kind="quiet" onClick={() => setFilters({})}>
            Clear filters
          </Button>
        )}
      </div>

      {ranked.length === 0 ? (
        <p className="muted">No model fits these filters.</p>
      ) : (
        <div className="table-scroll">
          <table className="table table-pick board">
            <thead>
              <tr>
                <th>Model</th>
                {columns.map((m) => (
                  <th
                    key={m.key}
                    className={m.key === "score" ? undefined : "num"}
                    aria-sort={m === measure ? (m.key === "memory" ? "ascending" : "descending") : undefined}
                  >
                    <button type="button" className="sort" onClick={() => setSort(m.key)}>
                      {m.label}
                    </button>
                  </th>
                ))}
                <th>Tested</th>
              </tr>
            </thead>
            <tbody>
              {ranked.map((entry) => (
                <Row
                  key={entry.id}
                  entry={entry}
                  rank={1 + ranked.filter((other) => measure.value(other) !== null && measure.better(other, entry)).length}
                  areas={shownAreas}
                  hardware={new Set(entries.map((e) => e.hardware)).size > 1}
                />
              ))}
            </tbody>
          </table>
        </div>
      )}

      <p className="field-hint">
        The line shows where the true rate probably lies. Models with strongly overlapping lines may be equally good.
        {unfinished > 0 &&
          ` ${unfinished} ${unfinished === 1 ? "result isn’t" : "results aren’t"} listed, because some questions have no answer.`}
      </p>
      {notes.length > 0 && (
        <section className="notes">
          <h2>Keep in mind when comparing</h2>
          <ul>
            {notes.map((note) => (
              <li key={note}>{note}</li>
            ))}
          </ul>
        </section>
      )}
    </>
  );
}

function Row(props: { entry: LeaderboardEntry; rank: number; areas: string[]; hardware: boolean }) {
  const { entry, rank, areas, hardware } = props;
  const { model, score } = entry;
  const facts = [model.quantization, variantLabel[model.variant], model.param_count && parameters(model.param_count)];
  return (
    <tr>
      <td>
        <a href={`#/history/${entry.run_id}`}>
          <span className="board-rank">{rank}</span>
          {model.name}
        </a>
        <span className="board-facts">{facts.filter(Boolean).join(", ")}</span>
      </td>
      <td>
        <span className="board-score">
          <ScoreRange score={score} />
          <span>
            <strong>{percent(score.rate)}</strong> {tokens(score.passed)} right
          </span>
        </span>
        {entry.p_value !== null && entry.p_value >= 0.05 && (
          <span className="board-facts">may be as good as the first, p = {pValue(entry.p_value)}</span>
        )}
      </td>
      {areas.map((name) => (
        <td key={name} className="num">
          {percent(entry.areas.find((a) => a.name === name)?.rate)}
        </td>
      ))}
      <td className="num">{speed(entry.speed.gen_tps)}</td>
      <td className="num">{entry.memory ? memory(entry.memory) : "not measured"}</td>
      <td>
        {when(entry.finished_at)}
        <span className="board-facts">
          {entry.engine.engine}
          {hardware && `, ${entry.hardware}`}
        </span>
      </td>
    </tr>
  );
}

function Empty({ unfinished }: { unfinished: number }) {
  return (
    <section className="empty">
      <h1>Nothing to rank yet</h1>
      <p>
        The leaderboard lists every model that has answered all questions of a benchmark.
        {unfinished > 0 && " The runs so far have open questions. Continue them in Evaluation History."}
      </p>
      <Button kind="primary" onClick={() => go(unfinished ? "history" : "benchmark")}>
        {unfinished ? "Open Evaluation History" : "Set up a benchmark"}
      </Button>
    </section>
  );
}

// -- sorting ----------------------------------------------------------------------------------------------

interface Measure {
  key: string;
  label: string;
  value: (entry: LeaderboardEntry) => number | null;
  /** Whether the first entry ranks above the second. */
  better: (a: LeaderboardEntry, b: LeaderboardEntry) => boolean;
  compare: (a: LeaderboardEntry, b: LeaderboardEntry) => number;
}

function measures(areas: string[]): Measure[] {
  return [
    by("score", "Right answers", (e) => e.score.rate),
    ...areas.map((name) => by(`area ${name}`, name, (e) => e.areas.find((a) => a.name === name)?.rate ?? null)),
    by("speed", "Writing", (e) => e.speed.gen_tps),
    by("memory", "Memory", (e) => e.memory, -1),
  ];
}

/** Entries without a value come last, whichever way the rest is sorted. */
function by(key: string, label: string, value: Measure["value"], direction: 1 | -1 = 1): Measure {
  const points = (entry: LeaderboardEntry) => {
    const own = value(entry);
    return own === null ? -Infinity : own * direction;
  };
  return {
    key,
    label,
    value,
    better: (a, b) => points(a) > points(b),
    compare: (a, b) => points(b) - points(a) || b.score.passed - a.score.passed,
  };
}

function query(choice: { pack: string; per_category: number | null } | null, filters: Filters): string {
  const query = new URLSearchParams();
  if (choice) query.set("pack", choice.pack);
  if (choice?.per_category != null) query.set("per_category", String(choice.per_category));
  for (const [name, value] of Object.entries(filters)) if (value) query.set(name, value);
  return query.toString();
}

function facetLabel(facet: Facet, value: string): string {
  if (facet === "kind") return variantLabel[value as Variant];
  if (facet === "memory") return `Fits in ${value}`;
  return value;
}
