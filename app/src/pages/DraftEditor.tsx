import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useDeferredValue, useEffect, useRef, useState } from "react";
import { Button, Confirm, ErrorNotice, Field, Notice, PageHead, Select, TextInput } from "../components/ui";
import { get, post, put, remove } from "../lib/api";
import { tokens } from "../lib/format";
import {
  expectedFrom,
  expectedText,
  freeId,
  GRADER_HINTS,
  GRADER_LABELS,
  NEW_CATEGORY,
  newItem,
  promptOf,
  STOPS,
} from "../lib/packs";
import { go } from "../lib/router";
import type { Draft, Grader, PackData, PackDataCategory, PackDataItem } from "../lib/types";

const SAVE_AFTER = 500; // milliseconds without typing
const PER_PAGE = 50;

export function DraftEditor({ id }: { id: string }) {
  const draft = useQuery({ queryKey: ["draft", id], queryFn: () => get<Draft>(`/api/drafts/${id}`), staleTime: Infinity });
  if (!draft.data) return <ErrorNotice error={draft.error} />;
  return <Editor draft={draft.data} />;
}

function Editor({ draft }: { draft: Draft }) {
  const queries = useQueryClient();
  const { data, change, state, problem, flush } = useSaving(draft);
  const [deleting, setDeleting] = useState(false);
  const leave = async () => {
    queries.removeQueries({ queryKey: ["draft", draft.id] });
    await queries.invalidateQueries({ queryKey: ["drafts"] });
    await queries.invalidateQueries({ queryKey: ["packs"] });
    go("creator");
  };
  const publish = useMutation({
    mutationFn: async () => {
      await flush();
      await post(`/api/drafts/${draft.id}/publish`);
    },
    onSuccess: leave,
  });
  const destroy = useMutation({ mutationFn: () => remove(`/api/drafts/${draft.id}`), onSuccess: leave });

  return (
    <>
      <PageHead
        title={data.name || "Untitled benchmark"}
        actions={
          <>
            <Button kind="danger" onClick={() => setDeleting(true)}>
              Delete draft
            </Button>
            <Button kind="primary" disabled={problem !== null || publish.isPending} onClick={() => publish.mutate()}>
              Publish version {data.version}
            </Button>
          </>
        }
      >
        {problem ?? "Ready. Once it is published, this version can’t be changed any more."}{" "}
        <span className="muted" role="status">
          {{ saved: "All changes are saved.", saving: "Saving.", failed: "" }[state]}
        </span>
      </PageHead>
      {state === "failed" && <Notice tone="error">The last change couldn’t be saved. Model Lab tries again with the next one.</Notice>}
      <ErrorNotice error={publish.error} />

      <About data={data} onChange={change} />
      <Categories data={data} onChange={change} />
      <Questions data={data} onChange={change} />

      {deleting && (
        <Confirm
          title="Delete this draft?"
          action="Delete draft"
          busy={destroy.isPending}
          onConfirm={() => destroy.mutate()}
          onClose={() => setDeleting(false)}
        >
          <p>Its {tokens(data.items.length)} questions are deleted. Versions that you have already published stay.</p>
          <ErrorNotice error={destroy.error} />
        </Confirm>
      )}
    </>
  );
}

/** Keeps the draft in step with the backend: a moment after every change, and when the page is left. */
function useSaving(draft: Draft) {
  const queries = useQueryClient();
  const [data, setData] = useState(draft.data);
  const [state, setState] = useState<"saved" | "saving" | "failed">("saved");
  const [problem, setProblem] = useState(draft.problem);
  const unsaved = useRef<PackData | null>(null);
  const timer = useRef(0);

  const flush = async () => {
    clearTimeout(timer.current);
    const next = unsaved.current;
    if (!next) return;
    unsaved.current = null;
    try {
      const answer = await put<{ problem: string | null }>(`/api/drafts/${draft.id}`, { data: next });
      queries.setQueryData<Draft>(["draft", draft.id], { id: draft.id, data: next, problem: answer.problem });
      setProblem(answer.problem);
      if (!unsaved.current) setState("saved");
    } catch {
      unsaved.current ??= next;
      setState("failed");
    }
  };
  const change = (changes: Partial<PackData>) => {
    const next = { ...(unsaved.current ?? data), ...changes };
    unsaved.current = next;
    setData(next);
    setState("saving");
    clearTimeout(timer.current);
    timer.current = window.setTimeout(() => void flush(), SAVE_AFTER);
  };
  const last = useRef(flush);
  last.current = flush;
  useEffect(() => () => void last.current(), []);
  return { data, change, state, problem, flush };
}

interface Part {
  data: PackData;
  onChange: (changes: Partial<PackData>) => void;
}

// -- about ------------------------------------------------------------------------------------------------

function About({ data, onChange }: Part) {
  return (
    <section className="panel stack">
      <h2>About</h2>
      <div className="field-row">
        <Field label="Name">
          {(id) => <TextInput id={id} value={data.name} maxLength={80} onChange={(e) => onChange({ name: e.target.value })} />}
        </Field>
        <Field label="Version">
          {(id) => <TextInput id={id} value={data.version} onChange={(e) => onChange({ version: e.target.value })} />}
        </Field>
        <Field label="License">
          {(id) => (
            <TextInput id={id} value={data.license ?? ""} placeholder="CC-BY-4.0" onChange={(e) => onChange({ license: e.target.value })} />
          )}
        </Field>
      </div>
      <Field label="What it tests">
        {(id) => (
          <textarea
            id={id}
            className="input"
            rows={2}
            value={data.description ?? ""}
            onChange={(e) => onChange({ description: e.target.value })}
          />
        )}
      </Field>
    </section>
  );
}

// -- categories -------------------------------------------------------------------------------------------

function Categories({ data, onChange }: Part) {
  const [open, setOpen] = useState(0);
  const category = data.categories[Math.min(open, data.categories.length - 1)];
  const update = (changes: Partial<PackDataCategory>) =>
    onChange({ categories: data.categories.map((c) => (c === category ? { ...c, ...changes } : c)) });
  const used = data.items.filter((item) => item.category === category?.id).length;
  const add = () => {
    const id = freeId("category", data.categories, 1);
    onChange({ categories: [...data.categories, { ...NEW_CATEGORY, id, name: "New category", group: category?.group ?? "General" }] });
    setOpen(data.categories.length);
  };
  const stop = category && STOPS.findIndex((s) => JSON.stringify(s.stop) === JSON.stringify(category.stop ?? []));

  return (
    <section className="panel stack">
      <h2>How questions are asked</h2>
      <p className="lead">
        Models get plain text and continue it. The text before and after a question tells them what kind of answer you want. Two
        or three worked examples before it help base models a lot.
      </p>
      <div className="tabs">
        <div role="tablist" aria-label="Categories">
          {data.categories.map((c) => (
            <button key={c.id} type="button" role="tab" aria-selected={c === category} onClick={() => setOpen(data.categories.indexOf(c))}>
              {c.name || "Unnamed"}
            </button>
          ))}
        </div>
        <Button kind="quiet" onClick={add}>
          Add a category
        </Button>
      </div>
      {category && (
        <div className="stack" role="tabpanel" aria-label={category.name}>
          <div className="field-row">
            <Field label="Category">
              {(id) => <TextInput id={id} value={category.name} maxLength={60} onChange={(e) => update({ name: e.target.value })} />}
            </Field>
            <Field label="Area, for ranking several categories together">
              {(id) => <TextInput id={id} value={category.group} maxLength={60} onChange={(e) => update({ group: e.target.value })} />}
            </Field>
          </div>
          <div className="field-row">
            <Field label="Text before every question">
              {(id) => (
                <textarea
                  id={id}
                  className="input mono"
                  rows={5}
                  spellCheck={false}
                  value={category.prefix ?? ""}
                  onChange={(e) => update({ prefix: e.target.value })}
                />
              )}
            </Field>
            <Field label="Text after every question">
              {(id) => (
                <textarea
                  id={id}
                  className="input mono"
                  rows={5}
                  spellCheck={false}
                  value={category.suffix ?? ""}
                  onChange={(e) => update({ suffix: e.target.value })}
                />
              )}
            </Field>
          </div>
          <div className="field-row">
            <Field label="Where an answer ends">
              {(id) => (
                <Select id={id} value={stop} onChange={(e) => update({ stop: STOPS[Number(e.target.value)]?.stop ?? category.stop })}>
                  {stop === -1 && <option value={-1}>At {(category.stop ?? []).map((s) => JSON.stringify(s)).join(" or ")}</option>}
                  {STOPS.map((s, i) => (
                    <option key={s.label} value={i}>
                      {s.label}
                    </option>
                  ))}
                </Select>
              )}
            </Field>
            <Field label="Longest answer, in tokens">
              {(id) => (
                <TextInput
                  id={id}
                  type="number"
                  min={1}
                  max={8192}
                  value={category.max_tokens ?? 64}
                  onChange={(e) => update({ max_tokens: Number(e.target.value) })}
                />
              )}
            </Field>
          </div>
          {used > 0 ? (
            <p className="field-hint">
              {tokens(used)} {used === 1 ? "question uses" : "questions use"} this category.
            </p>
          ) : (
            data.categories.length > 1 && (
              <Button
                kind="danger"
                onClick={() => {
                  onChange({ categories: data.categories.filter((c) => c !== category) });
                  setOpen(0);
                }}
              >
                Delete this category
              </Button>
            )
          )}
        </div>
      )}
    </section>
  );
}

// -- questions --------------------------------------------------------------------------------------------

function Questions({ data, onChange }: Part) {
  const [openId, setOpenId] = useState(data.items[0]?.id);
  const [search, setSearch] = useState("");
  const [page, setPage] = useState(0);
  const wanted = useDeferredValue(search.trim().toLowerCase());
  const found = wanted ? data.items.filter((item) => item.text.toLowerCase().includes(wanted)) : data.items;
  const pages = Math.max(1, Math.ceil(found.length / PER_PAGE));
  const shown = found.slice(Math.min(page, pages - 1) * PER_PAGE, (Math.min(page, pages - 1) + 1) * PER_PAGE);
  const item = data.items.find((i) => i.id === openId);
  const names = new Map(data.categories.map((c) => [c.id, c.name]));

  const add = () => {
    const next = newItem(data, item);
    onChange({ items: [...data.items, next] });
    setSearch("");
    setOpenId(next.id);
    setPage(Math.floor(data.items.length / PER_PAGE));
  };
  const update = (changes: Partial<PackDataItem>) =>
    onChange({ items: data.items.map((i) => (i.id === openId ? { ...i, ...changes } : i)) });
  const drop = () => {
    const at = data.items.findIndex((i) => i.id === openId);
    onChange({ items: data.items.filter((i) => i.id !== openId) });
    setOpenId((data.items[at + 1] ?? data.items[at - 1])?.id);
  };

  return (
    <section className="panel stack">
      <div className="questions-head">
        <h2>{data.items.length === 0 ? "Questions" : `${tokens(data.items.length)} ${data.items.length === 1 ? "question" : "questions"}`}</h2>
        {data.items.length > 10 && (
          <TextInput
            type="search"
            aria-label="Search the questions"
            placeholder="Search"
            value={search}
            onChange={(e) => {
              setSearch(e.target.value);
              setPage(0);
            }}
          />
        )}
        <Button kind={data.items.length === 0 ? "primary" : "plain"} onClick={add}>
          Add a question
        </Button>
      </div>
      {data.items.length > 0 && (
        <div className="questions">
          <div>
            <ul className="question-list">
              {shown.map((i) => (
                <li key={i.id}>
                  <button type="button" aria-current={i.id === openId ? "true" : undefined} onClick={() => setOpenId(i.id)}>
                    <span>{i.text.split("\n")[0] || "Empty question"}</span>
                    <small>{names.get(i.category) ?? "No category"}</small>
                  </button>
                </li>
              ))}
            </ul>
            {found.length === 0 && <p className="muted">Nothing found.</p>}
            {pages > 1 && (
              <div className="pager">
                <Button disabled={page <= 0} onClick={() => setPage(page - 1)}>
                  Back
                </Button>
                <span>
                  Page {Math.min(page, pages - 1) + 1} of {pages}
                </span>
                <Button disabled={page >= pages - 1} onClick={() => setPage(page + 1)}>
                  More
                </Button>
              </div>
            )}
          </div>
          {item && <Question key={item.id} item={item} data={data} onChange={update} onDelete={drop} />}
        </div>
      )}
    </section>
  );
}

function Question(props: {
  item: PackDataItem;
  data: PackData;
  onChange: (changes: Partial<PackDataItem>) => void;
  onDelete: () => void;
}) {
  const { item, data, onChange } = props;
  const [line, setLine] = useState(expectedText(item)); // the field keeps what was typed, even if it isn't valid yet
  const setExpected = (grader: Grader, text: string) => {
    setLine(text);
    onChange({ grader, expected: expectedFrom(grader, text) });
  };
  const [before, text, after] = promptOf(data.categories.find((c) => c.id === item.category), item.text);
  return (
    <div className="stack question-edit">
      <Field label="Question">
        {(id) => (
          <textarea id={id} className="input" rows={5} value={item.text} onChange={(e) => onChange({ text: e.target.value })} />
        )}
      </Field>
      <div className="field-row">
        <Field label="Category">
          {(id) => (
            <Select id={id} value={item.category} onChange={(e) => onChange({ category: e.target.value })}>
              {data.categories.map((c) => (
                <option key={c.id} value={c.id}>
                  {c.name}
                </option>
              ))}
            </Select>
          )}
        </Field>
        <Field label="How it is checked">
          {(id) => (
            <Select id={id} value={item.grader} onChange={(e) => setExpected(e.target.value as Grader, line)}>
              {Object.entries(GRADER_LABELS).map(([value, label]) => (
                <option key={value} value={value}>
                  {label}
                </option>
              ))}
            </Select>
          )}
        </Field>
      </div>
      <Field label="Expected answer" hint={GRADER_HINTS[item.grader]}>
        {(id) => <TextInput id={id} value={line} onChange={(e) => setExpected(item.grader, e.target.value)} />}
      </Field>
      <Trial item={item} />
      <div>
        <h3 className="field-label">What every model gets</h3>
        <pre className="prompt-preview">
          <span>{before}</span>
          {text}
          <span>{after}</span>
        </pre>
      </div>
      <Button kind="danger" onClick={props.onDelete}>
        Delete this question
      </Button>
    </div>
  );
}

/** Type what a model could answer, and see whether it would count. */
function Trial({ item }: { item: PackDataItem }) {
  const [output, setOutput] = useState("");
  const { grader, expected } = item;
  const trial = useQuery({
    queryKey: ["grade", grader, expected, output],
    queryFn: () => post<{ passed: boolean }>("/api/grade", { grader, expected, output }),
    enabled: output !== "",
    retry: false,
    staleTime: Infinity,
  });
  return (
    <Field
      label="Try an answer"
      hint={
        output === "" ? (
          "Type what a model could write, to see whether it would count."
        ) : trial.error ? (
          trial.error.message
        ) : trial.data ? (
          <span className={trial.data.passed ? "trial-right" : "trial-wrong"}>
            {trial.data.passed ? "This would count as right." : "This would count as wrong."}
          </span>
        ) : (
          " "
        )
      }
    >
      {(id) => <TextInput id={id} value={output} onChange={(e) => setOutput(e.target.value)} />}
    </Field>
  );
}
