// Write benchmarks, bring them in from files, and publish versions that never change.

import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useState } from "react";
import { Button, Confirm, ErrorNotice, Notice, PageHead } from "../components/ui";
import { get, pickTextFile, post, remove, saveFile } from "../lib/api";
import { tokens, when } from "../lib/format";
import { remember } from "../lib/remember";
import { go } from "../lib/router";
import type { DraftOverview, OfferedPack } from "../lib/types";
import { DraftEditor } from "./DraftEditor";

export function Creator({ draftId }: { draftId?: string }) {
  return draftId ? <DraftEditor key={draftId} id={draftId} /> : <Benchmarks />;
}

function Benchmarks() {
  const queries = useQueryClient();
  const packs = useQuery({ queryKey: ["packs"], queryFn: () => get<OfferedPack[]>("/api/packs") });
  const drafts = useQuery({ queryKey: ["drafts"], queryFn: () => get<DraftOverview[]>("/api/drafts") });
  const [deleting, setDeleting] = useState<OfferedPack | null>(null);
  const open = async ({ id }: { id: string }) => {
    await queries.invalidateQueries({ queryKey: ["drafts"] });
    go(`creator/${id}`);
  };
  const create = useMutation({
    mutationFn: (pack_sha256: string | null) => post<{ id: string }>("/api/drafts", { pack_sha256 }),
    onSuccess: open,
  });
  const load = useMutation({
    mutationFn: async () => {
      const file = await pickTextFile(".json,.csv");
      return file && post<{ id: string }>("/api/drafts/import", file);
    },
    onSuccess: (draft) => draft && open(draft),
  });
  const save = useMutation({
    mutationFn: (pack: OfferedPack) => saveFile(`/api/packs/${pack.sha256}/export`, `${pack.id}-${pack.version}.json`),
  });
  const destroy = useMutation({
    mutationFn: (pack: OfferedPack) => remove(`/api/packs/${pack.sha256}`),
    onSuccess: async () => {
      setDeleting(null);
      await queries.invalidateQueries({ queryKey: ["packs"] });
    },
  });
  if (!packs.data || !drafts.data) return <ErrorNotice error={packs.error ?? drafts.error} />;

  return (
    <>
      <PageHead
        title="Benchmark Creator"
        actions={
          <>
            <Button disabled={load.isPending} onClick={() => load.mutate()}>
              Import a file
            </Button>
            <Button kind="primary" disabled={create.isPending} onClick={() => create.mutate(null)}>
              New benchmark
            </Button>
          </>
        }
      >
        Write your own questions, or bring them in as a table. A published version never changes, so a score always points at
        the exact questions behind it.
      </PageHead>
      <ErrorNotice error={create.error ?? load.error ?? save.error} />
      {save.data && <Notice>Saved to {save.data}.</Notice>}

      {drafts.data.length > 0 && (
        <section className="panel">
          <h2>Drafts</h2>
          <table className="table table-pick">
            <thead>
              <tr>
                <th>Name</th>
                <th>Version</th>
                <th className="num">Questions</th>
                <th>Last change</th>
              </tr>
            </thead>
            <tbody>
              {drafts.data.map((draft) => (
                <tr key={draft.id}>
                  <td>
                    <a href={`#/creator/${draft.id}`}>{draft.name}</a>
                  </td>
                  <td>{draft.version}</td>
                  <td className="num">{tokens(draft.questions)}</td>
                  <td>{when(draft.updated_at)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </section>
      )}

      <section className="panel">
        <h2>Benchmarks</h2>
        <ul className="own-packs">
          {packs.data.map((pack) => (
            <li key={pack.sha256}>
              <div>
                <h3>
                  {pack.name} {pack.version}
                </h3>
                <p>
                  {tokens(pack.items)} questions, {pack.license === "not stated" ? "no license stated" : pack.license}
                  {pack.origin === "built-in" && ", comes with Model Lab"}
                </p>
              </div>
              <div className="button-row">
                <Button
                  onClick={() => {
                    remember("lab.pack", pack.sha256);
                    go("benchmark");
                  }}
                >
                  Use it
                </Button>
                <Button disabled={create.isPending} onClick={() => create.mutate(pack.sha256)}>
                  {pack.origin === "own" ? "Next version" : "Make a copy"}
                </Button>
                <Button disabled={save.isPending} onClick={() => save.mutate(pack)}>
                  Export
                </Button>
                {pack.origin === "own" && (
                  <Button kind="danger" onClick={() => setDeleting(pack)}>
                    Delete
                  </Button>
                )}
              </div>
            </li>
          ))}
        </ul>
      </section>

      <section className="panel">
        <h2>Tables as benchmarks</h2>
        <p>
          A CSV file needs a first line with column names. <code>question</code> and <code>answer</code> are enough.{" "}
          <code>category</code> sorts the questions into groups, and the columns <code>A</code>, <code>B</code>, <code>C</code>{" "}
          and so on make them multiple choice.
        </p>
        <pre className="sample">{"question,answer,category\nCapital of Peru?,Lima,Geography\nWhat is 12 * 12?,144,Math"}</pre>
      </section>

      {deleting && (
        <Confirm
          title={`Delete ${deleting.name} ${deleting.version}?`}
          action="Delete benchmark"
          busy={destroy.isPending}
          onConfirm={() => destroy.mutate(deleting)}
          onClose={() => setDeleting(null)}
        >
          <p>Its questions are deleted from this computer. Export it first if you may need them again.</p>
          <ErrorNotice error={destroy.error} />
        </Confirm>
      )}
    </>
  );
}
