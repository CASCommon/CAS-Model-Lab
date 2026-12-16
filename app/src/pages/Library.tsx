import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useState } from "react";
import { AddModel } from "../components/AddModel";
import { Downloads } from "../components/Downloads";
import { Button, Confirm, ErrorNotice, Facts, Notice, PageHead, Segmented } from "../components/ui";
import { get, patch, remove } from "../lib/api";
import { fileSize, memory, parameters, tokens, variantLabel } from "../lib/format";
import { go } from "../lib/router";
import type { Endpoint, Model, Variant } from "../lib/types";

export function Library({ route }: { route: string[] }) {
  const models = useQuery({ queryKey: ["models"], queryFn: () => get<Model[]>("/api/models") });
  const files = useQuery({
    queryKey: ["models", "files"],
    queryFn: () => get<Record<string, boolean>>("/api/models/files"),
  });
  const adding = route[1] === "add";
  const chosen = models.data?.find((m) => m.id === route[1]);
  if (!models.data) return <ErrorNotice error={models.error} />;

  return (
    <>
      <PageHead
        title="Model Library"
        actions={
          <Button kind="primary" onClick={() => go("models/add")}>
            Add models
          </Button>
        }
      />
      <Downloads />
      {models.data.length === 0 ? (
        <section className="empty">
          <h2>No models yet</h2>
          <p>
            Add models from Hugging Face, a folder, a network drive, LM Studio, Ollama or a server. Files stay where they
            are.
          </p>
        </section>
      ) : (
        <div className={chosen ? "split" : undefined}>
          <table className="table table-pick">
            <thead>
              <tr>
                <th>Name</th>
                <th>Kind</th>
                <th className="num">Parameters</th>
                <th>Precision</th>
                {!chosen && <th className="num">Size</th>}
                {!chosen && <th className="num">Context</th>}
                {!chosen && <th>License</th>}
                <th>On this computer</th>
              </tr>
            </thead>
            <tbody>
              {models.data.map((model) => (
                <tr key={model.id} aria-selected={chosen?.id === model.id}>
                  <td>
                    <a href={chosen?.id === model.id ? "#/models" : `#/models/${model.id}`}>{model.name}</a>
                  </td>
                  <td>{variantLabel[model.variant]}</td>
                  <td className="num">{parameters(model.param_count)}</td>
                  <td>{model.quantization ?? "unknown"}</td>
                  {!chosen && <td className="num">{fileSize(model.size_bytes)}</td>}
                  {!chosen && <td className="num">{tokens(model.context_length)}</td>}
                  {!chosen && <td>{model.license ?? "not stated"}</td>}
                  <td>
                    {files.data?.[model.id] === false ? (
                      <span className="tag tag-bad">Files missing</span>
                    ) : (
                      <FitTag model={model} />
                    )}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
          {chosen && <Details key={chosen.id} model={chosen} missing={files.data?.[chosen.id] === false} />}
        </div>
      )}
      {adding && <AddModel onClose={() => go("models")} />}
    </>
  );
}

function FitTag({ model }: { model: Model }) {
  if (!model.fit) return <span className="tag">{model.format === "remote" ? "Runs on a server" : "Unknown"}</span>;
  const tags = {
    gpu: ["tag tag-good", "Fits in VRAM"],
    split: ["tag tag-warn", "GPU and memory"],
    cpu: ["tag", "Processor"],
    too_big: ["tag tag-bad", "Too large"],
  } as const;
  const [className, label] = tags[model.fit.verdict];
  return <span className={className}>{label}</span>;
}

function Details({ model, missing }: { model: Model; missing: boolean }) {
  const queries = useQueryClient();
  const [removing, setRemoving] = useState(false);
  const [deleteFiles, setDeleteFiles] = useState(false);
  const endpoints = useQuery({
    queryKey: ["endpoints"],
    queryFn: () => get<Endpoint[]>("/api/endpoints"),
    enabled: model.format === "remote",
  });
  const refresh = () => queries.invalidateQueries({ queryKey: ["models"] });
  const change = useMutation({
    mutationFn: (variant: Variant) =>
      patch(`/api/models/${model.id}`, {
        variant_override: variant === model.detected_variant ? "detected" : variant,
      }),
    onSuccess: refresh,
  });
  const forget = useMutation({
    mutationFn: () => remove(`/api/models/${model.id}?delete_files=${deleteFiles}`),
    onSuccess: async () => {
      go("models");
      await refresh();
    },
  });
  const server = endpoints.data?.find((e) => e.id === model.endpoint_id);

  return (
    <aside className="panel details" aria-label={model.name}>
      <h2>{model.name}</h2>
      {missing && (
        <Notice tone="error">
          The files are not where they were. If they are on a network drive, connect it. Otherwise add the model again from
          its new place.
        </Notice>
      )}
      {model.fit && (
        <p className="lead">
          {model.fit.headline}. {model.fit.detail}
        </p>
      )}
      {model.issues.map((issue) => (
        <Notice key={issue.text} tone="warning">
          {issue.text}
        </Notice>
      ))}
      <div className="details-actions">
        <Button onClick={() => go(`playground/${model.id}`)}>Try it in the playground</Button>
        <Button onClick={() => go(`benchmark/${model.id}`)}>Benchmark it</Button>
      </div>
      <Facts
        rows={[
          ["Architecture", model.architecture],
          ["Parameters", model.param_count === null ? null : `${parameters(model.param_count)} (${tokens(model.param_count)})`],
          ["Precision", model.quantization],
          ["Context length", model.context_length === null ? null : `${tokens(model.context_length)} tokens`],
          ["License", model.license ?? "Not stated in the files"],
          ["Tokenizer", model.tokenizer],
          ["File size", model.size_bytes === null ? null : fileSize(model.size_bytes)],
          [
            "Memory needed",
            model.fit && `about ${memory(model.fit.estimate.total)} at ${tokens(model.fit.context)} tokens of context`,
          ],
          ["Repository", model.repo_id],
          ["Revision", model.revision && <code>{model.revision.slice(0, 12)}</code>],
          [model.format === "remote" ? "Server" : "Location", server ? `${server.name}, ${server.base_url}` : <code>{model.location}</code>],
        ]}
      />
      <div className="field">
        <span className="field-label">Kind of model</span>
        <Segmented
          label="Kind of model"
          value={model.variant}
          options={[
            { value: "base", label: "Base" },
            { value: "instruct", label: "Instruct" },
          ]}
          onChange={(value) => change.mutate(value)}
        />
        <p className="field-hint">
          {model.variant_override ? "Set by you. " : ""}Detected as {variantLabel[model.detected_variant].toLowerCase()}:{" "}
          {model.variant_reason}
        </p>
      </div>
      <ErrorNotice error={change.error} />
      <Button kind="danger" onClick={() => setRemoving(true)}>
        Remove from library
      </Button>
      {removing && (
        <Confirm
          title={`Remove ${model.name}?`}
          action={deleteFiles ? "Remove and delete files" : "Remove"}
          busy={forget.isPending}
          onConfirm={() => forget.mutate()}
          onClose={() => setRemoving(false)}
        >
          <p>Finished benchmark runs keep their results.</p>
          {model.managed ? (
            <label className="check">
              <input type="checkbox" checked={deleteFiles} onChange={(e) => setDeleteFiles(e.target.checked)} />
              <span>
                Also delete the downloaded files ({fileSize(model.size_bytes)}). This can’t be undone.
              </span>
            </label>
          ) : (
            model.format !== "remote" && <p>The files stay where they are.</p>
          )}
          <ErrorNotice error={forget.error} />
        </Confirm>
      )}
    </aside>
  );
}
