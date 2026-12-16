// Every way to add a model: Hugging Face, files on disk or a network drive, other programs, and servers.

import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useState } from "react";
import { get, inDesktopApp, pickPath, post, remove } from "../lib/api";
import { fileSize, parameters } from "../lib/format";
import type { Endpoint, FoundModel, HubRepo, Place } from "../lib/types";
import { Button, Dialog, ErrorNotice, Field, Notice, Segmented, Select, TextInput } from "./ui";

type Way = "hub" | "files" | "found" | "server";

export function AddModel({ onClose }: { onClose: () => void }) {
  const [way, setWay] = useState<Way>("hub");
  return (
    <Dialog title="Add models" onClose={onClose} wide>
      <Segmented<Way>
        label="Where from"
        value={way}
        onChange={setWay}
        options={[
          { value: "hub", label: "Hugging Face" },
          { value: "files", label: "Files and folders" },
          { value: "found", label: "Other programs" },
          { value: "server", label: "Server" },
        ]}
      />
      {way === "hub" && <FromHub onClose={onClose} />}
      {way === "files" && <FromFiles onClose={onClose} />}
      {way === "found" && <FromPrograms onClose={onClose} />}
      {way === "server" && <FromServer onClose={onClose} />}
    </Dialog>
  );
}

// -- Hugging Face -------------------------------------------------------------------------------------

const SUGGESTIONS = ["HuggingFaceTB/SmolLM3-3B-Base", "Qwen/Qwen3-4B-Base"];

function FromHub({ onClose }: { onClose: () => void }) {
  const queries = useQueryClient();
  const [reference, setReference] = useState("");
  const look = useMutation({
    mutationFn: (text: string) => get<HubRepo>(`/api/hub?reference=${encodeURIComponent(text)}`),
  });
  const start = useMutation({
    mutationFn: (choice: string) => post("/api/downloads", { reference: `${look.data!.repo_id}@${look.data!.revision}`, choice }),
    onSuccess: async () => {
      await queries.invalidateQueries({ queryKey: ["downloads"] });
      onClose();
    },
  });
  const repo = look.data;

  return (
    <div className="stack">
      <form
        className="inline-form"
        onSubmit={(event) => {
          event.preventDefault();
          if (reference.trim()) look.mutate(reference);
        }}
      >
        <Field label="Repository or address">
          {(id) => (
            <TextInput
              id={id}
              value={reference}
              placeholder="owner/name"
              data-first
              onChange={(e) => setReference(e.target.value)}
            />
          )}
        </Field>
        <Button type="submit" kind={repo ? "plain" : "primary"} disabled={!reference.trim() || look.isPending}>
          {look.isPending ? "Looking" : "Look up"}
        </Button>
      </form>
      {!repo && !look.isPending && (
        <p className="suggest">
          Try{" "}
          {SUGGESTIONS.map((name, i) => (
            <span key={name}>
              {i > 0 && " or "}
              <button
                type="button"
                className="link"
                onClick={() => {
                  setReference(name);
                  look.mutate(name);
                }}
              >
                {name}
              </button>
            </span>
          ))}
          .
        </p>
      )}
      <ErrorNotice error={look.error ?? start.error} />
      {repo && (
        <>
          <p>
            <strong>{repo.repo_id}</strong>, license {repo.license ?? "not stated"}
            {repo.param_count !== null && `, ${parameters(repo.param_count)} parameters`}, revision{" "}
            <code>{repo.revision.slice(0, 8)}</code>.
          </p>
          {!repo.license && (
            <Notice tone="warning">The repository doesn’t state a license, so check whether you may use it.</Notice>
          )}
          {repo.gated && (
            <Notice>This model is gated. Accept its terms on huggingface.co and add your token in Settings first.</Notice>
          )}
          {repo.custom_code && (
            <Notice tone="warning">
              This repository includes its own Python code. Model Lab never runs it, so the original weights may not load.
            </Notice>
          )}
          <ul className="choices">
            {repo.choices.map((choice) => (
              <li key={choice.key}>
                <div>
                  <strong>{choice.label}</strong>
                  <span>
                    {choice.format === "gguf" ? "GGUF for llama.cpp" : "Safetensors for PyTorch"}, {choice.files.length}{" "}
                    {choice.files.length === 1 ? "file" : "files"}
                  </span>
                </div>
                <span className="num">{fileSize(choice.size)}</span>
                <Button disabled={start.isPending} onClick={() => start.mutate(choice.key)}>
                  Download
                </Button>
              </li>
            ))}
          </ul>
          <p className="field-hint">
            Only the model, its tokenizer and its license are downloaded. The whole repository is {fileSize(repo.total_bytes)}.
          </p>
        </>
      )}
    </div>
  );
}

// -- files --------------------------------------------------------------------------------------------

function FromFiles({ onClose }: { onClose: () => void }) {
  const [path, setPath] = useState("");
  const look = useMutation({ mutationFn: (text: string) => post<FoundModel[]>("/api/models/scan", { path: text }) });
  const browse = async (directory: boolean) => {
    const picked = await pickPath(directory);
    if (picked) {
      setPath(picked);
      look.mutate(picked);
    }
  };
  return (
    <div className="stack">
      <form
        className="inline-form"
        onSubmit={(event) => {
          event.preventDefault();
          if (path.trim()) look.mutate(path);
        }}
      >
        <Field label="File or folder" hint="Network paths such as \\nas\models work too. Folders are searched for GGUF and safetensors models.">
          {(id) => (
            <TextInput id={id} value={path} placeholder="D:\Models" autoFocus onChange={(e) => setPath(e.target.value)} />
          )}
        </Field>
        {inDesktopApp && (
          <>
            <Button onClick={() => browse(true)}>Choose folder</Button>
            <Button onClick={() => browse(false)}>Choose file</Button>
          </>
        )}
        <Button type="submit" kind={look.data ? "plain" : "primary"} disabled={!path.trim() || look.isPending}>
          {look.isPending ? "Searching" : "Search"}
        </Button>
      </form>
      <ErrorNotice error={look.error} />
      {look.data && <PickFound key={path} items={look.data} source="local" onClose={onClose} />}
    </div>
  );
}

function PickFound(props: { items: FoundModel[]; source: string; onClose: () => void; keepNames?: boolean }) {
  const queries = useQueryClient();
  const fresh = props.items.filter((i) => !i.imported);
  const [chosen, setChosen] = useState(() => new Set(fresh.length <= 8 ? fresh.map((i) => i.path) : []));
  const add = useMutation({
    mutationFn: () =>
      post<{ imported: unknown[]; failed: { path: string; error: string }[] }>("/api/models/import", {
        paths: [...chosen],
        source: props.source,
        names: props.keepNames ? Object.fromEntries(props.items.map((i) => [i.path, i.name])) : {},
      }),
    onSuccess: async (result) => {
      await queries.invalidateQueries({ queryKey: ["models"] });
      if (result.failed.length === 0) props.onClose();
    },
  });
  const toggle = (path: string) => {
    const next = new Set(chosen);
    if (!next.delete(path)) next.add(path);
    setChosen(next);
  };
  return (
    <>
      <ul className="choices">
        {props.items.map((item) => (
          <li key={item.path}>
            <label className="check">
              <input
                type="checkbox"
                disabled={item.imported}
                checked={item.imported || chosen.has(item.path)}
                onChange={() => toggle(item.path)}
              />
              <span>
                <strong>{item.name}</strong>
                <code>{item.path}</code>
              </span>
            </label>
            <span className="num">{item.imported ? "Already added" : fileSize(item.size_bytes)}</span>
          </li>
        ))}
      </ul>
      {add.data?.failed.map((f) => (
        <Notice key={f.path} tone="error">
          {f.error}
        </Notice>
      ))}
      <ErrorNotice error={add.error} />
      <div className="dialog-actions">
        <Button kind="primary" disabled={chosen.size === 0 || add.isPending} onClick={() => add.mutate()}>
          {add.isPending ? "Reading files" : `Add ${chosen.size} ${chosen.size === 1 ? "model" : "models"}`}
        </Button>
      </div>
    </>
  );
}

// -- other programs -----------------------------------------------------------------------------------

function FromPrograms({ onClose }: { onClose: () => void }) {
  const places = useQuery({ queryKey: ["places"], queryFn: () => get<Place[]>("/api/models/discover"), staleTime: 0 });
  if (places.isPending) return <p className="stack">Looking through the Hugging Face cache, LM Studio and Ollama.</p>;
  if (!places.data) return <ErrorNotice error={places.error} />;
  const filled = places.data.filter((p) => p.items.length > 0);
  return (
    <div className="stack">
      {filled.length === 0 && (
        <p>No models from the Hugging Face cache, LM Studio or Ollama were found in their usual folders.</p>
      )}
      {filled.map((place) => (
        <section key={place.key}>
          <h3>{place.label}</h3>
          <p className="field-hint">
            Found in <code>{place.root}</code>. The files are used where they are.
          </p>
          <PickFound items={place.items} source={place.key} keepNames={place.key === "ollama"} onClose={onClose} />
        </section>
      ))}
    </div>
  );
}

// -- servers ------------------------------------------------------------------------------------------

const KINDS = [
  { value: "lmstudio", label: "LM Studio", address: "http://127.0.0.1:1234" },
  { value: "ollama", label: "Ollama", address: "http://127.0.0.1:11434" },
  { value: "llama_server", label: "llama.cpp server", address: "http://127.0.0.1:8080" },
  { value: "openai", label: "OpenAI-compatible server", address: "" },
] as const;

function FromServer({ onClose }: { onClose: () => void }) {
  const queries = useQueryClient();
  const endpoints = useQuery({ queryKey: ["endpoints"], queryFn: () => get<Endpoint[]>("/api/endpoints") });
  const [kind, setKind] = useState<Endpoint["kind"]>("lmstudio");
  const [address, setAddress] = useState<string>(KINDS[0].address);
  const [key, setKey] = useState("");
  const [allow, setAllow] = useState(false);
  const [open, setOpen] = useState<string | null>(null);
  const label = KINDS.find((k) => k.value === kind)!.label;
  const connect = useMutation({
    mutationFn: () =>
      post<Endpoint>("/api/endpoints", { name: label, kind, base_url: address, key: key || null, external_ok: allow }),
    onSuccess: async (endpoint) => {
      setKey("");
      setOpen(endpoint.id);
      await queries.invalidateQueries({ queryKey: ["endpoints"] });
    },
  });
  const forget = useMutation({
    mutationFn: (id: string) => remove(`/api/endpoints/${id}`),
    onSuccess: () => queries.invalidateQueries({ queryKey: ["endpoints"] }),
  });

  return (
    <div className="stack">
      {endpoints.data?.map((endpoint) => (
        <section key={endpoint.id} className="server">
          <header>
            <div>
              <strong>{endpoint.name}</strong> <code>{endpoint.base_url}</code>
              {endpoint.external && <span className="tag tag-warn">Outside your network</span>}
            </div>
            <Button kind="quiet" onClick={() => setOpen(open === endpoint.id ? null : endpoint.id)}>
              {open === endpoint.id ? "Hide models" : "Show models"}
            </Button>
            <Button kind="quiet" onClick={() => forget.mutate(endpoint.id)}>
              Disconnect and remove its models
            </Button>
          </header>
          {open === endpoint.id && <ServerModels endpoint={endpoint} onClose={onClose} />}
        </section>
      ))}
      <form
        className="stack"
        onSubmit={(event) => {
          event.preventDefault();
          connect.mutate();
        }}
      >
        <div className="inline-form">
          <Field label="Program">
            {(id) => (
              <Select
                id={id}
                value={kind}
                onChange={(e) => {
                  const next = KINDS.find((k) => k.value === e.target.value)!;
                  setKind(next.value);
                  setAddress(next.address);
                }}
              >
                {KINDS.map((k) => (
                  <option key={k.value} value={k.value}>
                    {k.label}
                  </option>
                ))}
              </Select>
            )}
          </Field>
          <Field label="Address">
            {(id) => (
              <TextInput id={id} value={address} placeholder="http://127.0.0.1:1234" onChange={(e) => setAddress(e.target.value)} />
            )}
          </Field>
          <Field label="API key, if it needs one">
            {(id) => <TextInput id={id} type="password" value={key} onChange={(e) => setKey(e.target.value)} />}
          </Field>
        </div>
        <label className="check">
          <input type="checkbox" checked={allow} onChange={(e) => setAllow(e.target.checked)} />
          <span>Allow an address outside my network. Prompts and answers are then sent there, and the provider may charge for them.</span>
        </label>
        <ErrorNotice error={connect.error ?? forget.error} />
        <div className="dialog-actions">
          <Button type="submit" kind="primary" disabled={!address.trim() || connect.isPending}>
            Connect
          </Button>
        </div>
      </form>
    </div>
  );
}

interface Offered {
  location: string;
  name: string;
  quantization?: string | null;
  imported: boolean;
}

function ServerModels({ endpoint, onClose }: { endpoint: Endpoint; onClose: () => void }) {
  const queries = useQueryClient();
  const offered = useQuery({
    queryKey: ["endpoints", endpoint.id, "models"],
    queryFn: () => get<Offered[]>(`/api/endpoints/${endpoint.id}/models`),
    retry: false,
    staleTime: 0,
  });
  const [chosen, setChosen] = useState<string[]>([]);
  const add = useMutation({
    mutationFn: () => post(`/api/endpoints/${endpoint.id}/models`, { locations: chosen }),
    onSuccess: async () => {
      await queries.invalidateQueries({ queryKey: ["models"] });
      onClose();
    },
  });
  if (offered.isPending) return <p>Asking the server for its models.</p>;
  if (!offered.data) return <ErrorNotice error={offered.error} />;
  return (
    <>
      {offered.data.length === 0 && <p>The server answered but offers no models right now.</p>}
      <ul className="choices">
        {offered.data.map((model) => (
          <li key={model.location}>
            <label className="check">
              <input
                type="checkbox"
                disabled={model.imported}
                checked={model.imported || chosen.includes(model.location)}
                onChange={(e) =>
                  setChosen(e.target.checked ? [...chosen, model.location] : chosen.filter((c) => c !== model.location))
                }
              />
              <span>
                <strong>{model.name}</strong>
              </span>
            </label>
            <span>{model.imported ? "Already added" : model.quantization}</span>
          </li>
        ))}
      </ul>
      <ErrorNotice error={add.error} />
      <div className="dialog-actions">
        <Button kind="primary" disabled={chosen.length === 0 || add.isPending} onClick={() => add.mutate()}>
          Add {chosen.length} {chosen.length === 1 ? "model" : "models"}
        </Button>
      </div>
    </>
  );
}
