import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useState } from "react";
import { CppRuntimeNotice, EngineInstall } from "../components/EngineInstall";
import { Button, Confirm, ErrorNotice, Facts, Field, PageHead, Segmented, TextInput } from "../components/ui";
import { get, inDesktopApp, patch, pickPath, post, put, remove } from "../lib/api";
import { fileSize } from "../lib/format";
import type { AppSettings, Status } from "../lib/types";

export function SettingsPage() {
  const queries = useQueryClient();
  const settings = useQuery({ queryKey: ["settings"], queryFn: () => get<AppSettings>("/api/settings") });
  const status = useQuery({ queryKey: ["status"], queryFn: () => get<Status>("/api/status") });
  const refresh = async () => {
    await queries.invalidateQueries({ queryKey: ["settings"] });
    await queries.invalidateQueries({ queryKey: ["status"] });
  };
  const change = useMutation({
    mutationFn: (changes: Partial<AppSettings>) => patch<AppSettings>("/api/settings", changes),
    onSuccess: refresh,
  });
  if (!settings.data || !status.data) return <ErrorNotice error={settings.error ?? status.error} />;
  const { runtime, pytorch } = status.data;

  return (
    <>
      <PageHead title="Settings" />
      <ErrorNotice error={change.error} />
      <CppRuntimeNotice hardware={status.data.hardware} />

      <section className="panel settings">
        <h2>Appearance</h2>
        <Segmented
          label="Theme"
          value={settings.data.theme}
          onChange={(theme) => change.mutate({ theme })}
          options={[
            { value: "dark", label: "Dark" },
            { value: "light", label: "Light" },
            { value: "system", label: "Follow the system" },
          ]}
        />
      </section>

      <section className="panel settings">
        <h2>Models folder</h2>
        <p>New downloads go here. Models you already have stay where they are.</p>
        <PathSetting
          key={settings.data.effective_models_dir}
          label="Folder"
          value={settings.data.effective_models_dir}
          directory
          onSave={(models_dir) => change.mutate({ models_dir })}
        />
      </section>

      <section className="panel settings">
        <h2>llama.cpp</h2>
        {runtime.installed ? (
          <Facts
            rows={[
              ["Version", runtime.version ?? "unknown"],
              ["Program", <code>{runtime.path}</code>],
              [
                "Chosen because",
                { settings: "you picked it here", installed: "Model Lab installed it", path: "it is on this computer’s PATH" }[
                  runtime.origin ?? "installed"
                ],
              ],
            ]}
          />
        ) : (
          <EngineInstall engine="llama.cpp" status={status.data} />
        )}
        {runtime.installed && !runtime.is_recommended && runtime.recommended && (
          <div className="stack">
            <h3>Recommended for this computer</h3>
            <EngineInstall engine="llama.cpp" status={status.data} />
            {runtime.origin === "settings" && <p className="field-hint">Your own build below stays in use until you clear its path.</p>}
          </div>
        )}
        <details>
          <summary>Use your own build</summary>
          <PathSetting
            key={settings.data.llama_server_path ?? "none"}
            label="Path of llama-server"
            value={settings.data.llama_server_path ?? ""}
            onSave={(llama_server_path) => change.mutate({ llama_server_path: llama_server_path || null })}
          />
        </details>
      </section>

      <section className="panel settings">
        <h2>PyTorch</h2>
        <p>Runs the original weights from Hugging Face (safetensors). GGUF files don’t need it.</p>
        {pytorch.origin ? (
          <>
            <Facts
              rows={[
                ["PyTorch", pytorch.versions.torch],
                ["Transformers", pytorch.versions.transformers],
              ]}
            />
            {pytorch.origin === "installed" && <RemovePyTorch size={pytorch.recommended?.disk ?? 0} onDone={refresh} />}
          </>
        ) : (
          <EngineInstall engine="pytorch" status={status.data} />
        )}
      </section>

      <section className="panel settings">
        <h2>Hugging Face token</h2>
        <p>
          Only needed for gated or private models.{" "}
          {status.data.key_store.persistent
            ? `It is kept in this computer’s credential store (${status.data.key_store.name}), never in a file.`
            : "This computer has no secure credential store, so a token is only kept until you close the app."}
        </p>
        <TokenSetting saved={settings.data.has_hf_token} onChange={refresh} />
      </section>

      <section className="panel settings">
        <h2>About</h2>
        <Facts
          rows={[
            ["Version", status.data.version],
            ["License", "Apache 2.0. It doesn’t cover the CAS name and logo."],
            ["Data folder", <code>{status.data.data_dir}</code>],
            ["Privacy", "No account, no telemetry. Model Lab only goes online when you download something, or use a server you added."],
          ]}
        />
        <div className="button-row">
          <Button onClick={() => void post("/api/open/data")}>Open the data folder</Button>
          <Button onClick={() => void post("/api/open/logs")}>Open the logs</Button>
          <Button kind="quiet" onClick={() => void post("/api/open/website")}>
            Common Adaptive Systems website
          </Button>
        </div>
      </section>
    </>
  );
}

function RemovePyTorch({ size, onDone }: { size: number; onDone: () => Promise<void> }) {
  const [asking, setAsking] = useState(false);
  const removal = useMutation({
    mutationFn: () => remove("/api/install/pytorch"),
    onSuccess: async () => {
      setAsking(false);
      await onDone();
    },
  });
  return (
    <>
      <Button kind="danger" onClick={() => setAsking(true)}>
        Remove PyTorch
      </Button>
      {asking && (
        <Confirm
          title="Remove PyTorch?"
          action="Remove"
          busy={removal.isPending}
          onConfirm={() => removal.mutate()}
          onClose={() => setAsking(false)}
        >
          <p>
            This frees {fileSize(size)}. Models in safetensors format stay in the library, but can’t run until you install it
            again.
          </p>
          <ErrorNotice error={removal.error} />
        </Confirm>
      )}
    </>
  );
}

function PathSetting(props: { label: string; value: string; directory?: boolean; onSave: (path: string) => void }) {
  const [path, setPath] = useState(props.value);
  return (
    <form
      className="inline-form"
      onSubmit={(event) => {
        event.preventDefault();
        props.onSave(path.trim());
      }}
    >
      <Field label={props.label}>{(id) => <TextInput id={id} value={path} onChange={(e) => setPath(e.target.value)} />}</Field>
      {inDesktopApp && props.directory && (
        <Button onClick={async () => setPath((await pickPath(true)) ?? path)}>Choose folder</Button>
      )}
      <Button type="submit" disabled={path.trim() === props.value}>
        Save
      </Button>
    </form>
  );
}

function TokenSetting({ saved, onChange }: { saved: boolean; onChange: () => Promise<void> }) {
  const [token, setToken] = useState("");
  const store = useMutation({
    mutationFn: (value: string) => put("/api/settings/hf-token", { token: value }),
    onSuccess: async () => {
      setToken("");
      await onChange();
    },
  });
  return (
    <form
      className="inline-form"
      onSubmit={(event) => {
        event.preventDefault();
        store.mutate(token);
      }}
    >
      <Field label={saved ? "A token is saved. Enter a new one to replace it" : "Token"}>
        {(id) => <TextInput id={id} type="password" value={token} onChange={(e) => setToken(e.target.value)} />}
      </Field>
      <Button type="submit" disabled={!token.trim() || store.isPending}>
        Save token
      </Button>
      {saved && (
        <Button kind="danger" disabled={store.isPending} onClick={() => store.mutate("")}>
          Delete token
        </Button>
      )}
      <ErrorNotice error={store.error} />
    </form>
  );
}
