import { useMutation, useQuery } from "@tanstack/react-query";
import { useEffect, useRef, useState, type ReactNode } from "react";
import { MissingEngines } from "../components/EngineInstall";
import { Numbers, SamplingFields, START } from "../components/Sampling";
import { Button, ErrorNotice, Field, Notice, PageHead, Segmented, Select } from "../components/ui";
import { generate, get, post, saveFile } from "../lib/api";
import { missingEngines } from "../lib/engines";
import { deviceName, memory, milliseconds, speed, tokens } from "../lib/format";
import { currentCard, useLive } from "../lib/live";
import type { Completion, EngineStatus, Model, Status } from "../lib/types";

interface Turn {
  role: "user" | "assistant";
  content: string;
  numbers?: Completion;
}

export function Playground({ route }: { route: string[] }) {
  const models = useQuery({ queryKey: ["models"], queryFn: () => get<Model[]>("/api/models") });
  const status = useQuery({ queryKey: ["status"], queryFn: () => get<Status>("/api/status") });
  const engine = useLive((s) => s.engine);
  const gpu = useLive(currentCard);
  const [wanted, setWanted] = useState(route[1] ?? engine?.model?.id ?? "");
  const [context, setContext] = useState(4096);
  const [options, setOptions] = useState(START);
  const [system, setSystem] = useState("");
  const [turns, setTurns] = useState<Turn[]>([]);
  const [draft, setDraft] = useState("");
  const [raw, setRaw] = useState("The three laws of robotics are");
  const [rawNumbers, setRawNumbers] = useState<Completion | null>(null);
  const undo = useRef<string | null>(null);
  const [problem, setProblem] = useState<unknown>(null);
  const [busy, setBusy] = useState(false);
  const [pace, heard] = usePace(busy);

  const model = models.data?.find((m) => m.id === wanted);
  const chosen = model ? [model] : [];
  const ready = engine?.model?.id === wanted && engine.busy_with === null;
  const loading = engine?.state === "loading" && engine.busy_with === null;
  const canChat = model?.has_chat_template ?? false;
  // Base models get raw completion unless the user asks for chat, even when they ship a chat template.
  const [mode, setMode] = useState<"raw" | "chat" | null>(null);
  const effective = mode ?? (model && canChat && model.variant === "instruct" ? "chat" : "raw");

  const load = useMutation({
    mutationFn: () => post<EngineStatus>("/api/engine/load", { model_id: wanted, context }),
    onMutate: () => setProblem(null),
  });
  const unload = useMutation({ mutationFn: () => post("/api/engine/unload") });
  const save = useMutation({
    mutationFn: () =>
      saveFile("/api/conversation/export", `conversation-${new Date().toISOString().slice(0, 10)}.md`, {
        format: "md",
        model: model?.name ?? "Model",
        system,
        settings: options,
        turns: turns.map(({ role, content }) => ({ role, content })),
      }),
  });

  async function send(history: Turn[]) {
    setTurns([...history, { role: "assistant", content: "" }]);
    setDraft("");
    await run(async () => {
      let text = "";
      const numbers = await generate(
        {
          mode: "chat",
          messages: [...(system.trim() ? [{ role: "system" as const, content: system }] : []), ...history],
          ...options,
        },
        (piece) => {
          text += piece;
          heard();
          setTurns([...history, { role: "assistant", content: text }]);
        },
      );
      setTurns([...history, { role: "assistant", content: numbers.text, numbers }]);
    });
  }

  async function complete() {
    const before = raw;
    undo.current = before;
    setRawNumbers(null);
    await run(async () => {
      let text = before;
      setRawNumbers(
        await generate({ mode: "raw", prompt: before, ...options }, (piece) => {
          text += piece;
          heard();
          setRaw(text);
        }),
      );
    });
  }

  async function run(job: () => Promise<void>) {
    setBusy(true);
    setProblem(null);
    try {
      await job();
    } catch (error) {
      setProblem(error);
      setTurns((now) => (now.at(-1)?.role === "assistant" && now.at(-1)?.content === "" ? now.slice(0, -1) : now));
    } finally {
      setBusy(false);
    }
  }

  const stop = () => post("/api/engine/cancel");

  if (!models.data) return <ErrorNotice error={models.error} />;
  return (
    <>
      <PageHead title="Model Playground" />
      <div className="play-load">
        <Field label="Model">
          {(id) => (
            <Select
              id={id}
              value={wanted}
              onChange={(e) => {
                setWanted(e.target.value);
                setMode(null);
              }}
            >
              <option value="" disabled>
                Choose a model
              </option>
              {models.data.map((m) => (
                <option key={m.id} value={m.id}>
                  {m.name} {m.quantization}
                </option>
              ))}
            </Select>
          )}
        </Field>
        <Field label="Context">
          {(id) => (
            <Select id={id} value={context} onChange={(e) => setContext(Number(e.target.value))}>
              {[2048, 4096, 8192, 16384, 32768, 65536, 131072]
                .filter((n) => n <= (model?.context_length ?? Infinity) || n === 2048)
                .map((n) => (
                  <option key={n} value={n}>
                    {tokens(n)} tokens
                  </option>
                ))}
            </Select>
          )}
        </Field>
        {ready ? (
          <Button disabled={busy || unload.isPending} onClick={() => unload.mutate()}>
            Unload
          </Button>
        ) : loading ? (
          <Button onClick={stop}>Stop loading</Button>
        ) : (
          <Button
            kind="primary"
            disabled={!wanted || load.isPending || missingEngines(chosen, status.data).length > 0}
            onClick={() => load.mutate()}
          >
            Load model
          </Button>
        )}
        <p className="play-state">
          {ready && engine.report
            ? [
                `${engine.report.engine} ${deviceName(engine.report.settings.device)}`,
                `loaded in ${milliseconds(engine.report.load_ms)}`,
                String(engine.report.settings.device).startsWith("cuda") && gpu?.vram_used != null
                  ? `VRAM ${memory(gpu.vram_used)}`
                  : engine.report.memory.process_ram && `${memory(engine.report.memory.process_ram)} of memory`,
              ]
                .filter(Boolean)
                .join(", ")
            : loading
              ? `Loading ${engine.loading}. Large models on a network drive can take a few minutes.`
              : model?.fit?.headline}
        </p>
      </div>
      <MissingEngines models={chosen} status={status.data} />
      <ErrorNotice error={load.error ?? unload.error ?? save.error ?? problem} />
      {save.data && <Notice>Saved to {save.data}.</Notice>}
      {ready && engine.report?.notes.map((note) => <Notice key={note}>{note}</Notice>)}

      <div className="play">
        <section className="play-main">
          <Segmented
            label="Mode"
            value={effective}
            onChange={setMode}
            disabled={busy}
            options={[
              { value: "raw", label: "Raw completion" },
              { value: "chat", label: "Chat" },
            ]}
          />
          {effective === "raw" ? (
            <>
              <textarea
                className="raw"
                aria-label="Text to continue"
                value={raw}
                readOnly={busy}
                spellCheck={false}
                onChange={(e) => setRaw(e.target.value)}
              />
              <div className="play-actions">
                {busy ? (
                  <Button onClick={stop}>Stop</Button>
                ) : (
                  <Button kind="primary" disabled={!ready || !raw} onClick={complete}>
                    Continue this text
                  </Button>
                )}
                {!busy && rawNumbers && undo.current !== null && (
                  <Button kind="quiet" onClick={() => { setRaw(undo.current!); setRawNumbers(null); }}>
                    Undo
                  </Button>
                )}
                {pace ?? <Numbers value={rawNumbers} />}
              </div>
            </>
          ) : (
            <>
              {model && !canChat && (
                <Notice tone="warning">This model has no chat template, so it can only continue raw text.</Notice>
              )}
              {model && canChat && model.variant === "base" && (
                <Notice>This is a base model. It ships a chat template but was not trained to follow it.</Notice>
              )}
              <div className="turns">
                {turns.map((turn, i) => (
                  <article key={i} className={`turn turn-${turn.role}`}>
                    <h3>{turn.role === "user" ? "You" : (engine?.model?.name ?? "Model")}</h3>
                    <div className="turn-text">
                      {turn.content}
                      {busy && i === turns.length - 1 && <span className="caret" />}
                    </div>
                    <Numbers value={turn.numbers ?? null} />
                  </article>
                ))}
                {turns.length === 0 && (
                  <p className="turns-empty">{ready ? "Write the first message." : "Load a model and write the first message."}</p>
                )}
              </div>
              <form
                className="composer"
                onSubmit={(event) => {
                  event.preventDefault();
                  if (draft.trim() && ready && !busy) void send([...turns, { role: "user", content: draft.trim() }]);
                }}
              >
                <textarea
                  aria-label="Message"
                  value={draft}
                  rows={3}
                  onChange={(e) => setDraft(e.target.value)}
                  onKeyDown={(e) => {
                    if (e.key === "Enter" && !e.shiftKey) {
                      e.preventDefault();
                      e.currentTarget.form!.requestSubmit();
                    }
                  }}
                />
                <div className="play-actions">
                  {busy ? (
                    <>
                      <Button onClick={stop}>Stop</Button>
                      {pace}
                    </>
                  ) : (
                    <Button type="submit" kind="primary" disabled={!ready || !draft.trim() || !canChat}>
                      Send
                    </Button>
                  )}
                  {!busy && turns.at(-1)?.role === "assistant" && (
                    <Button kind="quiet" disabled={!ready} onClick={() => void send(turns.slice(0, -1))}>
                      Regenerate
                    </Button>
                  )}
                  {!busy && turns.length > 0 && (
                    <>
                      <Button kind="quiet" disabled={save.isPending} onClick={() => save.mutate()}>
                        Save as file
                      </Button>
                      <Button kind="quiet" onClick={() => setTurns([])}>
                        Clear
                      </Button>
                    </>
                  )}
                </div>
              </form>
            </>
          )}
        </section>

        <aside className="panel play-options" aria-label="Generation settings">
          {effective === "chat" && (
            <Field label="System prompt">
              {(id) => <textarea id={id} className="input" rows={3} value={system} onChange={(e) => setSystem(e.target.value)} />}
            </Field>
          )}
          <SamplingFields value={options} onChange={setOptions} />
          <Button kind="quiet" onClick={() => setOptions(START)}>
            Reset
          </Button>
        </aside>
      </div>
    </>
  );
}

/** The speed while a model writes. Engines send about one piece of text per token, and the exact count comes at the end. */
function usePace(busy: boolean): [ReactNode, () => void] {
  const first = useRef(0);
  const pieces = useRef(0);
  const [perSecond, setPerSecond] = useState<number | null>(null);
  useEffect(() => {
    if (busy) return;
    pieces.current = 0;
    setPerSecond(null);
  }, [busy]);
  const heard = () => {
    const now = performance.now();
    if (pieces.current++ === 0) first.current = now;
    const seconds = (now - first.current) / 1000;
    if (seconds > 0.4) setPerSecond((pieces.current - 1) / seconds);
  };
  return [busy && perSecond !== null ? <p className="numbers">about {speed(perSecond)}</p> : null, heard];
}
