// The connection to the evaluation backend on this computer.

import type { Completion, GenerateBody } from "./types";

export interface Connection {
  base: string;
  key: string;
}

let connection: Connection | null = null;

export class ApiError extends Error {}

export const inDesktopApp = "__TAURI_INTERNALS__" in window;

/** Find the backend: from the desktop app, or from the address when running in a browser. */
export async function connect(): Promise<void> {
  if (inDesktopApp) {
    const { invoke } = await import("@tauri-apps/api/core");
    const { port, key } = await invoke<{ port: number; key: string }>("backend");
    connection = { base: `http://127.0.0.1:${port}`, key };
    return;
  }
  const fromAddress = new URLSearchParams(location.hash.slice(1)).get("key");
  if (fromAddress) {
    sessionStorage.setItem("modellab.key", fromAddress);
    history.replaceState(null, "", location.pathname + "#/");
  }
  const key = fromAddress ?? sessionStorage.getItem("modellab.key");
  if (!key) {
    throw new ApiError("Start CAS Model Lab first. This page needs the key that it creates.");
  }
  const base = import.meta.env.DEV ? (import.meta.env.VITE_BACKEND as string) : location.origin;
  connection = { base, key };
}

async function request(method: string, path: string, body?: unknown): Promise<Response> {
  if (!connection) throw new ApiError("Model Lab is still starting.");
  let response: Response;
  try {
    response = await fetch(connection.base + path, {
      method,
      headers: {
        Authorization: `Bearer ${connection.key}`,
        ...(body === undefined ? {} : { "Content-Type": "application/json" }),
      },
      body: body === undefined ? undefined : JSON.stringify(body),
    });
  } catch {
    throw new ApiError("The evaluation backend isn't answering. Restart CAS Model Lab.");
  }
  if (!response.ok) throw new ApiError(await explain(response));
  return response;
}

async function explain(response: Response): Promise<string> {
  try {
    const { detail } = (await response.json()) as { detail?: unknown };
    if (typeof detail === "string") return detail;
    if (Array.isArray(detail) && detail[0]?.msg) return String(detail[0].msg);
  } catch {
    // fall through to the generic message
  }
  return `The evaluation backend reported error ${response.status}.`;
}

export const get = async <T>(path: string): Promise<T> => (await request("GET", path)).json();
export const post = async <T>(path: string, body: unknown = {}): Promise<T> =>
  (await request("POST", path, body)).json();
export const patch = async <T>(path: string, body: unknown): Promise<T> =>
  (await request("PATCH", path, body)).json();
export const put = async <T>(path: string, body: unknown): Promise<T> =>
  (await request("PUT", path, body)).json();
export const remove = async <T>(path: string): Promise<T> => (await request("DELETE", path)).json();

/** Stream an answer. Resolves with the final numbers. */
export async function generate(body: GenerateBody, onText: (text: string) => void): Promise<Completion> {
  const response = await request("POST", "/api/engine/generate", body);
  const reader = response.body!.pipeThrough(new TextDecoderStream()).getReader();
  let rest = "";
  for (;;) {
    const { done, value } = await reader.read();
    if (done) throw new ApiError("The answer stopped before it finished.");
    const lines = (rest + value).split("\n");
    rest = lines.pop()!;
    for (const line of lines) {
      const event = JSON.parse(line) as { text?: string; done?: Completion; error?: string };
      if (event.text) onText(event.text);
      if (event.error) throw new ApiError(event.error);
      if (event.done) return event.done;
    }
  }
}

/** Get a file that the backend makes. */
export const fetchFile = async (path: string, body: object): Promise<Blob> => (await request("POST", path, body)).blob();

/**
 * Save a file that the backend makes. The desktop app asks for a place and resolves with it, or with null if the user
 * cancelled. A browser puts the file into its downloads.
 */
export async function saveFile(path: string, name: string, body: object = {}): Promise<string | null> {
  if (inDesktopApp) {
    const extension = name.split(".").at(-1)!;
    const { save } = await import("@tauri-apps/plugin-dialog");
    const place = await save({ defaultPath: name, filters: [{ name: extension.toUpperCase(), extensions: [extension] }] });
    return place === null ? null : (await post<{ path: string }>(path, { ...body, path: place })).path;
  }
  const link = document.createElement("a");
  link.href = URL.createObjectURL(await fetchFile(path, body));
  link.download = name;
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 10_000);
  return null;
}

/** Let the user pick a text file and read it. Resolves with null if nothing was picked. */
export function pickTextFile(accept: string): Promise<{ name: string; text: string } | null> {
  return new Promise((resolve, reject) => {
    const input = document.createElement("input");
    input.type = "file";
    input.accept = accept;
    input.addEventListener("cancel", () => resolve(null));
    input.addEventListener("change", () => {
      const file = input.files?.[0];
      if (!file) return resolve(null);
      file.arrayBuffer().then((bytes) => resolve({ name: file.name, text: decode(bytes) }), reject);
    });
    input.click();
  });
}

/** Text files are UTF-8 today. Older Windows programs still write their own code page. */
function decode(bytes: ArrayBuffer): string {
  try {
    return new TextDecoder("utf-8", { fatal: true }).decode(bytes);
  } catch {
    return new TextDecoder("windows-1252").decode(bytes);
  }
}

/** Listen to backend events. Reconnects by itself, and reports when it had to. */
export function listen(onEvent: (event: BackendEvent) => void, onState: (connected: boolean) => void): () => void {
  let socket: WebSocket | null = null;
  let closed = false;
  let delay = 500;
  const open = () => {
    if (!connection || closed) return;
    socket = new WebSocket(connection.base.replace("http", "ws") + "/api/events", [
      "modellab",
      `key.${connection.key}`,
    ]);
    socket.onopen = () => {
      delay = 500;
      onState(true);
    };
    socket.onmessage = (message) => onEvent(JSON.parse(message.data as string) as BackendEvent);
    socket.onclose = () => {
      if (closed) return;
      onState(false);
      setTimeout(open, delay);
      delay = Math.min(delay * 2, 8000);
    };
  };
  open();
  return () => {
    closed = true;
    socket?.close();
  };
}

export type BackendEvent = { type: string } & Record<string, unknown>;

/** Ask for a file or folder with the system's own dialog. Returns null in a browser or when cancelled. */
export async function pickPath(directory: boolean): Promise<string | null> {
  const { open } = await import("@tauri-apps/plugin-dialog");
  return open({
    directory,
    multiple: false,
    title: directory ? "Choose a model folder" : "Choose a GGUF file",
    filters: directory ? undefined : [{ name: "GGUF models", extensions: ["gguf"] }],
  });
}
