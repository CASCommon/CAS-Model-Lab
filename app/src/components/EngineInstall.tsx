import { useMutation, useQueryClient } from "@tanstack/react-query";
import { post } from "../lib/api";
import { missingEngines, needs } from "../lib/engines";
import { fileSize, joinNames } from "../lib/format";
import { useLive } from "../lib/live";
import type { Engine, Hardware, Model, Status } from "../lib/types";
import { Button, ErrorNotice, Meter, Notice } from "./ui";

/** Offers the pinned llama.cpp or PyTorch for this computer and shows the installation. */
export function EngineInstall({ engine, status }: { engine: Engine; status: Status }) {
  const progress = useLive((s) => s.installs[engine]);
  const control = useMutation({ mutationFn: (action: "" | "/stop") => post(`/api/install/${engine}${action}`) });
  const { runtime, pytorch } = status;

  if (progress?.state === "downloading" || progress?.state === "unpacking") {
    return (
      <div className="install">
        <p>
          {progress.state === "unpacking"
            ? "Unpacking"
            : progress.done >= progress.total
              ? "Checking the files"
              : `Downloading, ${fileSize(progress.done)} of ${fileSize(progress.total)}`}
        </p>
        <Meter value={progress.done / progress.total} label={`Installing ${engine}`} />
        <Button kind="quiet" onClick={() => control.mutate("/stop")}>
          Stop
        </Button>
      </div>
    );
  }

  let offer: string;
  if (engine === "pytorch") {
    if (!pytorch.recommended) {
      return <p>On this system, PyTorch has to be part of the Python environment that runs Model Lab. The documentation explains how.</p>;
    }
    const { download, disk, disk_while_installing } = pytorch.recommended;
    offer =
      `PyTorch ${pytorch.pinned.torch} and Transformers ${pytorch.pinned.transformers}, from pytorch.org and PyPI. ` +
      `The download is ${fileSize(download)}. It takes ${fileSize(disk)} on your drive, and ${fileSize(disk_while_installing)} while it installs.`;
  } else {
    if (!runtime.recommended) {
      return <p>There is no ready-made llama.cpp for this system. Build it yourself and choose llama-server in Settings.</p>;
    }
    offer =
      `${runtime.recommended.label}. Version ${runtime.pinned.release} from the official GitHub release, ` +
      `${fileSize(runtime.recommended.download)}.`;
  }
  return (
    <div className="install">
      <p>{offer} Each file is checked against its published SHA-256 before it is unpacked.</p>
      <Button kind="primary" disabled={control.isPending} onClick={() => control.mutate("")}>
        {progress ? "Continue the download" : "Download and install"}
      </Button>
      <ErrorNotice error={progress?.state === "failed" ? new Error(progress.error) : control.error} />
    </div>
  );
}

/** Says which of the chosen models can't run yet, and installs what they need on the spot. */
export function MissingEngines({ models, status }: { models: Model[]; status: Status | undefined }) {
  return missingEngines(models, status).map((engine) => (
    <Notice key={engine} tone="warning">
      <p>
        {joinNames(models.filter((m) => needs(m, engine)).map((m) => m.name))} can’t run yet.{" "}
        {engine === "pytorch" ? "Original Hugging Face weights need PyTorch." : "GGUF files need llama.cpp."}
      </p>
      <EngineInstall engine={engine} status={status!} />
    </Notice>
  ));
}

/** Windows only: both engines crash or don't start without a current C++ runtime by Microsoft. */
export function CppRuntimeNotice({ hardware }: { hardware: Hardware }) {
  const queries = useQueryClient();
  const open = useMutation({ mutationFn: () => post("/api/open/cpp_runtime") });
  const check = useMutation({
    mutationFn: () => post("/api/hardware/refresh"),
    onSuccess: () => queries.invalidateQueries({ queryKey: ["status"] }),
  });
  const found = hardware.cpp_runtime;
  if (!found || found.ok) return null;
  return (
    <Notice tone="warning">
      <p>
        {found.version
          ? `Microsoft’s C++ runtime is too old (${found.version}). llama.cpp and PyTorch need version 14.40 or newer.`
          : "Microsoft’s C++ runtime is missing. llama.cpp and PyTorch need it."}{" "}
        Download it from Microsoft, run it, then check again.
      </p>
      <div className="notice-actions">
        <Button onClick={() => open.mutate()}>Download from Microsoft</Button>
        <Button kind="quiet" disabled={check.isPending} onClick={() => check.mutate()}>
          Check again
        </Button>
      </div>
    </Notice>
  );
}
