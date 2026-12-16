import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { get, post, remove } from "../lib/api";
import { duration, fileSize } from "../lib/format";
import { useLive } from "../lib/live";
import type { Download } from "../lib/types";
import { Button, Meter } from "./ui";

/** Downloads that still need attention. Finished ones are in the library and disappear from here. */
export function Downloads() {
  const downloads = useQuery({ queryKey: ["downloads"], queryFn: () => get<Download[]>("/api/downloads") });
  const open = downloads.data?.filter((d) => d.state !== "done" || d.error) ?? [];
  if (open.length === 0) return null;
  return (
    <section className="panel" aria-label="Downloads">
      <h2>Downloads</h2>
      <ul className="downloads">
        {open.map((download) => (
          <DownloadRow key={download.id} download={download} />
        ))}
      </ul>
    </section>
  );
}

function DownloadRow({ download }: { download: Download }) {
  const queries = useQueryClient();
  const progress = useLive((s) => s.downloads[download.id]);
  const refresh = () => queries.invalidateQueries({ queryKey: ["downloads"] });
  const control = useMutation({
    mutationFn: (action: "stop" | "resume") => post(`/api/downloads/${download.id}/${action}`),
    onSettled: refresh,
  });
  const discard = useMutation({ mutationFn: () => remove(`/api/downloads/${download.id}`), onSettled: refresh });
  const done = progress?.done_bytes ?? download.done_bytes;
  const active = download.state === "running" || download.state === "queued";

  return (
    <li>
      <div className="download-head">
        <strong>{download.repo_id}</strong>
        <span>
          {download.state === "queued" && "Waiting in line"}
          {download.state === "running" &&
            (done >= download.total_bytes
              ? "Checking the files"
              : `${fileSize(done)} of ${fileSize(download.total_bytes)}` +
                (progress?.speed ? `, ${fileSize(progress.speed)}/s` : "") +
                (progress?.seconds_left ? `, ${duration(progress.seconds_left)} left` : ""))}
          {download.state === "stopped" && `Stopped at ${fileSize(done)} of ${fileSize(download.total_bytes)}`}
          {download.state === "failed" && "Failed"}
        </span>
      </div>
      {download.state !== "done" && (
        <Meter value={done / download.total_bytes} label={`Download of ${download.repo_id}`} />
      )}
      {download.error && <p className="field-error">{download.error}</p>}
      <div className="download-actions">
        {active ? (
          <Button kind="quiet" onClick={() => control.mutate("stop")}>
            Stop
          </Button>
        ) : (
          <>
            {download.state !== "done" && <Button onClick={() => control.mutate("resume")}>Resume</Button>}
            <Button kind="quiet" onClick={() => discard.mutate()}>
              {download.state === "done" ? "Dismiss" : "Discard"}
            </Button>
          </>
        )}
      </div>
    </li>
  );
}
