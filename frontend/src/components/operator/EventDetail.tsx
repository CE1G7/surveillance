import { useEffect, useRef, useState } from "react";
import { mediaUrl } from "../../api/client";
import { getEvent } from "../../api/events";
import type { ApiEvent } from "../../api/types";
import { useConfirm } from "../../hooks/useConfirm";
import { DELIVERY_BUDGET_SECONDS, deliverySeconds, messageOf } from "../../utils/formatting";
import { DetailRow } from "../common/Panel";
import { Snapshot } from "../common/Snapshot";

export function EventDetail({ event, cameraName, onClose, onAcknowledge }: {
  event: ApiEvent;
  cameraName: string;
  onClose: () => void;
  onAcknowledge: (id: string, acknowledged: boolean) => Promise<ApiEvent>;
}) {
  const { id } = event;
  const confirm = useConfirm();
  const dialog = useRef<HTMLDialogElement>(null);
  const closeButton = useRef<HTMLButtonElement>(null);
  const downloadRequest = useRef<AbortController>();
  const [preparingDownload, setPreparingDownload] = useState(false);
  const [downloadError, setDownloadError] = useState("");
  const [fresh, setFresh] = useState<ApiEvent>();
  const [attempt, setAttempt] = useState(0);
  const [loading, setLoading] = useState(true);
  const [busy, setBusy] = useState(false);
  const [actionError, setActionError] = useState("");
  const [loadError, setLoadError] = useState("");
  const [failedVideo, setFailedVideo] = useState<string>();

  useEffect(() => {
    const element = dialog.current;
    if (!element) return;
    const trigger = document.activeElement;
    element.showModal();
    closeButton.current?.focus();
    return () => {
      downloadRequest.current?.abort();
      element.close();
      if (trigger instanceof HTMLElement && trigger.isConnected) trigger.focus();
    };
  }, []);

  useEffect(() => {
    const request = new AbortController();
    getEvent(id, request.signal).then((value) => {
      if (!request.signal.aborted) setFresh((previous) => previous && previous.seq > value.seq ? previous : value);
    }).catch((failure) => {
      if (!request.signal.aborted) setLoadError(messageOf(failure));
    }).finally(() => {
      if (!request.signal.aborted) setLoading(false);
    });
    return () => request.abort();
  }, [id, attempt]);

  // Use fresh signed URLs until a newer stream revision brings new media.
  const current = fresh && fresh.seq >= event.seq ? fresh : event;
  const delay = deliverySeconds(current);

  function retry() {
    setLoadError("");
    setFailedVideo(undefined);
    setLoading(true);
    setAttempt((value) => value + 1);
  }

  async function downloadClip() {
    const request = new AbortController();
    downloadRequest.current = request;
    setPreparingDownload(true);
    setDownloadError("");
    try {
      // Refresh the signed link without replacing the video currently playing.
      const { clip_url } = await getEvent(id, request.signal);
      if (request.signal.aborted) return;
      if (!clip_url) throw new Error("The clip is no longer available.");
      const url = new URL(mediaUrl(clip_url), window.location.href);
      url.searchParams.set("download", "true");
      const link = document.createElement("a");
      link.href = url.href;
      link.download = "";
      link.click();
    } catch (failure) {
      if (!request.signal.aborted) setDownloadError(messageOf(failure));
    } finally {
      if (!request.signal.aborted) setPreparingDownload(false);
    }
  }

  async function toggle() {
    if (current.starred && !await confirm({
      title: "Mark event as new?",
      message: `This event from ${cameraName} will appear as unacknowledged for all operators.`,
      confirmLabel: "Mark as new",
    })) return;
    setBusy(true);
    setActionError("");
    try {
      const saved = await onAcknowledge(id, !current.starred);
      setFresh((previous) => previous && previous.seq > saved.seq ? previous : saved);
    } catch (failure) {
      setActionError(messageOf(failure));
    } finally {
      setBusy(false);
    }
  }

  return (
    <dialog ref={dialog} className="event-dialog" aria-labelledby="event-dialog-title"
            onCancel={(event) => { event.preventDefault(); onClose(); }}
            onClick={(event) => { if (event.target === event.currentTarget) onClose(); }}>
      <div className="event-dialog-layout">
        <div className="event-media">
          {loading && !fresh ? <p className="muted" role="status">Loading event…</p>
            : current.clip_url && current.clip_url !== failedVideo ? (
              <video src={mediaUrl(current.clip_url)} controls autoPlay muted playsInline
                     poster={current.snapshot_url ? mediaUrl(current.snapshot_url) : undefined}
                     onError={() => setFailedVideo(current.clip_url ?? undefined)} />
            ) : <Snapshot key={attempt} path={current.snapshot_url} alt="Event snapshot" fallback="No media available" />}
        </div>
        <section className="event-dialog-details">
          <div className="event-dialog-heading">
            <h2 id="event-dialog-title">{cameraName}</h2>
            <button type="button" ref={closeButton} onClick={onClose}>Close</button>
          </div>
          <dl className="readout">
            <DetailRow label="Detected">{new Date(current.detected_at).toLocaleString()}</DetailRow>
            <DetailRow label="Delivery" warn={delay > DELIVERY_BUDGET_SECONDS}>{delay.toFixed(1)} s</DetailRow>
            <DetailRow label="Confidence">{(current.confidence * 100).toFixed(0)}%</DetailRow>
            <DetailRow label="Zone">{current.zone_id ?? "—"}</DetailRow>
            <DetailRow label="Clip" warn={!current.has_clip}>{current.has_clip ? "Yes" : "Not uploaded yet"}</DetailRow>
            <DetailRow label="Status" warn={!current.starred}>{current.starred ? "Acknowledged" : "New"}</DetailRow>
          </dl>
          <button type="button" className="primary" onClick={toggle} disabled={busy}>
            {current.starred ? "Mark as new" : "Acknowledge"}
          </button>
          {actionError && <p className="error" role="alert">{actionError}</p>}
          {current.clip_url && (
            <button type="button" disabled={preparingDownload} onClick={downloadClip}>
              {preparingDownload ? "Preparing download…" : "Download clip"}
            </button>
          )}
          {downloadError && <p className="error" role="alert">Could not start download: {downloadError}</p>}
          {(loadError || (failedVideo && failedVideo === current.clip_url)) && (
            <p className="error" role="alert">{loadError || "The clip could not be played."}</p>
          )}
          <button type="button" disabled={loading} onClick={retry}>Refresh media</button>
          <span className="event-id muted">{id}</span>
        </section>
      </div>
    </dialog>
  );
}
