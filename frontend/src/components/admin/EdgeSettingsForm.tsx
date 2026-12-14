import { useEffect, useState } from "react";
import { getEdgeConfig, updateEdgeConfig, type AdminEdgeConfig, type DetectionSettings } from "../../api/edgeConfig";
import { messageOf } from "../../utils/formatting";
import { EditorForm, field } from "./EditorForm";

const formatConfidence = new Intl.NumberFormat(undefined, { style: "percent", maximumFractionDigits: 2 });

export function EdgeSettingsForm({ busy, onBusyChange, onDirtyChange, onSaved }: {
  busy: boolean;
  onBusyChange: (busy: boolean) => void;
  onDirtyChange: (dirty: boolean) => void;
  onSaved: (config: AdminEdgeConfig) => void;
}) {
  const [config, setConfig] = useState<AdminEdgeConfig>();
  const [attempt, setAttempt] = useState(0);
  const [error, setError] = useState("");
  const [notice, setNotice] = useState("");

  useEffect(() => {
    const request = new AbortController();
    getEdgeConfig(request.signal).then((value) => {
      if (!request.signal.aborted) setConfig(value);
    }).catch((failure) => {
      if (!request.signal.aborted) setError(messageOf(failure));
    });
    return () => request.abort();
  }, [attempt]);

  async function save(previous: AdminEdgeConfig, draft: DetectionSettings) {
    if (busy) return;
    setError("");
    setNotice("");
    const patch: Partial<DetectionSettings> = {};
    for (const key of ["confidence_threshold", "cooldown_seconds", "min_frames"] as const) {
      if (draft[key] !== previous.detection[key]) patch[key] = draft[key];
    }
    if (!Object.keys(patch).length) {
      onDirtyChange(false);
      setNotice("No settings changed.");
      return;
    }
    onBusyChange(true);
    try {
      const saved = await updateEdgeConfig(patch);
      setConfig(saved);
      onSaved(saved);
      onDirtyChange(false);
      setNotice(saved.version === previous.version
        ? "No settings changed."
        : "Detection settings saved. The edge applies them the next time it syncs.");
    } catch (failure) {
      setError(messageOf(failure));
    } finally {
      onBusyChange(false);
    }
  }

  return (
    <section className="admin-panel admin-settings" aria-labelledby="detection-settings">
      <h2 id="detection-settings">Detection settings</h2>
      {config ? (
        <DetectionForm key={config.version} config={config} busy={busy} onDirty={() => {
          setNotice("");
          onDirtyChange(true);
        }} onSave={(draft) => void save(config, draft)} />
      ) : error ? (
        <button type="button" onClick={() => { setError(""); setAttempt((value) => value + 1); }}>Retry</button>
      ) : <p className="muted" role="status">Loading edge settings…</p>}
      {error && <p className="error" role="alert">{config ? "Could not save edge settings" : "Could not load edge settings"}: {error}</p>}
      {notice && <p className="ok" role="status">{notice}</p>}
    </section>
  );
}

function DetectionForm({ config, busy, onDirty, onSave }: {
  config: AdminEdgeConfig;
  busy: boolean;
  onDirty: () => void;
  onSave: (draft: DetectionSettings) => void;
}) {
  const [confidence, setConfidence] = useState(config.detection.confidence_threshold);
  return (
    <EditorForm busy={busy} onDirty={onDirty} onSubmit={(data) => onSave({
      confidence_threshold: confidence,
      cooldown_seconds: Number(field(data, "cooldown_seconds")),
      min_frames: Number(field(data, "min_frames")),
    })}>
      <label>
        <span className="admin-setting-label">Confidence threshold <strong>{formatConfidence.format(confidence)}</strong></span>
        <input type="range" min={0} max={100} step={1} value={confidence * 100}
               aria-describedby="edge-confidence-help" onChange={(event) => setConfidence(event.target.valueAsNumber / 100)} />
        <span className="muted" id="edge-confidence-help">Minimum confidence for a detection to qualify on the edge device.</span>
      </label>
      <label>Cooldown (seconds)
        <input name="cooldown_seconds" type="number" min={0} max={2_147_483_647} step={1} required
               defaultValue={config.detection.cooldown_seconds} />
        <span className="muted">Minimum time between the starts of separate events from the same camera.</span>
      </label>
      <label>Minimum frames
        <input name="min_frames" type="number" min={1} max={2_147_483_647} step={1} required
               defaultValue={config.detection.min_frames} />
        <span className="muted">Number of qualifying frames required to report an event.</span>
      </label>
    </EditorForm>
  );
}
