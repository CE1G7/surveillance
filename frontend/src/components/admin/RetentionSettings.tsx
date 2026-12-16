import { useEffect, useState, type FormEvent } from "react";
import { getRetention, updateRetention } from "../../api/retention";
import { useConfirm } from "../../hooks/useConfirm";
import { messageOf } from "../../utils/formatting";

export function RetentionSettings({ busy, onBusyChange, onDirtyChange }: {
  busy: boolean;
  onBusyChange: (busy: boolean) => void;
  onDirtyChange: (dirty: boolean) => void;
}) {
  const [saved, setSaved] = useState<number>();
  const [draft, setDraft] = useState("");
  const [attempt, setAttempt] = useState(0);
  const [error, setError] = useState("");
  const [notice, setNotice] = useState("");
  const confirm = useConfirm();

  useEffect(() => {
    const request = new AbortController();
    getRetention(request.signal).then(({ retention_days }) => {
      if (request.signal.aborted) return;
      setSaved(retention_days);
      setDraft(String(retention_days));
    }).catch((failure) => {
      if (!request.signal.aborted) setError(messageOf(failure));
    });
    return () => request.abort();
  }, [attempt]);

  function edit(value: string) {
    setDraft(value);
    onDirtyChange(Number(value) !== saved);
    setNotice("");
    setError("");
  }

  async function save(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const days = Number(draft);
    if (busy || saved === undefined || days === saved) return;
    if (days < saved && !await confirm({
      title: "Reduce retention period?",
      message: `Reducing retention from ${saved} to ${days} day${days === 1 ? "" : "s"} will permanently delete ` +
        "expired evidence at the next cleanup, including acknowledged events.",
      confirmLabel: "Reduce retention",
      variant: "danger",
    })) return;
    onBusyChange(true);
    setError("");
    try {
      const { retention_days } = await updateRetention(days);
      setSaved(retention_days);
      setDraft(String(retention_days));
      onDirtyChange(false);
      setNotice("Retention saved. The new period applies at the next cleanup.");
    } catch (failure) {
      setError(messageOf(failure));
    } finally {
      onBusyChange(false);
    }
  }

  return (
    <section className="admin-panel admin-retention" aria-labelledby="retention-title">
      <h2 id="retention-title">Evidence retention</h2>
      {saved !== undefined ? (
        <form onSubmit={save}>
          <fieldset className="admin-fields" disabled={busy}>
            <label>Retention period (days)
              <input type="number" min={1} max={365} step={1} required value={draft}
                     onChange={(event) => edit(event.target.value)} />
              <span className="muted">Enter 1–365 days, measured from detection. The default is 7 days.</span>
            </label>
            <div>Hourly cleanup permanently deletes expired event records, snapshots and clips across all cameras.
              This includes existing and acknowledged events.</div>
            <div className="admin-actions">
              <button type="button" disabled={Number(draft) === saved} onClick={() => edit(String(saved))}>Reset</button>
              <button type="submit" className="primary" disabled={Number(draft) === saved}>
                {busy ? "Saving…" : "Save changes"}
              </button>
            </div>
          </fieldset>
        </form>
      ) : error ? (
        <button type="button" onClick={() => { setError(""); setAttempt(attempt + 1); }}>Retry</button>
      ) : <p role="status">Loading retention settings…</p>}
      {error && <p className="error" role="alert">{error}</p>}
      {notice && <p className="ok" role="status">{notice}</p>}
    </section>
  );
}
