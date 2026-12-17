import { useEffect, useState } from "react";
import { listAuditActions, listAuditLogs, type AuditEntry, type AuditFilters } from "../../api/audit";
import type { Area, Page, User } from "../../api/types";
import { messageOf } from "../../utils/formatting";

const emptyFilters = { action: "", user_id: "", area_id: "", from: "", to: "" };

function actionLabel(action: string) {
  return action.charAt(0).toUpperCase() + action.slice(1).replace(/_/g, " ");
}

export function AuditLog({ users, areas }: { users: User[]; areas: Area[] }) {
  const [filters, setFilters] = useState<AuditFilters>(emptyFilters);
  const [page, setPage] = useState(1);
  const [refresh, setRefresh] = useState(0);
  const [actions, setActions] = useState<string[]>([]);
  const [actionError, setActionError] = useState("");
  const [result, setResult] = useState<Page<AuditEntry> | null>(null);
  const [error, setError] = useState("");

  useEffect(() => {
    const request = new AbortController();
    setActionError("");
    listAuditActions(request.signal).then((values) => {
      if (!request.signal.aborted) setActions(values);
    }).catch((failure) => {
      if (!request.signal.aborted) setActionError(messageOf(failure));
    });
    return () => request.abort();
  }, [refresh]);

  useEffect(() => {
    const request = new AbortController();
    setResult(null);
    setError("");
    listAuditLogs(filters, page, request.signal).then((data) => {
      if (!request.signal.aborted) setResult(data);
    }).catch((failure) => {
      if (!request.signal.aborted) setError(messageOf(failure));
    });
    return () => request.abort();
  }, [filters, page, refresh]);

  function filter(changes: Partial<AuditFilters>) {
    setFilters({ ...filters, ...changes });
    setPage(1);
  }

  return (
    <div className="admin-grid">
      <section className="admin-panel admin-fields" aria-label="Audit filters">
        <div className="admin-title">
          <h2>Filters</h2>
          <button type="button" onClick={() => filter(emptyFilters)}>Reset</button>
        </div>
        <label>Action
          <select value={filters.action} onChange={(e) => filter({ action: e.target.value })}>
            <option value="">All actions</option>
            {actions.map((action) => <option key={action} value={action}>{actionLabel(action)}</option>)}
          </select>
        </label>
        {actionError && <p className="error" role="alert">Could not load actions: {actionError}</p>}
        <label>User
          <select value={filters.user_id} onChange={(e) => filter({ user_id: e.target.value })}>
            <option value="">All users</option>
            {users.map((user) => <option key={user.id} value={user.id}>{user.name} ({user.email})</option>)}
          </select>
        </label>
        <label>Area
          <select value={filters.area_id} onChange={(e) => filter({ area_id: e.target.value })}>
            <option value="">All areas</option>
            {areas.map((area) => <option key={area.id} value={area.id}>{area.name}</option>)}
          </select>
        </label>
        <label>From
          <input type="date" value={filters.from} max={filters.to} onChange={(e) => filter({ from: e.target.value })} />
        </label>
        <label>Through
          <input type="date" value={filters.to} min={filters.from} onChange={(e) => filter({ to: e.target.value })} />
        </label>
      </section>
      <section className="admin-panel" aria-label="Audit log">
        <div className="admin-title">
          <h2>Audit log</h2>
          <button type="button" onClick={() => { setPage(1); setRefresh((n) => n + 1); }}>Refresh</button>
        </div>
        {error && <p className="error" role="alert">Could not load audit log: {error}</p>}
        {!error && !result && <p role="status">Loading audit log…</p>}
        {result && (
          <>
            <div className="admin-actions audit-pagination">
              <span className="muted" role="status">{result.total} {result.total === 1 ? "entry" : "entries"} · Page {page}</span>
              <button type="button" disabled={page === 1} onClick={() => setPage(page - 1)}>Previous</button>
              <button type="button" disabled={page * result.limit >= result.total} onClick={() => setPage(page + 1)}>Next</button>
            </div>
            {!result.items.length && <p className="muted">No matching audit entries.</p>}
            <ol className="admin-list audit-entries">
              {result.items.map((entry) => {
                const user = users.find((item) => item.id === entry.user_id);
                const area = areas.find((item) => item.id === entry.area_id);
                return (
                  <li key={entry.id}>
                    <div className="admin-title">
                      <strong>{actionLabel(entry.action)}</strong>
                      <time className="muted" dateTime={entry.timestamp}>{new Date(entry.timestamp).toLocaleString()}</time>
                    </div>
                    <span className="muted">
                      {user ? `${user.name} (${user.email})` : entry.user_id === null ? "Unknown user" : `User ${entry.user_id}`}
                      {entry.area_id !== null && ` · ${area?.name ?? `Area ${entry.area_id}`}`}
                    </span>
                    {entry.detail && <div>{entry.detail}</div>}
                  </li>
                );
              })}
            </ol>
          </>
        )}
      </section>
    </div>
  );
}
