import { useEffect, useState } from "react";
import { updateSessionUser } from "../api/auth";
import { deleteEntry, listAreas, listCameras, listUsers, saveArea, saveCamera, saveUser, type Section } from "../api/catalog";
import type { Area, Camera, User } from "../api/types";
import { AreaForm } from "../components/admin/AreaForm";
import { AuditLog } from "../components/admin/AuditLog";
import { CameraForm } from "../components/admin/CameraForm";
import { EdgeSettings } from "../components/admin/EdgeSettings";
import { RetentionSettings } from "../components/admin/RetentionSettings";
import { UserForm } from "../components/admin/UserForm";
import { PageHeader, type PageLink } from "../components/common/PageHeader";
import { messageOf } from "../utils/formatting";
import "../styles/admin.css";

const sections = {
  users: "Users", areas: "Areas", cameras: "Cameras", edge: "Edge settings", retention: "Retention", audit: "Audit logs",
};
const entity = { users: "user", areas: "area", cameras: "camera" };
type AdminSection = keyof typeof sections;
const sectionKeys = Object.keys(sections) as AdminSection[];
type Catalog = { users: User[]; areas: Area[]; cameras: Camera[] };
type Selection = number | "new";
type Mutation = (selection: Selection) => Promise<{ id: Selection | null; update: (catalog: Catalog) => Catalog }>;

export function AdminPage({ user, operatorLink, onSignOut, onDirtyChange }: {
  user: User;
  operatorLink: PageLink;
  onSignOut: () => void;
  onDirtyChange: (dirty: boolean) => void;
}) {
  const [section, setSection] = useState<AdminSection>("users");
  const [selection, setSelection] = useState<Selection | null>(null);
  const [catalog, setCatalog] = useState<Catalog | null>(null);
  const [attempt, setAttempt] = useState(0);
  const [formVersion, setFormVersion] = useState(0);
  const [loadError, setLoadError] = useState("");
  const [actionError, setActionError] = useState("");
  const [notice, setNotice] = useState("");
  const [busy, setBusy] = useState(false);
  const [confirmDelete, setConfirmDelete] = useState(false);
  const [dirty, setDirty] = useState(false);

  useEffect(() => {
    const request = new AbortController();
    const { signal } = request;
    Promise.all([listUsers(signal), listAreas(signal), listCameras(signal)]).then(([users, areas, cameras]) => {
      if (!signal.aborted) setCatalog({ users, areas, cameras });
    }).catch((failure) => {
      if (!signal.aborted) {
        setLoadError(messageOf(failure));
        request.abort();
      }
    });
    return () => request.abort();
  }, [attempt]);

  useEffect(() => {
    onDirtyChange(dirty);
    if (!dirty) return;
    function beforeUnload(event: BeforeUnloadEvent) {
      event.preventDefault();
      event.returnValue = "";
    }
    window.addEventListener("beforeunload", beforeUnload);
    return () => {
      onDirtyChange(false);
      window.removeEventListener("beforeunload", beforeUnload);
    };
  }, [dirty, onDirtyChange]);

  function select(next: Selection | null) {
    setSelection(next);
    setDirty(false);
    setActionError("");
    setNotice("");
    setConfirmDelete(false);
    setFormVersion((value) => value + 1);
  }

  function navigate(nextSection: AdminSection, nextSelection: Selection | null) {
    if (busy || (section === nextSection && selection === nextSelection)) return;
    if (dirty && !window.confirm("Discard your unsaved changes?")) return;
    setSection(nextSection);
    select(nextSelection);
  }

  async function mutate(action: Mutation, success: string) {
    if (busy || selection === null) return;
    setBusy(true);
    setActionError("");
    setNotice("");
    try {
      const { id, update } = await action(selection);
      setCatalog((previous) => previous ? update(previous) : previous);
      select(id);
      setNotice(success);
    } catch (failure) {
      setActionError(messageOf(failure));
    } finally {
      setBusy(false);
      setConfirmDelete(false);
    }
  }

  const needsCatalog = section !== "edge" && section !== "retention";
  const isCatalog = needsCatalog && section !== "audit";
  const items = isCatalog ? catalog?.[section] : undefined;
  const selected = items?.find((item) => item.id === selection);
  const editable = { busy: busy || confirmDelete, onDirty: () => setDirty(true) };

  function remove() {
    if (!selected || !isCatalog) return;
    const id = selected.id;
    void mutate(async () => {
      await deleteEntry(section, id);
      if (section === "areas" && user.area_ids.includes(id)) {
        updateSessionUser({ ...user, area_ids: user.area_ids.filter((areaId) => areaId !== id) });
      }
      return { id: null, update: (current) => removeFromCatalog(current, section, id) };
    }, `Deleted ${entity[section]}.`);
  }

  return (
    <div className="admin">
      <PageHeader title="Administration" user={user} onSignOut={onSignOut}>
        <a className="button-link" {...operatorLink}>Operator console</a>
      </PageHeader>
      <main className="admin-main">
        <nav className="admin-actions" aria-label="Administration sections">
          {sectionKeys.map((key) => (
            <button type="button" key={key} aria-pressed={section === key} disabled={busy}
                    onClick={() => navigate(key, null)}>{sections[key]}</button>
          ))}
        </nav>
        {section === "edge" && <EdgeSettings busy={busy} onBusyChange={setBusy} onDirtyChange={setDirty} />}
        {section === "retention" && <RetentionSettings busy={busy} onBusyChange={setBusy} onDirtyChange={setDirty} />}
        {needsCatalog && notice && <p className="ok" role="status">{notice}</p>}
        {needsCatalog && loadError && (
          <div className="admin-actions">
            <p className="error" role="alert">Could not load administration data: {loadError}</p>
            <button type="button" onClick={() => { setLoadError(""); setAttempt((value) => value + 1); }}>Retry</button>
          </div>
        )}
        {needsCatalog && !catalog && !loadError && <p role="status">Loading administration data…</p>}
        {section === "audit" && catalog && <AuditLog users={catalog.users} areas={catalog.areas} />}
        {isCatalog && catalog && items && (
          <div className="admin-grid">
            <section className="admin-panel" aria-label={sections[section]}>
              <div className="admin-title">
                <h2>{sections[section]}</h2>
                <button type="button" disabled={busy} onClick={() => navigate(section, "new")}>Add {entity[section]}</button>
              </div>
              {!items.length && <p className="muted">No {section} yet.</p>}
              <ul className="admin-list">
                {items.map((item) => (
                  <li key={item.id}>
                    <button type="button" aria-pressed={selection === item.id} disabled={busy}
                            onClick={() => navigate(section, item.id)}>
                      <strong>{item.name}</strong>
                      <span className="muted">{itemSummary(item, catalog.areas)}</span>
                    </button>
                  </li>
                ))}
              </ul>
            </section>
            <section className="admin-panel" aria-label={`${entity[section]} details`}>
              {selection === null ? <p className="muted">Select a {entity[section]} or add a new one.</p> : (
                <>
                  <h2>{selection === "new" ? "Add" : "Edit"} {entity[section]}</h2>
                  <div key={formVersion}>
                    {section === "users" && (
                      <UserForm {...editable} entry={catalog.users.find((item) => item.id === selection)}
                                areas={catalog.areas} adminId={user.id} onSave={(input) => {
                                  void mutate(async (id) => {
                                    const saved = await saveUser(id, input);
                                    updateSessionUser(saved);
                                    return { id: saved.id, update: (current) => ({ ...current, users: upsert(current.users, saved) }) };
                                  }, "Saved user.");
                                }} />
                    )}
                    {section === "areas" && (
                      <AreaForm {...editable} entry={catalog.areas.find((item) => item.id === selection)} onSave={(input) => {
                        void mutate(async (id) => {
                          const saved = await saveArea(id, input);
                          return { id: saved.id, update: (current) => ({ ...current, areas: upsert(current.areas, saved) }) };
                        }, "Saved area.");
                      }} />
                    )}
                    {section === "cameras" && (
                      <CameraForm {...editable} entry={catalog.cameras.find((item) => item.id === selection)}
                                  areas={catalog.areas} onSave={(input) => {
                                    void mutate(async (id) => {
                                      const saved = await saveCamera(id, input);
                                      return { id: saved.id, update: (current) => ({
                                        ...current,
                                        cameras: upsert(current.cameras, saved),
                                        areas: assignCamera(current.areas, saved.id, saved.area_id),
                                      }) };
                                    }, "Saved camera.");
                                  }} />
                    )}
                  </div>
                  {actionError && <p className="error" role="alert">{actionError}</p>}
                  {selected && !(section === "users" && selected.id === user.id) && (
                    <div className="admin-delete">
                      {confirmDelete ? (
                        <>
                          <p>Delete {selected.name}? This cannot be undone.</p>
                          <div className="admin-actions">
                            <button type="button" className="danger" disabled={busy} onClick={remove}>
                              {busy ? "Deleting…" : "Confirm delete"}
                            </button>
                            <button type="button" disabled={busy} onClick={() => setConfirmDelete(false)}>Cancel</button>
                          </div>
                        </>
                      ) : (
                        <button type="button" className="danger" disabled={busy} onClick={() => setConfirmDelete(true)}>
                          Delete {entity[section]}
                        </button>
                      )}
                    </div>
                  )}
                </>
              )}
            </section>
          </div>
        )}
      </main>
    </div>
  );
}

function itemSummary(item: User | Area | Camera, areas: Area[]) {
  if ("email" in item) return `${item.email} · ${item.role}`;
  if ("camera_ids" in item) return `${item.camera_ids.length} cameras`;
  const area = areas.find((entry) => entry.id === item.area_id);
  return `${area?.name ?? `Area ${item.area_id}`} · ${item.kind}${item.enabled ? "" : " · disabled"}`;
}

function upsert<T extends { id: number }>(items: T[], saved: T) {
  return [...items.filter((entry) => entry.id !== saved.id), saved].sort((a, b) => a.id - b.id);
}

function assignCamera(areas: Area[], cameraId: number, areaId?: number) {
  return areas.map((area) => {
    const cameraIds = area.camera_ids.filter((id) => id !== cameraId);
    if (area.id === areaId) cameraIds.push(cameraId);
    return { ...area, camera_ids: cameraIds.sort((a, b) => a - b) };
  });
}

function removeFromCatalog(catalog: Catalog, section: Section, id: number): Catalog {
  if (section === "users") return { ...catalog, users: catalog.users.filter((user) => user.id !== id) };
  if (section === "cameras") {
    return { ...catalog, cameras: catalog.cameras.filter((camera) => camera.id !== id), areas: assignCamera(catalog.areas, id) };
  }
  return {
    ...catalog,
    areas: catalog.areas.filter((area) => area.id !== id),
    users: catalog.users.map((user) => ({ ...user, area_ids: user.area_ids.filter((areaId) => areaId !== id) })),
  };
}
