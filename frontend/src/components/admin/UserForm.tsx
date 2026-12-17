import type { UserInput } from "../../api/catalog";
import type { Area, User } from "../../api/types";
import { useConfirm } from "../../hooks/useConfirm";
import { EditorForm, field, type EditorProps } from "./EditorForm";

export function UserForm({ entry, areas, adminId, busy, onSave, onDirty }: EditorProps<UserInput> & {
  entry?: User;
  areas: Area[];
  adminId: number;
}) {
  const ownAccount = entry?.id === adminId;
  const confirm = useConfirm();

  async function submit(data: FormData) {
    const role = ownAccount || field(data, "role") === "admin" ? "admin" : "operator";
    if (entry && entry.role !== role) {
      const granting = role === "admin";
      if (!await confirm({
        title: granting ? "Grant administrator access?" : "Remove administrator access?",
        message: granting
          ? `${entry.email} will be able to manage users, cameras and system settings.`
          : `${entry.email} will become an operator and lose access to administration.`,
        confirmLabel: granting ? "Grant access" : "Change to operator",
        variant: "danger",
      })) return;
    }
    onSave({
      name: field(data, "name").trim(),
      email: field(data, "email").trim(),
      role,
      area_ids: data.getAll("area").map(Number),
      password: field(data, "password") || undefined,
    });
  }

  return (
    <EditorForm busy={busy} onDirty={onDirty} onSubmit={submit}>
      <label>Name <input name="name" defaultValue={entry?.name} required maxLength={200} pattern=".*\S.*" /></label>
      <label>Email <input name="email" type="email" defaultValue={entry?.email} required /></label>
      <label>Role
        <select name="role" defaultValue={entry?.role ?? "operator"} disabled={ownAccount}>
          <option value="operator">Operator</option>
          <option value="admin">Administrator</option>
        </select>
      </label>
      <label>{entry ? "New password (optional)" : "Password"}
        <input name="password" type="password" autoComplete="new-password" minLength={8} required={!entry} />
      </label>
      <fieldset className="admin-assignments">
        <legend>Assigned areas</legend>
        {!areas.length && <span className="muted">No areas available.</span>}
        {areas.map((area) => (
          <label key={area.id} className="admin-check">
            <input type="checkbox" name="area" value={area.id} defaultChecked={entry?.area_ids.includes(area.id)} />
            {area.name}
          </label>
        ))}
      </fieldset>
    </EditorForm>
  );
}
