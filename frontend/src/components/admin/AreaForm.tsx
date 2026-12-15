import type { AreaInput } from "../../api/catalog";
import type { Area } from "../../api/types";
import { EditorForm, field, type EditorProps } from "./EditorForm";

export function AreaForm({ entry, busy, onSave, onDirty }: EditorProps<AreaInput> & { entry?: Area }) {
  return (
    <EditorForm busy={busy} onDirty={onDirty} onSubmit={(data) => onSave({
      name: field(data, "name").trim(),
      description: field(data, "description").trim() || null,
    })}>
      <label>Name <input name="name" defaultValue={entry?.name} required maxLength={200} pattern=".*\S.*" /></label>
      <label>Description <textarea name="description" rows={3} defaultValue={entry?.description ?? ""} /></label>
    </EditorForm>
  );
}
