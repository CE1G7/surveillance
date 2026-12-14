import type { FormEvent, ReactNode } from "react";

export interface EditorProps<T> {
  busy: boolean;
  onDirty: () => void;
  onSave: (input: T) => void;
}

export function field(data: FormData, name: string) {
  return String(data.get(name) ?? "");
}

export function EditorForm({ children, busy, onDirty, onSubmit, disabled = false }: {
  children: ReactNode;
  busy: boolean;
  onDirty: () => void;
  onSubmit: (data: FormData) => void;
  disabled?: boolean;
}) {
  function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!busy && !disabled) onSubmit(new FormData(event.currentTarget));
  }

  return (
    <form onSubmit={submit} onChange={onDirty}>
      <fieldset className="admin-fields" disabled={busy || disabled}>
        {children}
        <button className="admin-save primary" type="submit">Save changes</button>
      </fieldset>
    </form>
  );
}
