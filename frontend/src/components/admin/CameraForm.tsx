import { useState } from "react";
import type { CameraInput } from "../../api/catalog";
import type { Area, Camera, Zone } from "../../api/types";
import { useConfirm } from "../../hooks/useConfirm";
import { validPolygon } from "../../utils/geometry";
import { EditorForm, field, type EditorProps } from "./EditorForm";
import { ZoneEditor } from "./ZoneEditor";

export function CameraForm({ entry, areas, busy, onSave, onDirty }: EditorProps<CameraInput> & {
  entry?: Camera;
  areas: Area[];
}) {
  const [kind, setKind] = useState<Camera["kind"]>(entry?.kind ?? "fixed");
  const [zones, setZones] = useState<Zone[]>(entry?.zones ?? []);
  const [zoneError, setZoneError] = useState("");

  const confirm = useConfirm();

  async function submit(data: FormData) {
    const invalid = zones.find((zone) => !zone.name.trim() || !validPolygon(zone.polygon));
    if (invalid) {
      setZoneError(`“${invalid.name.trim() || "Untitled zone"}” needs a name and a polygon with at least three distinct points and a nonzero area.`);
      return;
    }
    setZoneError("");
    const enabled = data.has("enabled");
    if (entry?.enabled && !enabled && !await confirm({
      title: "Disable camera?",
      message: `Saving these changes will stop monitoring from “${entry.name}” until the camera is enabled again.`,
      confirmLabel: "Disable camera",
      variant: "danger",
    })) return;
    onSave({
      name: field(data, "name").trim(),
      kind,
      area_id: Number(field(data, "area")),
      rtsp_url: field(data, "rtsp_url").trim() || null,
      enabled,
      zones,
    });
  }

  return (
    <>
      {!areas.length && <p className="muted">Create an area before adding a camera.</p>}
      <EditorForm busy={busy} disabled={!areas.length} onDirty={onDirty} onSubmit={submit}>
        <label>Name <input name="name" defaultValue={entry?.name} required maxLength={200} pattern=".*\S.*" /></label>
        <label>Area
          <select name="area" defaultValue={entry?.area_id ?? ""} required>
            <option value="" disabled>Select an area</option>
            {areas.map((area) => <option key={area.id} value={area.id}>{area.name}</option>)}
          </select>
        </label>
        <label>Kind
          <select value={kind} onChange={(event) => setKind(event.target.value === "drone" ? "drone" : "fixed")}>
            <option value="fixed">Fixed</option>
            <option value="drone">Drone</option>
          </select>
        </label>
        <label>RTSP URL {kind === "drone" && "(optional)"}
          <input name="rtsp_url" defaultValue={entry?.rtsp_url ?? ""} required={kind === "fixed"}
                 pattern=".*\S.*" autoComplete="off" spellCheck={false} />
        </label>
        <label className="admin-check">
          <input type="checkbox" name="enabled" defaultChecked={entry?.enabled ?? true} /> Enabled
        </label>
        <ZoneEditor cameraId={entry?.id} zones={zones} onChange={(next) => {
          onDirty();
          setZoneError("");
          setZones(next);
        }} disabled={busy} />
        {zoneError && <p className="error" role="alert">{zoneError}</p>}
      </EditorForm>
    </>
  );
}
