import { apiFetch } from "./auth";
import { jsonBody } from "./client";
import type { Area, AreaStatus, Camera, User } from "./types";

export type UserInput = Pick<User, "name" | "email" | "role" | "area_ids"> & { password?: string };
export type AreaInput = Pick<Area, "name" | "description">;
export type CameraInput = Pick<Camera, "name" | "kind" | "area_id" | "rtsp_url" | "enabled" | "zones">;

const list = async <T>(path: string, signal: AbortSignal): Promise<T[]> =>
  (await apiFetch(path, { signal, cache: "no-store" })).json();

export const listUsers = (signal: AbortSignal) => list<User>("/users", signal);
export const listAreas = (signal: AbortSignal) => list<Area>("/areas", signal);
export const listCameras = (signal: AbortSignal) => list<Camera>("/cameras", signal);

export async function getAreaStatus(id: number, signal: AbortSignal): Promise<AreaStatus> {
  return (await apiFetch(`/areas/${id}/status`, { signal, cache: "no-store" })).json();
}

export type Section = "users" | "areas" | "cameras";

async function save<T>(section: Section, id: number | "new", input: object): Promise<T> {
  const path = id === "new" ? `/${section}` : `/${section}/${id}`;
  return (await apiFetch(path, jsonBody(id === "new" ? "POST" : "PUT", input))).json();
}

export const saveUser = (id: number | "new", input: UserInput) => save<User>("users", id, input);
export const saveArea = (id: number | "new", input: AreaInput) => save<Area>("areas", id, input);
export const saveCamera = (id: number | "new", input: CameraInput) => save<Camera>("cameras", id, input);

export async function deleteEntry(section: Section, id: number) {
  await apiFetch(`/${section}/${id}`, { method: "DELETE" });
}
