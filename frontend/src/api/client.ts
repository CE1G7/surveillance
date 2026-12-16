import { API_URL } from "../config";

export const mediaUrl = (path: string) => `${API_URL}${path}`;

export function request(path: string, init?: RequestInit) {
  return fetch(`${API_URL}/api/v1${path}`, init);
}

export function jsonBody(method: "POST" | "PUT" | "PATCH", body: object): RequestInit {
  return { method, headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) };
}

export class ApiError extends Error {
  constructor(public status: number, message: string) {
    super(message);
  }
}

export async function assertOk(response: Response) {
  if (response.ok) return response;
  let message = `${response.status} ${response.statusText}`.trim();
  try {
    const body = await response.json();
    if (typeof body?.detail === "string") message = body.detail;
    else if (Array.isArray(body?.detail)) {
      const details = body.detail.flatMap((entry: { msg?: unknown; loc?: unknown } | null) => {
        if (typeof entry?.msg !== "string") return [];
        const field = Array.isArray(entry.loc) ? entry.loc.slice(1).join(".") : "";
        return [field ? `${field}: ${entry.msg}` : entry.msg];
      });
      if (details.length) message = details.join("; ");
    }
  } catch { /* The response may not be JSON. */ }
  throw new ApiError(response.status, message);
}
