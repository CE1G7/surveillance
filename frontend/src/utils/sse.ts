/**
 * Server-Sent Events over fetch(). The browser's EventSource can't send an
 * Authorization header, which /api/v1/events/stream requires.
 */
export interface SseMessage {
  id?: string;
  event?: string;
  data: string;
}

export async function* readSse(body: ReadableStream<Uint8Array>): AsyncGenerator<SseMessage> {
  const reader = body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  let msg: Partial<SseMessage> = {};
  try {
    while (true) {
      const { value, done } = await reader.read();
      if (done) return;
      buffer += decoder.decode(value, { stream: true });
      let nl: number;
      while ((nl = buffer.indexOf("\n")) >= 0) {
        const line = buffer.slice(0, nl).replace(/\r$/, "");
        buffer = buffer.slice(nl + 1);
        if (line === "") {                       // blank line ends a message
          if (msg.data !== undefined) yield { id: msg.id, event: msg.event, data: msg.data };
          msg = {};
          continue;
        }
        if (line.startsWith(":")) continue;      // comment, e.g. keep-alive
        const colon = line.indexOf(":");
        const field = colon < 0 ? line : line.slice(0, colon);
        const value = colon < 0 ? "" : line.slice(colon + 1).replace(/^ /, "");
        if (field === "data") msg.data = msg.data === undefined ? value : `${msg.data}\n${value}`;
        else if (field === "id") msg.id = value;
        else if (field === "event") msg.event = value;
      }
    }
  } finally {
    await reader.cancel().catch(() => {});
    reader.releaseLock();
  }
}
