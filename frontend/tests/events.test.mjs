import test from "node:test";
import assert from "node:assert/strict";
import { mergeEvents, videoSource } from "../src/lib/eventStore.ts";

const photo = { id: "open", seq: 1, detected_at: new Date(0).toISOString(),
  has_clip: false, clip_url: null, snapshot_url: "photo", starred: false };
const clip = { ...photo, seq: 5, has_clip: true, clip_url: "movie?old", snapshot_url: "photo?new" };
const initial = { recent: new Map([[photo.id, photo]]), opened: photo };

test("open detail goes from snapshot to clip, ignores stale and unrelated GETs", () => {
  const live = mergeEvents(initial, [clip]);
  assert.equal(live.opened.clip_url, "movie?old");
  assert.equal(live.opened.snapshot_url, "photo?new");
  assert.equal(videoSource(photo, clip, null), "movie?old");
  assert.equal(mergeEvents(live, [photo], photo.id).opened, clip);
  assert.equal(mergeEvents(live, [{ ...clip, id: "other" }], photo.id).recent.size, 1);
  assert.equal(mergeEvents({ ...live, opened: null }, [clip], photo.id).opened, null);
  assert.equal(mergeEvents(initial, [clip, photo]).recent.get(photo.id), clip);
});

test("200 newest UUIDs plus an evicted, still live detail", () => {
  const burst = Array.from({ length: 250 }, (_, n) =>
    ({ ...photo, detected_at: new Date(n + 1).toISOString(), id: String(n) }));
  const state = mergeEvents(mergeEvents(initial, burst), [clip]);
  assert.equal(state.recent.size, 200);
  assert.equal([...state.recent.keys()].at(-1), "50");
  assert.equal(state.opened, clip);
  assert.equal(mergeEvents(state, [photo], photo.id).opened, clip);
});

test("star does not reload video, equal seq can renew an expired signature", () => {
  const star = { ...clip, seq: 6, starred: true, clip_url: "movie?star" };
  const signed = { ...star, clip_url: "movie?fresh" };
  assert.equal(videoSource(clip, star, clip.clip_url), "movie?old");
  const state = mergeEvents(mergeEvents(initial, [clip, star]), [signed], star.id);
  assert.equal(state.opened, signed);
  assert.equal(videoSource(star, signed, clip.clip_url), "movie?fresh");
});

test("reconciliation renews thumbnails without replacing a playing detail", () => {
  const live = mergeEvents(initial, [clip]);
  const fresh = { ...clip, snapshot_url: "photo?renewed", clip_url: "movie?renewed" };
  const state = mergeEvents(live, [fresh, photo]);
  assert.equal(state.opened, clip);
  assert.deepEqual(state.recent.get(clip.id), fresh);
  const closed = mergeEvents({ ...live, opened: null }, [fresh]);
  assert.equal(closed.recent.get(clip.id).snapshot_url, fresh.snapshot_url);
  assert.equal(closed.opened, null);
});

// --- P1 #17: initial GET failure and reconciliation after an SSE interruption ---------
import { advanceCursor, backoffMs, streamHeaders, syncEvents } from "../src/lib/eventSync.ts";

const ev = (id, seq) => ({ ...photo, id, seq, detected_at: new Date(seq * 1000).toISOString() });

async function* messages(list) {
  for (const msg of list) yield msg;
}

function harness({ lists, streams, fatal = () => false }) {
  const ctrl = new AbortController();
  const log = [];
  const merged = [];
  const deps = {
    signal: ctrl.signal,
    async list() {
      log.push("list");
      const next = lists.shift();
      if (next instanceof Error) throw next;
      return next;
    },
    async openStream(headers) {
      log.push(["stream", headers]);
      const next = streams.shift();
      if (!next) return (async function* () { ctrl.abort(); })();  // the test ends here
      if (next instanceof Error) throw next;
      return messages(next);
    },
    merge(items) { merged.push(...items.map(e => e.seq)); },
    setStream(state) { log.push(state); },
    async sleep(ms) { log.push(["sleep", ms]); },
    onReconnected() { log.push("reconnected"); },
    isFatal: fatal,
  };
  return { deps, log, merged, ctrl };
}

test("a failed initial GET is retried before any stream: never a stream without a baseline", async () => {
  const h = harness({
    lists: [new Error("502"), new Error("timeout"), [ev("a", 7), ev("b", 3)]],
    streams: [],
  });
  await syncEvents(h.deps);
  const firstStream = h.log.findIndex(x => Array.isArray(x) && x[0] === "stream");
  assert.deepEqual(h.log.slice(0, firstStream), ["list", "reconnecting", ["sleep", 1000], "list",
    "reconnecting", ["sleep", 2000], "list"]);
  assert.deepEqual(h.log[firstStream], ["stream", { "Last-Event-ID": "7" }]);  // cursor from the baseline
  assert.deepEqual(h.merged, [7, 3]);
});

test("after an SSE interruption the list is reconciled and the confirmed cursor is kept", async () => {
  const h = harness({
    lists: [[ev("a", 7)], [ev("late", 9), ev("a", 7)]],
    streams: [[{ event: "event", id: "8", data: JSON.stringify(ev("b", 8)) }]],  // then the stream ends
  });
  await syncEvents(h.deps);
  const streams = h.log.filter(x => Array.isArray(x) && x[0] === "stream").map(x => x[1]);
  assert.deepEqual(streams, [{ "Last-Event-ID": "7" }, { "Last-Event-ID": "8" }]);
  assert.equal(h.log.filter(x => x === "list").length, 2);             // initial + reconciliation
  const reconnect = h.log.indexOf("reconnecting");
  assert.equal(h.log[reconnect + 2], "list");                           // listed again before resuming
  assert.deepEqual(h.merged, [7, 8, 9, 7]);                             // the missed event is merged
  assert.ok(h.log.includes("reconnected"));
});

test("a failed reconciliation resumes from the confirmed cursor; 401 stops everything", async () => {
  const h = harness({
    lists: [[ev("a", 4)], new Error("down")],
    streams: [[{ event: "event", id: "5", data: JSON.stringify(ev("b", 5)) }]],
  });
  await syncEvents(h.deps);
  const streams = h.log.filter(x => Array.isArray(x) && x[0] === "stream").map(x => x[1]);
  assert.deepEqual(streams, [{ "Last-Event-ID": "4" }, { "Last-Event-ID": "5" }]);

  const unauthorized = Object.assign(new Error("401"), { status: 401 });
  const dead = harness({ lists: [unauthorized], streams: [[]], fatal: e => e.status === 401 });
  await syncEvents(dead.deps);
  assert.deepEqual(dead.log, ["list"]);                                 // no stream, no retry loop
});

test("cursor helpers: monotonic, empty area has a cursor, bounded backoff", () => {
  assert.equal(advanceCursor(null, []), null);
  assert.equal(advanceCursor(0, []), 0);
  assert.equal(advanceCursor(8, [3, Number.NaN, 5]), 8);
  assert.equal(advanceCursor(8, [9]), 9);
  assert.deepEqual(streamHeaders(null), {});
  assert.deepEqual(streamHeaders(0), { "Last-Event-ID": "0" });
  assert.equal(backoffMs(0), 1000);
  assert.equal(backoffMs(50), 15_000);
});

test("the first live alert after an empty baseline survives a reconnect", async () => {
  const { readSse } = await import("../src/utils/sse.ts");
  const first = ev("first", 3);
  const bytes = new TextEncoder().encode(`id: 3\r\nevent: event\r\ndata: ${JSON.stringify(first)}\r\n\r\n`);
  const body = new ReadableStream({
    start(controller) {
      controller.enqueue(bytes.slice(0, 4));
      controller.enqueue(bytes.slice(4));
      controller.close();
    },
  });
  const cursors = [];
  let store = { recent: new Map(), opened: null };
  const { ctrl, deps } = harness({ lists: [[], []], streams: [] });
  await syncEvents({
    ...deps,
    merge(items) { store = mergeEvents(store, items); },
    async openStream(headers) {
      cursors.push(headers["Last-Event-ID"]);
      if (cursors.length > 1) ctrl.abort();
      return readSse(body);
    },
  });
  assert.deepEqual(cursors, ["0", "3"]);
  assert.deepEqual([...store.recent.values()], [first]);
});
