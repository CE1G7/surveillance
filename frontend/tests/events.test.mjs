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
