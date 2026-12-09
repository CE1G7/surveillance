import { useEffect, useRef, useState } from "react";
import { DetectionOverlay } from "./DetectionOverlay";
import type { CameraId, DetectionFrame } from "../types";

/** Re-seek only past this drift. Correcting every frame makes playback stutter
 *  worse than the drift it fixes. */
const RESYNC_THRESHOLD_S = 0.35;

interface Props {
  cam: CameraId;
  frame: DetectionFrame | null;
  minConf: number;
  overlay: boolean;
  zoneX?: [number, number];
  sharedX?: [number, number];
  zoneId?: string;
  analysedFps?: number;
  offline: boolean;
  label?: string;
}

/**
 * One camera pane: video plus the detection overlay.
 *
 * The video is slaved to the edge node's playback clock, not played freely.
 * The server says where it is in the recording (`playback_t`) and the element
 * is nudged to match, so a box always belongs to the frame underneath it. In
 * the real system this is where measured glass-to-glass latency goes.
 */
export function CameraPane({ cam, frame, minConf, overlay, zoneX, sharedX, zoneId, analysedFps, offline, label }: Props) {
  const videoRef = useRef<HTMLVideoElement>(null);
  const [dims, setDims] = useState({ w: 0, h: 0 });

  useEffect(() => {
    const v = videoRef.current;
    if (!v || frame?.playback_t == null) return;
    if (Number.isNaN(v.duration) || !v.duration) return;
    if (Math.abs(v.currentTime - frame.playback_t) > RESYNC_THRESHOLD_S) {
      v.currentTime = frame.playback_t;
    }
  }, [frame?.playback_t]);

  const dets = frame?.detections ?? [];
  const inZone = dets.filter((d) => d.in_zone && d.conf >= minConf).length;
  const inShared = dets.filter((d) => d.in_shared_strip && d.conf >= minConf).length;

  return (
    <figure style={{ margin: 0, position: "relative", aspectRatio: "16 / 9", background: "#070A0E",
                     border: "1px solid #1C232C", borderRadius: 8, overflow: "hidden", minWidth: 0 }}>
      <video
        ref={videoRef}
        src={`/media/${cam}.mp4`}
        autoPlay muted loop playsInline
        onLoadedMetadata={(e) => setDims({ w: e.currentTarget.videoWidth, h: e.currentTarget.videoHeight })}
        style={{ position: "absolute", inset: 0, width: "100%", height: "100%",
                 objectFit: "contain", opacity: offline ? 0.25 : 1, filter: offline ? "grayscale(1)" : undefined }}
      />
      {overlay && !offline && (
        <DetectionOverlay detections={dets} sourceWidth={dims.w} sourceHeight={dims.h}
                          minConf={minConf} zoneX={zoneX} sharedX={sharedX} />
      )}

      <figcaption style={{ position: "absolute", left: 8, top: 8, display: "flex", gap: 6, alignItems: "center",
                           fontSize: 11, padding: "4px 8px", borderRadius: 4, background: "rgba(7,10,14,.82)",
                           fontFamily: "ui-monospace, monospace" }}>
        <strong style={{ fontWeight: 600 }}>{label ?? cam}</strong>
        <span style={{ color: "#4A535D" }}>{cam.replace("cam-", "")}</span>
        {analysedFps != null && (
          <span style={{ color: analysedFps <= 1.01 ? "#E7C66B" : "#8A94A0" }}>
            {analysedFps.toFixed(1)} fps
          </span>
        )}
      </figcaption>

      {inShared > 0 && !offline && (
        <span style={{ position: "absolute", left: 8, bottom: 8, fontSize: 10, padding: "3px 7px",
                       borderRadius: 4, background: "rgba(21,32,43,.9)", color: "#9FC6E8",
                       fontFamily: "ui-monospace, monospace", border: "1px solid #24313F" }}>
          {inShared} in shared coverage
        </span>
      )}

      {zoneId && !offline && (
        <span style={{ position: "absolute", right: 8, top: 8, fontSize: 10, padding: "3px 7px", borderRadius: 4,
                       background: inZone ? "rgba(226,75,74,.2)" : "rgba(7,10,14,.82)",
                       color: inZone ? "#FF8A89" : "#5F6973", fontFamily: "ui-monospace, monospace",
                       border: `1px solid ${inZone ? "#E24B4A55" : "transparent"}` }}>
          {zoneId}{inZone ? ` · ${inZone} in zone` : ""}
        </span>
      )}

      {offline && (
        <span style={{ position: "absolute", inset: 0, display: "grid", placeItems: "center",
                       fontSize: 12, color: "#8A94A0", fontFamily: "ui-monospace, monospace" }}>
          no uplink · recording on site
        </span>
      )}
    </figure>
  );
}
