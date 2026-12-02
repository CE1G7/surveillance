import { useEffect, useRef } from "react";
import type { LiveDetection } from "../types";

const IN_ZONE = "#E24B4A";     // inside a surveillance zone -- will raise an event
const OUT_ZONE = "#5F5E5A";    // seen, but outside any zone -- no event (FR-04)

interface Props {
  detections: LiveDetection[];
  sourceWidth: number;
  sourceHeight: number;
  minConf: number;
  /** Normalised x-range of the configured zone, drawn so the operator can see
   *  why a detection did or did not become an event. */
  zoneX?: [number, number];
  /** Normalised x-range of the strip the other camera also covers. Drawn so
   *  the operator can tell at a glance where coverage is doubled and, by
   *  implication, where it is not. */
  sharedX?: [number, number];
}

/**
 * Draws normalised bounding boxes over a video element.
 *
 * The letterbox maths is the whole point. A video with `object-fit: contain`
 * does not fill its element -- it is scaled to fit and centred, leaving bars
 * on two sides. Multiplying a normalised box by the ELEMENT size, the obvious
 * thing to write, puts every box slightly in the wrong place in a way that
 * looks almost right and survives review. Boxes map onto the displayed rect.
 */
export function DetectionOverlay({ detections, sourceWidth, sourceHeight, minConf, zoneX, sharedX }: Props) {
  const ref = useRef<HTMLCanvasElement>(null);

  useEffect(() => {
    const canvas = ref.current;
    const ctx = canvas?.getContext("2d");
    if (!canvas || !ctx) return;

    const rect = canvas.getBoundingClientRect();
    const dpr = window.devicePixelRatio || 1;
    if (canvas.width !== rect.width * dpr || canvas.height !== rect.height * dpr) {
      canvas.width = rect.width * dpr;
      canvas.height = rect.height * dpr;
    }
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, rect.width, rect.height);
    if (!sourceWidth || !sourceHeight) return;

    const scale = Math.min(rect.width / sourceWidth, rect.height / sourceHeight);
    const dispW = sourceWidth * scale, dispH = sourceHeight * scale;
    const offX = (rect.width - dispW) / 2, offY = (rect.height - dispH) / 2;

    if (zoneX) {
      ctx.fillStyle = "rgba(226,75,74,0.07)";
      ctx.fillRect(offX + zoneX[0] * dispW, offY, (zoneX[1] - zoneX[0]) * dispW, dispH);
      ctx.strokeStyle = "rgba(226,75,74,0.35)";
      ctx.setLineDash([5, 4]);
      ctx.lineWidth = 1;
      ctx.strokeRect(offX + zoneX[0] * dispW, offY + 1, (zoneX[1] - zoneX[0]) * dispW, dispH - 2);
      ctx.setLineDash([]);
    }

    if (sharedX) {
      // Hatching, not a second fill: colour alone would compete with the zone.
      const sx = offX + sharedX[0] * dispW;
      const sw = (sharedX[1] - sharedX[0]) * dispW;
      ctx.save();
      ctx.beginPath();
      ctx.rect(sx, offY, sw, dispH);
      ctx.clip();
      ctx.strokeStyle = "rgba(159,198,232,0.16)";
      ctx.lineWidth = 1;
      for (let x = sx - dispH; x < sx + sw; x += 14) {
        ctx.beginPath();
        ctx.moveTo(x, offY + dispH);
        ctx.lineTo(x + dispH, offY);
        ctx.stroke();
      }
      ctx.restore();
      ctx.strokeStyle = "rgba(159,198,232,0.45)";
      ctx.setLineDash([2, 3]);
      ctx.lineWidth = 1;
      ctx.beginPath();
      const edge = sharedX[0] > 0.5 ? sx : sx + sw;
      ctx.moveTo(edge, offY);
      ctx.lineTo(edge, offY + dispH);
      ctx.stroke();
      ctx.setLineDash([]);
    }

    ctx.font = "600 12px Inter, system-ui, sans-serif";
    ctx.textBaseline = "top";

    for (const d of detections) {
      if (d.conf < minConf) continue;
      const [nx, ny, nw, nh] = d.bbox;
      const x = offX + nx * dispW, y = offY + ny * dispH;
      const w = nw * dispW, h = nh * dispH;
      const color = d.in_zone ? IN_ZONE : OUT_ZONE;

      ctx.globalAlpha = 0.45 + 0.55 * Math.min(1, (d.conf - 0.2) / 0.6);
      ctx.strokeStyle = color;
      ctx.lineWidth = d.in_zone ? 2 : 1.25;
      ctx.strokeRect(x, y, w, h);

      // Ground-contact point: the pixel the zone test uses. Drawing it lets an
      // operator see why a person counted as inside or outside the zone.
      ctx.fillStyle = color;
      ctx.beginPath();
      ctx.arc(x + w / 2, y + h, 3, 0, Math.PI * 2);
      ctx.fill();

      if (d.in_zone) {
        const label = `${d.track_id != null ? `#${d.track_id} ` : ""}${(d.conf * 100).toFixed(0)}% · ${d.zone_id ?? ""}`;
        const tw = ctx.measureText(label).width;
        ctx.globalAlpha = 1;
        ctx.fillStyle = color;
        ctx.fillRect(x, Math.max(0, y - 18), tw + 10, 18);
        ctx.fillStyle = "#FFFFFF";
        ctx.fillText(label, x + 5, Math.max(0, y - 18) + 3);
      }
    }
    ctx.globalAlpha = 1;
  }, [detections, sourceWidth, sourceHeight, minConf, zoneX, sharedX]);

  return <canvas ref={ref} style={{ position: "absolute", inset: 0, width: "100%", height: "100%", pointerEvents: "none" }} />;
}
