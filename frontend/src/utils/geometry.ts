import type { Zone } from "../api/types";

type Point = Zone["polygon"][number];

export function validPolygon(points: Point[]) {
  if (points.length < 3 || new Set(points.map((point) => point.join(","))).size !== points.length) return false;
  const signedArea = points.reduce((sum, [x, y], index) => {
    const [nextX, nextY] = points[(index + 1) % points.length];
    return sum + x * nextY - nextX * y;
  }, 0);
  return Math.abs(signedArea) > 1e-10
    && points.every((point) => point.every((coordinate) => coordinate >= 0 && coordinate <= 1));
}
