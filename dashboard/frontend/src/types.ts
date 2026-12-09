// ---------------------------------------------------------------------------
// Wire contract — operator console, Project 9 (Group 7).
//
// Mapped to the project's own requirement IDs. Keep those IDs in commit
// messages: the group and the supervisor use them.
//
// NOTE ON SCOPE: the drone is flown manually and exposes NO telemetry to the
// edge device (Mavic Air, controller mode, no usable SDK). There is therefore
// no battery / altitude / RC-link data anywhere in this system. Any UI showing
// it would be fiction.
// ---------------------------------------------------------------------------

/** Normalised bbox, top-left origin, 0..1 of the ORIGINAL frame. Never pixels. */
export type BBox = [x: number, y: number, w: number, h: number];

/**
 * Fixed cameras watch the perimeter continuously from different positions.
 * Their fields of view partially overlap: a person crossing the shared strip
 * is seen by both, and each camera's tracker gives them a DIFFERENT local id,
 * because the trackers are independent. Reconciling those two ids is the
 * cross-camera association problem (see `correlation_id`).
 *
 * The drone feed exists only while airborne, and is an inspection tool, not a
 * detection source.
 */
export type CameraId = "cam-plaza-west" | "cam-plaza-east" | "cam-drone";

export type ZoneId = string;

export type EventStatus = "new" | "acknowledged" | "dismissed";

export type Role = "operator" | "admin";

/**
 * A detection event. FR-04: events are generated ONLY for persons detected
 * inside a configured surveillance zone, so `zone_id` is mandatory -- an event
 * that cannot name its zone should not have been created.
 */
export interface DetectionEvent {
  event_id: string;
  /**
   * FR-10. Events are stored locally while the uplink is down and delivered
   * after reconnection WITHOUT DUPLICATES. A redelivered event carries the same
   * key; the client must drop the second copy. Without this, one outage turns
   * into a screen full of repeated alerts.
   */
  idempotency_key: string;
  /** UTC seconds, edge clock. */
  ts: number;
  camera_id: CameraId;
  zone_id: ZoneId;
  conf: number;
  bbox: BBox;
  model_version: string;
  track_id?: number;
  snapshot_ref: string;
  clip_ref: string;
  status: EventStatus;
  /** Set when the event was held on the edge through an outage. */
  delivered_late?: boolean;
  /**
   * Shared by events the edge believes describe the SAME physical person seen
   * by more than one camera. Two cameras watching one intruder must raise one
   * alert, not two -- otherwise the operator's count is wrong exactly when it
   * matters most.
   *
   * The association here is naive: same moment, both sightings inside the
   * cameras' shared strip. It uses no appearance features, so it will fail
   * when two people are in the strip at once. Proper cross-camera re-
   * identification is out of scope for this project and is named as such.
   */
  correlation_id?: string;
  /** Other cameras that reported the same person at the same moment. */
  also_seen_by?: CameraId[];
}

/**
 * Live detections for the overlay. Separate from events: most detections never
 * become events (FR-04 -- only those inside a zone do).
 */
export interface LiveDetection {
  cls: "person";
  conf: number;
  bbox: BBox;
  track_id?: number;
  zone_id?: ZoneId;
  in_zone: boolean;
  /** Inside the strip both cameras can see. */
  in_shared_strip?: boolean;
}

export interface DetectionFrame {
  type: "detections";
  ts: number;
  camera_id: CameraId;
  frame_id: number;
  /** Position in the recording this frame belongs to, seconds. The dashboard
   *  slaves the video element to it so a box always sits on its own frame.
   *  In the live system this is replaced by measured glass-to-glass latency. */
  playback_t?: number;
  detections: LiveDetection[];
}

export type UplinkState = "online" | "degraded" | "offline";

/**
 * Edge node health. This replaces the drone-telemetry panel, which described
 * data the system cannot produce.
 *
 * QR-02: each camera analysed at least once per second while the drone stream
 * is active. D5 (priority mode): while the drone is airborne its stream takes
 * most of the GPU and the fixed cameras drop to ~1 fps ANALYSED -- they never
 * stop RECORDING. The dashboard makes this visible rather than hiding it,
 * because a silently reduced perimeter is exactly the gap an attacker would
 * want to create.
 */
export interface NodeStatus {
  type: "node_status";
  ts: number;
  node_id: string;
  uplink: UplinkState;
  /** Round trip edge <-> cloud, ms. Feeds the QR-04 budget. */
  uplink_ms: number | null;
  /** FR-10: events held on the edge, waiting for the uplink to return. */
  queued_events: number;
  /** D5. True while the drone stream is being prioritised. */
  priority_mode: boolean;
  /** Analysed frames per second, per camera. QR-02 floor is 1.0. */
  analysed_fps: Record<CameraId, number>;
  /** Cameras still recording even when analysis is reduced. */
  recording: CameraId[];
  model_version: string;
}

export type StreamMessage = DetectionFrame | NodeStatus;

/** FR-19 / FR-20: roles are enforced SERVER-SIDE. The UI reflects the
 *  authorisation decision; it does not make it. Hiding a control is a courtesy
 *  to the operator, never a security boundary. */
export interface Session {
  user: string;
  role: Role;
}
