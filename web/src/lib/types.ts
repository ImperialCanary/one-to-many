// Shared data formats (mirrors python/cwar: pipeline.export_web, author_guidance, study.plan).

export type Vec3 = [number, number, number];

export interface WebPart {
  id: number;
  name: string;
  concept: string;
  label: string;
  n: number;
  centroid: Vec3;
  box_center: Vec3;
  box_half: Vec3;
  obb_center: Vec3;
  obb_axes: [Vec3, Vec3, Vec3]; // rows are axes
  obb_half: Vec3;
  color: Vec3;
}

export interface Landmark {
  id: string;
  position: Vec3;
  hint: string;
}

export interface WebPartMap {
  format: 'cw-partmap-web';
  version: number;
  parts: WebPart[];
  edges: [number, number, number][];
  points: Record<string, Vec3[]>;
  /** Exports since 2026-12-22: one sample per occupied voxel of this size (m); before, 400 random per part. */
  points_voxel_m?: number;
  bounds: { min: Vec3; max: Vec3 };
  object_frame: number[][];
  landmarks?: Landmark[];
  aliases?: Record<string, number>;
  category?: string;
  instance?: string;
  role?: 'reference' | 'target';
}

export interface AnchorContent {
  type: 'instruction' | 'label' | 'glyph';
  text: string;
  step?: number;
  value?: string;
}

export interface Anchor {
  id: string;
  part_id: number;
  part_name: string;
  part_label?: string;
  offset: Vec3;
  position: Vec3;
  content: AnchorContent;
}

export interface GuidanceStep {
  id: string;
  anchor: string;
  text: string;
  target_part?: string;
}

export interface Guidance {
  format: 'cw-guidance';
  version: number;
  id: string;
  title: string;
  category: string;
  reference_instance: string;
  anchors: Anchor[];
  steps: GuidanceStep[];
}

export type Technique = 'plain' | 'confidence' | 'candidates' | 'reference' | 'confirm';
export type ErrorClass = 'correct' | 'geometric' | 'semantic' | 'gross';

export interface Candidate {
  part: number;
  name: string;
  prob: number;
  position: Vec3;
  placed?: boolean; // this entry is the scored placement itself: on a live step always entry 0
}

// ---------------------------------------------------------------- POST /api/transfer (live placement)
// Mirrors TransferService.run / placement_record in python/cwar/server/app.py. Everything the first
// version of the server did not send is optional, so an older server is still read.

export type TransferMethod = 'parts' | 'hybrid' | 'dense';

/** One alternative of a live placement. The server lists them in display order. */
export interface TransferCandidate {
  region?: number;
  region_id?: number | null;
  prob: number;
  uv?: [number, number] | null;
  xyz?: Vec3 | null; // in the frame of the camera that was sent
  xyz_object?: Vec3 | null; // in the target's object frame
  part?: number | null; // the target part it lies on (only with a target)
  placed?: boolean; // the placement's own entry (entry 0 when the placement has a position)
}

export interface TransferPlacement {
  anchor_id: string;
  ref_part?: number;
  region?: number;
  region_id?: number | null;
  uv: [number, number] | null;
  xyz?: Vec3 | null;
  xyz_object: Vec3 | null;
  confidence: number; // of the placement: the match probability, or for a fallback its measured hit rate
  source: string; // 'match' | 'geometry' (fallback) | 'dense' (spot match) | 'none' (nothing placed)
  p_not_visible?: number | null; // the matcher's probability that the part is not in view
  model_source?: string | null;
  confirm_required?: boolean;
  candidates: TransferCandidate[];
  // scoring, only with a target; null where it does not apply
  target_part?: number | null;
  landed_part?: number | null;
  error_class?: string | null; // an ErrorClass, 'missing' (truth known, nothing placed in 3D) or null (not scored)
  semantic_kind?: string | null;
  geometric_kind?: string | null;
  distance_m?: number | null;
  true_position?: Vec3 | null;
  truth_source?: 'spot' | 'offset' | null; // a hand-marked spot, the point derived from the anchor offset, or no truth
  placement_iou?: number | null;
  placement_purity?: number | null;
  placement_coverage?: number | null;
  true_rank?: number | null; // rank, in display order, of the first candidate on the target part
  // dense spot matches only
  similarity?: number | null;
  peak_share?: number | null;
  raw_confidence?: number | null;
}

export interface TransferResponse {
  placements: TransferPlacement[];
  n_segments?: number | null;
  n_inliers?: number | null;
  model?: unknown;
  model_source?: string | null; // 'ransac' | 'canonical' | 'none'; null for method dense
  support?: number | null;
  chance_support?: number | null;
  fallback_hit_rate?: number | null;
  method?: TransferMethod; // the method that ran
  method_requested?: string | null; // the name the caller gave (null: none)
  // who chose the method: the request, the server's CWAR_TRANSFER_METHOD, or the default for the kind of pair
  method_source?: 'request' | 'environment' | 'pair_kind';
  // one line when hybrid, as the default of the pair's kind, could not run and the part matcher ran instead; else null
  method_fallback?: string | null;
  frame?: 'object' | 'world'; // the frame the matching ran in
  canonical?: boolean; // whether the canonical frame competed as an alignment
  canonical_reason?: string;
  confirm_threshold?: number; // the threshold behind every placement's confirm_required
  // dense_method: the method the dense ceiling in use was fitted for (null: not stated, or the code default)
  calibration?: { file: string | null; pair_kind: string; dense_method?: string | null; error?: string; [k: string]: unknown };
}

/**
 * What the runtime logs about a live step (spread into its step_start event) and sends to the console
 * with the display message. The names are those of the transfer response.
 */
export interface LiveInfo {
  live: true;
  source: string; // of the placement, or 'none' (nothing placed) | 'no-frame' | 'error' (no response)
  needs_confirmation?: boolean; // the placement is a guess or below the threshold, whatever the technique does with it
  p_not_visible?: number | null;
  truth_source?: string | null;
  // who applied the error taxonomy: the server, the runtime (a frame without depth, see classifyPlacement), or
  // nobody (null: the step has no truth, and the display's error class 'correct' then means nothing)
  scored_by?: 'server' | 'client' | null;
  target_name?: string; // the name of the part the step is scored against (step_start carries its id as target_part)
  true_rank?: number | null;
  placement_iou?: number | null;
  placement_purity?: number | null;
  placement_coverage?: number | null;
  method?: string | null;
  method_requested?: string | null; // what the plan or the URL asked for; null = the server's default
  // who chose the method ('request' | 'environment' | 'pair_kind') and, when the pair's default could not run and
  // the part matcher ran instead, why. Both null from a server that does not say (before 2026-12-24)
  method_source?: string | null;
  method_fallback?: string | null;
  frame?: string | null;
  canonical?: boolean | null;
  canonical_reason?: string | null;
  model_source?: string | null;
  pair_kind?: string | null;
  similarity?: number | null;
  peak_share?: number | null;
  raw_confidence?: number | null;
  error?: string;
  [k: string]: unknown;
}

export interface Display {
  kind: string;
  error_class: ErrorClass;
  semantic_kind: string | null;
  target_part: number;
  target_name: string;
  displayed_part: number;
  displayed_name: string;
  position: Vec3;
  true_position: Vec3 | null; // null: the step has no truth (a placement the server could not score)
  offset_m: number | null; // null: not scored, as for true_position
  confidence: number;
  candidates: Candidate[];
  source?: string; // live steps: 'match' | 'geometry' (fallback) | 'dense' (spot match)
  p_not_visible?: number | null; // live steps: the matcher's probability that the part is not in view
}

export interface PlanStep {
  index: number;
  step_id: string;
  anchor_id: string;
  text: string;
  part_name: string;
  target_part: number;
  display: Display; // null in plans for live steps until the runtime computes it
  confirm_required: boolean;
  live?: boolean;
  scored?: boolean; // baked plans (scripts/real/build_plan.py): false for a step the transfer had no truth for
}

export interface PlanBlock {
  index: number;
  condition: string;
  technique: Technique;
  task: string;
  target_instance: string;
  reference_instance: string;
  guidance: string;
  steps: PlanStep[];
  questionnaires: string[];
  source?: 'live';
  transfer_method?: TransferMethod; // live blocks: how the server places the anchors; absent = the server's default
}

export interface SessionPlan {
  format: 'cw-session-plan';
  study: string;
  factor: string;
  participant: string;
  index: number;
  blocks: PlanBlock[];
  questionnaires: Record<string, string[]>;
}

export interface TelemetryEvent {
  t: number;
  src: string;
  type: string;
  [k: string]: unknown;
}

export interface InstrumentItem {
  id: string;
  text: string;
  label?: string;
  type: 'scale' | 'text' | 'number' | 'choice' | 'rank';
  min?: number;
  max?: number;
  step?: number;
  anchors?: [string, string];
  options?: string[];
  reverse?: boolean;
}

export interface Instrument {
  id: string;
  title: string;
  instructions: string;
  items: InstrumentItem[];
}
