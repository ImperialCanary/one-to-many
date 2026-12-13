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
  true_position: Vec3;
  offset_m: number;
  confidence: number;
  candidates: Candidate[];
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
