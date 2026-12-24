// How a live placement is turned into what the techniques show and what the console says about it
// (pure, so it can be unit-tested).

import type { Candidate, Display, ErrorClass, LiveInfo, Technique, TransferPlacement, TransferResponse, Vec3, WebPart } from './types';

/** Mirrors StudyConfig.confirm_threshold (python/cwar/study/design.py), used when the server sends no flag. */
export const LIVE_CONFIRM_THRESHOLD = 0.6;

const dist = (a: Vec3, b: Vec3) => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);

/** Mirror Tolerances.correct_m and Tolerances.lookup_m (python/cwar/errors/taxonomy.py). */
export const CORRECT_M = 0.03;
export const LOOKUP_M = 0.02;

/** What the two functions below need of a PartIndex. */
export interface PartLookup {
  part(pid: number): WebPart | undefined;
  label(pid: number): string;
  adjacent(a: number, b: number): boolean;
}

/**
 * The words for a step's target part, for "Is this the ...?" and "find the ... yourself". A step can have no
 * known target part: the server had no truth for it (a machine without that part, a spot not marked yet), or
 * a baked plan carries null or -1. The step's own part name is used then, never "part null".
 */
export function targetLabel(parts: Pick<PartLookup, 'part' | 'label'>, targetPart: number | null | undefined,
  partName?: string | null): string {
  if (typeof targetPart === 'number' && parts.part(targetPart)) return parts.label(targetPart);
  return (partName ?? '').replace(/_/g, ' ').trim() || 'part';
}

/**
 * The error class of a placement at `distance` metres from the right spot that lies on part `landed` (-1 or
 * null: on no part): the rule of classify() in python/cwar/errors/taxonomy.py, for the one case in which the
 * server cannot apply it. A frame without depth (the WebXR camera path) gives the server no 3D position, so it
 * answers 'missing'; the runtime lifts the pixel onto the registered part map and scores that point here.
 */
export function classifyPlacement(target: number, landed: number | null, distance: number, parts: Pick<PartLookup, 'part' | 'adjacent'>,
  tol = CORRECT_M): { error_class: ErrorClass; semantic_kind: string | null } {
  if (landed === target) return { error_class: distance <= tol ? 'correct' : 'geometric', semantic_kind: null };
  if (landed == null || landed < 0) return { error_class: 'geometric', semantic_kind: null }; // off the object
  const a = parts.part(target)?.concept;
  if (a && a === parts.part(landed)?.concept) return { error_class: 'semantic', semantic_kind: 'repeated' };
  if (parts.adjacent(target, landed)) return { error_class: 'semantic', semantic_kind: 'neighbor' };
  return { error_class: 'gross', semantic_kind: null };
}

/**
 * Candidates in display order: entry 0 is always the scored placement, flagged `placed`.
 *
 * The candidates and confirm techniques pin the step on entry 0, but the matcher lists a part's candidates
 * by probability, and the placement is not always the first of them:
 * - a geometry fallback has no matched segment, so every listed region belongs to another reference part
 *   (on the first real run the step was pinned 4-16 cm from the scored placement);
 * - a match can be the part's second choice, when the one-to-one assignment gave its first choice away.
 * The server sends the list in this order already and flags the placement's entry. For a server that does
 * not, the entry at the placement's position is taken, and when the list does not hold one it is made from
 * the placement, with its confidence as the probability. Entry 0 always takes the position and the part of
 * the placement, so the marker of every technique sits on one point.
 */
export function displayCandidates(placed: { part: number; name: string; confidence: number; position: Vec3 },
  candidates: Candidate[], tol = 1e-3): Candidate[] {
  const flagged = candidates.findIndex((c) => c.placed);
  const own = flagged >= 0 ? flagged : candidates.findIndex((c) => dist(c.position, placed.position) <= tol);
  const first: Candidate = { part: placed.part, name: placed.name, prob: own >= 0 ? candidates[own].prob : placed.confidence,
    position: placed.position, placed: true };
  const rest = candidates.filter((_, i) => i !== own).map((c) => {
    const { placed: _dropped, ...other } = c; // only entry 0 may carry the flag
    return other;
  });
  return [first, ...rest];
}

/**
 * Whether a placement that has a position should be confirmed before the user acts on it: the rule of
 * Placement.needs_confirmation (python/cwar/transfer/placement.py). Anything that is not a matched segment
 * (a geometry fallback, a dense spot match) is a guess whatever number it carries; a match asks when its
 * confidence is below the threshold. The server's own flag wins when it sends one.
 */
export function needsConfirmation(placement: { confidence: number; source: string }, serverFlag?: boolean | null,
  threshold = LIVE_CONFIRM_THRESHOLD): boolean {
  return serverFlag ?? (placement.source !== 'match' || placement.confidence < threshold);
}

/** Whether the confirm-before-proceed prompt fires on a live step: only the confirm technique asks. */
export function liveConfirmRequired(technique: Technique, placement: { confidence: number; source: string },
  serverFlag?: boolean | null, threshold = LIVE_CONFIRM_THRESHOLD): boolean {
  return technique === 'confirm' && needsConfirmation(placement, serverFlag, threshold);
}

/**
 * The transfer method to ask the server for: the runtime page's URL parameter `transfer`, else the plan
 * block's `transfer_method`, else null. Null means the form field is not sent and the server's default
 * applies. The value is not checked here: the server knows its methods and answers 400 for an unknown one.
 */
export function transferMethod(blockField?: string | null, urlParam?: string | null): string | null {
  for (const v of [urlParam, blockField]) {
    const m = (v ?? '').trim().toLowerCase();
    if (m) return m;
  }
  return null;
}

/** What goes into the telemetry of a live step, for the placement of that step (undefined: the server sent none). */
export function liveInfo(res: TransferResponse, p: TransferPlacement | undefined, placed: boolean,
  methodRequested: string | null = null): LiveInfo {
  const info: LiveInfo = {
    live: true, source: p?.source ?? 'none',
    needs_confirmation: !!p && placed && needsConfirmation(p, p.confirm_required),
    p_not_visible: p?.p_not_visible ?? null, true_rank: p?.true_rank ?? null,
    placement_iou: p?.placement_iou ?? null, placement_purity: p?.placement_purity ?? null,
    placement_coverage: p?.placement_coverage ?? null,
    method: res.method ?? null, method_requested: methodRequested,
    method_source: res.method_source ?? null, method_fallback: res.method_fallback ?? null, frame: res.frame ?? null,
    canonical: res.canonical ?? null, canonical_reason: res.canonical_reason ?? null,
    model_source: res.model_source ?? p?.model_source ?? null, pair_kind: res.calibration?.pair_kind ?? null,
  };
  // a server that scores says what it scored against (null: this step has no truth); an older one says nothing
  if (p && p.truth_source !== undefined) info.truth_source = p.truth_source;
  if (p && p.similarity != null) {
    info.similarity = p.similarity;
    info.peak_share = p.peak_share ?? null;
    info.raw_confidence = p.raw_confidence ?? null;
  }
  return info;
}

const KINDS: Record<string, string> = {
  match: 'matched part',
  geometry: 'geometry fallback (no part matched)',
  dense: 'dense spot match',
  none: 'nothing placed',
  'no-frame': 'nothing placed (no camera frame)',
  error: 'nothing placed (the request failed)',
};

/** The kind of a live placement in words, for the experimenter. */
export function placementKind(source: string): string {
  return KINDS[source] ?? source;
}

const pct = (x: number) => `${(x * 100).toFixed(0)}%`;
const TRUTH: Record<string, string> = { spot: 'marked spot', offset: 'point derived from the anchor offset' };

/**
 * The lines of the console's truth panel about a live step (plain text). Line 1 is the kind of placement
 * with its confidence (when something was placed) and P(part not visible) (when the matcher gave one);
 * line 2, when the server said so, is how the transfer ran (ending, when the pair's default method could not
 * run and the part matcher ran instead, with the server's line about it).
 */
export function liveSummary(info: Pick<LiveInfo, 'source'> & Partial<LiveInfo>, display?: Pick<Display, 'confidence'> | null): string[] {
  let first = `live placement: ${placementKind(info.source)}`;
  if (display) first += ` - confidence ${pct(display.confidence)}`;
  if (info.p_not_visible != null) first += ` - P(part not visible) ${pct(info.p_not_visible)}`;
  if (info.error) first += ` - ${info.error}`;
  const how: string[] = [];
  if (info.method) how.push(`method ${info.method}`);
  if (info.pair_kind) how.push(`pair ${info.pair_kind.replace(/_/g, ' ')}`);
  if (info.canonical != null) {
    how.push(`canonical frame ${info.canonical ? 'used' : 'not used'}${info.canonical_reason ? ` (${info.canonical_reason})` : ''}`);
  }
  if (info.truth_source !== undefined && display) {
    how.push(info.truth_source
      ? `scored against the ${TRUTH[info.truth_source] ?? info.truth_source}${info.scored_by === 'client' ? ' by the runtime (the frame had no depth)' : ''}`
      : 'not scored (no truth for this step)');
  }
  // last, so that the start of the line stays as it is: the pair's default method could not run on this step
  if (info.method_fallback) how.push(info.method_fallback);
  return how.length ? [first, `transfer: ${how.join(' - ')}`] : [first];
}

/**
 * The part highlights of the candidates technique: one per part, in the style of the part's best-ranked
 * candidate (rank i gets opacities[i], the first candidate also a box). Two live candidates can lie on one
 * part (a fallback next to a region of the part it fell on), and the overlay keeps one highlight per part:
 * drawn in list order, the later and fainter one would replace the highlight of the placement itself.
 */
export function candidateHighlights(candidates: Pick<Candidate, 'part'>[], opacities: number[],
  resolve: (part: number) => number = (part) => part, rest = 0.3): { part: number; opacity: number; box: boolean }[] {
  const seen = new Set<number>();
  const out: { part: number; opacity: number; box: boolean }[] = [];
  candidates.forEach((c, i) => {
    const part = resolve(c.part);
    if (seen.has(part)) return;
    seen.add(part);
    out.push({ part: c.part, opacity: opacities[i] ?? rest, box: i === 0 });
  });
  return out;
}
