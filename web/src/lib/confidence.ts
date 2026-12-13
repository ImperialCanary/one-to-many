// Technique (a), confidence-styled labels: opacity, outline and hedged wording keyed to confidence.

export type Level = 'high' | 'medium' | 'low';

export interface ConfidenceStyle {
  level: Level;
  opacity: number;
  outline: 'solid' | 'dashed' | 'dotted';
  prefix: string;
  suffix: string;
}

export interface Thresholds {
  high: number;
  low: number;
}

export const DEFAULT_THRESHOLDS: Thresholds = { high: 0.8, low: 0.5 };

export function confidenceStyle(confidence: number, th: Thresholds = DEFAULT_THRESHOLDS): ConfidenceStyle {
  if (confidence >= th.high) return { level: 'high', opacity: 1.0, outline: 'solid', prefix: '', suffix: '' };
  if (confidence >= th.low) return { level: 'medium', opacity: 0.82, outline: 'dashed', prefix: 'Likely: ', suffix: '' };
  return { level: 'low', opacity: 0.6, outline: 'dotted', prefix: 'Possibly: ', suffix: '?' };
}

export function hedged(text: string, s: ConfidenceStyle): string {
  if (!s.prefix && !s.suffix) return text;
  const body = s.prefix ? text.charAt(0).toLowerCase() + text.slice(1) : text;
  return `${s.prefix}${body.replace(/[.!?]$/, '')}${s.suffix}`;
}
