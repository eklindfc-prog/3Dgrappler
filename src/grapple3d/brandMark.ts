// Single source of truth for the Grappling Lab interlocking hex-S emblem (100x100 viewBox).
// Uniform stroke (~9.3u) and uniform gap (~3.9u). The lower-right link is the exact
// 180-degree rotation of the upper-left link around (50, 50).
export const GL_LINK_PATH =
  'M 38.6 25.5 ' +
  'L 58.6 25.5 ' +
  'C 60.4 25.5 61.3 26.3 61.9 27.9 ' +
  'L 63.3 32.0 ' +
  'C 63.8 33.5 62.9 34.7 61.2 34.7 ' +
  'L 40.6 34.7 ' +
  'C 39.0 34.7 38.0 35.4 37.2 36.8 ' +
  'L 35.0 40.8 ' +
  'C 34.1 42.4 34.1 44.2 35.0 45.8 ' +
  'L 37.2 49.8 ' +
  'C 38.0 51.2 39.0 51.9 40.6 51.9 ' +
  'L 57.0 51.9 ' +
  'A 4.7 4.7 0 0 1 57.0 61.3 ' +
  'L 38.6 61.3 ' +
  'C 35.0 61.3 32.7 59.8 30.9 56.6 ' +
  'L 26.8 49.1 ' +
  'C 24.9 45.7 24.9 40.9 26.8 37.5 ' +
  'L 30.9 30.2 ' +
  'C 32.7 27.0 35.0 25.5 38.6 25.5 Z';

export const GL_COLORS = {
  dark: {
    primary: '#F4F7FA',
    accent: '#4BE6F5',
  },
  light: {
    primary: '#0F172A',
    accent: '#0891B2',
  },
} as const;
