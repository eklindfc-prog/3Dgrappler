export type ViewerTheme = 'dark' | 'light';

export interface PlayerPalette {
  rashguard: string;
  shorts: string;
  spats: string;
  skin: string;
  palm: string;
  sole: string;
}

export interface Grapple3DConfig {
  roughness: number;
  metalness: number;
  rimIntensity: number;
  keyIntensity: number;
  envIntensity: number;
  limbThicknessScale: number;
  theme: ViewerTheme;
  players: [PlayerPalette, PlayerPalette];
}

export const THEME_SURFACES: Record<ViewerTheme, { bg: string; mat: string; gridMajor: string; gridMinor: string }> = {
  dark: {
    bg: '#0e1116',
    mat: '#19202a',
    gridMajor: '#2b3544',
    gridMinor: '#1f2733',
  },
  light: {
    bg: '#dfe4ea',
    mat: '#cfd6de',
    gridMajor: '#aeb8c4',
    gridMinor: '#c1c9d3',
  },
};

export const DEFAULT_GRAPPLE3D_CONFIG: Grapple3DConfig = {
  roughness: 0.80,
  metalness: 0.02,
  rimIntensity: 0.85,
  keyIntensity: 1.40,
  envIntensity: 0.72,
  limbThicknessScale: 1.0,
  theme: 'dark',
  players: [
    {
      rashguard: '#4571A0',
      shorts: '#222934',
      spats: '#315073',
      skin: '#CCB5A0',
      palm: '#E6D4C2',
      sole: '#7B6A5C',
    },
    {
      rashguard: '#BD5443',
      shorts: '#2E2323',
      spats: '#8F3E31',
      skin: '#CCB5A0',
      palm: '#E6D4C2',
      sole: '#7B6A5C',
    },
  ],
};
