export type ViewerTheme = 'dark' | 'light';
export type KitStyle = 'pro' | 'clean';

export interface PlayerPalette {
  rashguard: string;
  sleeve: string;
  panelDark: string;
  stripe: string;
  accent: string;
  shorts: string;
  spats: string;
  skin: string;
  palm: string;
  sole: string;
  hair: string;
}

export interface Grapple3DConfig {
  roughness: number;
  metalness: number;
  rimIntensity: number;
  keyIntensity: number;
  envIntensity: number;
  limbThicknessScale: number;
  antiClip: boolean;
  kitStyle: KitStyle;
  theme: ViewerTheme;
  players: [PlayerPalette, PlayerPalette];
}

export const THEME_SURFACES: Record<ViewerTheme, { bg: string; mat: string; gridMajor: string; gridMinor: string }> = {
  dark: {
    bg: '#0e1116',
    mat: '#181f29',
    gridMajor: '#2a3545',
    gridMinor: '#1e2632',
  },
  light: {
    bg: '#e2e7ed',
    mat: '#d3dae2',
    gridMajor: '#b2bcc8',
    gridMinor: '#c5cdd7',
  },
};

export const DEFAULT_GRAPPLE3D_CONFIG: Grapple3DConfig = {
  roughness: 0.72,
  metalness: 0.02,
  rimIntensity: 0.90,
  keyIntensity: 1.24,
  envIntensity: 0.66,
  limbThicknessScale: 0.92,
  antiClip: true,
  kitStyle: 'pro',
  theme: 'dark',
  players: [
    {
      // Player 0 (Blue — Pro Competition Royal/Navy No-Gi Kit)
      rashguard: '#1F56B0',
      sleeve: '#112D63',
      panelDark: '#0C1B3B',
      stripe: '#EEF4FF',
      accent: '#60A5FA',
      shorts: '#181F2B',
      spats: '#162D54',
      skin: '#BE8666',
      palm: '#D6A68A',
      sole: '#7B5440',
      hair: '#241A14',
    },
    {
      // Player 1 (Red — Pro Competition Crimson/Charcoal No-Gi Kit)
      rashguard: '#AD2430',
      sleeve: '#69121B',
      panelDark: '#3E0B11',
      stripe: '#F8F2F0',
      accent: '#F87171',
      shorts: '#22191E',
      spats: '#59161D',
      skin: '#A77053',
      palm: '#C39175',
      sole: '#6B4634',
      hair: '#171211',
    },
  ],
};
