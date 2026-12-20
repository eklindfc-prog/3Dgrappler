export type ViewerTheme = 'dark' | 'light';
export type KitStyle = 'short' | 'long' | 'clean';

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
  beardStrength: number;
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

export const THEME_SURFACES: Record<ViewerTheme, { bg: string; matBase: string; matSeam: string }> = {
  dark: {
    bg: '#10141a',
    matBase: '#202630',
    matSeam: '#141921',
  },
  light: {
    bg: '#e2e7ed',
    matBase: '#cfd6e0',
    matSeam: '#b4becb',
  },
};

export const DEFAULT_GRAPPLE3D_CONFIG: Grapple3DConfig = {
  roughness: 0.78,
  metalness: 0.01,
  rimIntensity: 0.88,
  keyIntensity: 1.18,
  envIntensity: 0.64,
  limbThicknessScale: 0.92,
  antiClip: true,
  kitStyle: 'short',
  theme: 'dark',
  players: [
    {
      // Player 0 (Blue — Short-Sleeve Pro No-Gi Kit, clean-shaven athletic fade)
      rashguard: '#1F56B0',
      sleeve: '#153A7A',
      panelDark: '#0D2147',
      stripe: '#EEF4FF',
      accent: '#60A5FA',
      shorts: '#181E28',
      spats: '#162D54',
      skin: '#C48E6E',
      palm: '#DAB095',
      sole: '#805944',
      hair: '#221914',
      beardStrength: 0.0,
    },
    {
      // Player 1 (Red — Short-Sleeve Pro No-Gi Kit, subtle athletic stubble/beard contrast)
      rashguard: '#AD2430',
      sleeve: '#7A1822',
      panelDark: '#470D14',
      stripe: '#F8F2F0',
      accent: '#F87171',
      shorts: '#20191D',
      spats: '#59161D',
      skin: '#B27C5E',
      palm: '#CCA084',
      sole: '#734E3A',
      hair: '#171211',
      beardStrength: 0.42,
    },
  ],
};
