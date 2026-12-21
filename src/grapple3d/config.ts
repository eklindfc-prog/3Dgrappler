export type ViewerTheme = 'dark' | 'light';
export type KitStyle = 'short' | 'long' | 'clean';
export type QualityMode = 'auto' | 'mobile' | 'high' | 'ultra';
export type ResolvedQuality = 'mobile' | 'high' | 'ultra';

/** Always uses the anatomical CC0 GLB athlete (public/models/athlete.glb). */
export const USE_GLB_ATHLETE = true;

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
  /** Controls athletic fade taper height on sides/nape (0 = classic short crop, 1 = tighter high fade). */
  hairFadeHeight?: number;
}

export interface Grapple3DConfig {
  roughness: number;
  metalness: number;
  rimIntensity: number;
  keyIntensity: number;
  envIntensity: number;
  limbThicknessScale: number;
  antiClip: boolean;
  contactAo: boolean;
  quality: QualityMode;
  kitStyle: KitStyle;
  theme: ViewerTheme;
  players: [PlayerPalette, PlayerPalette];
}

export function resolveQualityTier(mode: QualityMode): ResolvedQuality {
  if (mode !== 'auto') return mode;
  if (typeof window === 'undefined') return 'high';
  const isTouch = navigator.maxTouchPoints > 1;
  const isSmall = window.innerWidth < 820;
  return isTouch || isSmall ? 'mobile' : 'high';
}

export const THEME_SURFACES: Record<ViewerTheme, { bg: string; matBase: string; matSeam: string }> = {
  dark: {
    bg: '#0f141f',
    matBase: '#1d2430',
    matSeam: '#11161f',
  },
  light: {
    bg: '#dfe6ef',
    matBase: '#cfd7e2',
    matSeam: '#adb8c7',
  },
};

export const DEFAULT_GRAPPLE3D_CONFIG: Grapple3DConfig = {
  roughness: 0.86,
  metalness: 0.0,
  rimIntensity: 1.35,
  keyIntensity: 1.75,
  envIntensity: 0.40,
  limbThicknessScale: 0.92,
  antiClip: true,
  contactAo: true,
  quality: 'auto',
  kitStyle: 'short',
  theme: 'dark',
  players: [
    {
      rashguard: '#1E58B8',
      sleeve: '#143B7D',
      panelDark: '#0C2148',
      stripe: '#F2F6FF',
      accent: '#60A5FA',
      shorts: '#1D2430',
      spats: '#162F59',
      skin: '#C48A68',
      palm: '#D6AA8E',
      sole: '#825B45',
      hair: '#2B1E17',
      hairFadeHeight: 0.0,
    },
    {
      rashguard: '#B42331',
      sleeve: '#7D1723',
      panelDark: '#470D14',
      stripe: '#FAF3F0',
      accent: '#F87171',
      shorts: '#271E23',
      spats: '#5E161E',
      skin: '#AA7254',
      palm: '#C29478',
      sole: '#6C4936',
      hair: '#151212',
      hairFadeHeight: 0.48,
    },
  ],
};
