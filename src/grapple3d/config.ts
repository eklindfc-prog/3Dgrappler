export type ViewerTheme = 'dark' | 'light';
export type KitStyle = 'short' | 'long' | 'clean';
export type QualityMode = 'auto' | 'mobile' | 'high' | 'ultra';
export type ResolvedQuality = 'mobile' | 'high' | 'ultra';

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
    bg: '#0f1319',
    matBase: '#1f252f',
    matSeam: '#12161d',
  },
  light: {
    bg: '#e2e7ed',
    matBase: '#cfd6e0',
    matSeam: '#aeb9c7',
  },
};

export const DEFAULT_GRAPPLE3D_CONFIG: Grapple3DConfig = {
  roughness: 0.78,
  metalness: 0.01,
  rimIntensity: 0.85,
  keyIntensity: 1.32,
  envIntensity: 0.58,
  limbThicknessScale: 0.92,
  antiClip: true,
  contactAo: true,
  quality: 'auto',
  kitStyle: 'short',
  theme: 'dark',
  players: [
    {
      rashguard: '#1F56B0',
      sleeve: '#153A7A',
      panelDark: '#0D2147',
      stripe: '#EEF4FF',
      accent: '#60A5FA',
      shorts: '#171D26',
      spats: '#162D54',
      skin: '#C89272',
      palm: '#DDB49A',
      sole: '#835C47',
      hair: '#241A15',
    },
    {
      rashguard: '#AD2430',
      sleeve: '#7A1822',
      panelDark: '#470D14',
      stripe: '#F8F2F0',
      accent: '#F87171',
      shorts: '#20191D',
      spats: '#59161D',
      skin: '#B57F61',
      palm: '#CFA488',
      sole: '#75503C',
      hair: '#171211',
    },
  ],
};
