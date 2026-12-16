// Deterministic categorical-palette checks: OKLCH bands/chroma, OKLab separation,
// Machado-Oliveira-Fernandes CVD simulation, and WCAG contrast.
//
// Source/license notice: the checks and thresholds follow Anthropic's bundled
// `dataviz` skill (`scripts/validate_palette.js` and `references/color-formula.md`,
// inspected 2026-12-16). That distribution exposed no general license for the
// validator file, so this is an independent implementation of its documented
// checks rather than copied source. Its separate Color.js/APCA MIT-licensed
// portion is neither copied nor needed here. Mathematical references:
// - OKLab/OKLCH: Björn Ottosson, https://bottosson.github.io/posts/oklab/
// - CVD matrices (severity 1.0): Machado, Oliveira & Fernandes, "A
//   Physiologically-based Model for Simulation of Color Vision Deficiency",
//   IEEE TVCG 15(6), 2009, doi:10.1109/TVCG.2009.113.
// No temporary skill path or third-party runtime package is referenced.

const BAND = { light: [0.43, 0.78], dark: [0.48, 0.7] };
const DEFAULT_SURFACE = { light: '#ffffff', dark: '#191919' };
const CHROMA_FLOOR = 0.10;
const CVD_TARGET = 8;
const CVD_FLOOR = 6;
const NORMAL_FLOOR = 15;
const CONTRAST_MIN = 3;
const CVD_MATRIX = {
  protan: [
    [0.152286, 1.052583, -0.204868],
    [0.114503, 0.786281, 0.099216],
    [-0.003882, -0.048116, 1.051998],
  ],
  deutan: [
    [0.367322, 0.860646, -0.227968],
    [0.280085, 0.672501, 0.047413],
    [-0.011820, 0.042940, 0.968881],
  ],
  tritan: [
    [1.255528, -0.076749, -0.178779],
    [-0.078411, 0.930809, 0.147602],
    [0.004733, 0.691367, 0.303900],
  ],
};

function linearRgb(hex) {
  if (typeof hex !== 'string' || !/^#[0-9a-fA-F]{6}$/.test(hex)) {
    throw new Error(`expected #rrggbb color, received ${String(hex)}`);
  }
  return [1, 3, 5].map((start) => {
    const srgb = Number.parseInt(hex.slice(start, start + 2), 16) / 255;
    return srgb <= 0.04045 ? srgb / 12.92 : ((srgb + 0.055) / 1.055) ** 2.4;
  });
}

function oklabFromLinear([r, g, b]) {
  const lRoot = Math.cbrt(0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b);
  const mRoot = Math.cbrt(0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b);
  const sRoot = Math.cbrt(0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b);
  return [
    0.2104542553 * lRoot + 0.7936177850 * mRoot - 0.0040720468 * sRoot,
    1.9779984951 * lRoot - 2.4285922050 * mRoot + 0.4505937099 * sRoot,
    0.0259040371 * lRoot + 0.7827717662 * mRoot - 0.8086757660 * sRoot,
  ];
}

function oklab(hex) {
  return oklabFromLinear(linearRgb(hex));
}

function oklch(hex) {
  const [lightness, a, b] = oklab(hex);
  return [lightness, Math.hypot(a, b)];
}

function simulate(hex, kind) {
  const rgb = linearRgb(hex);
  return CVD_MATRIX[kind].map((row) => Math.max(0, Math.min(1,
    row[0] * rgb[0] + row[1] * rgb[1] + row[2] * rgb[2],
  )));
}

function deltaE(first, second, kind) {
  const a = oklabFromLinear(kind ? simulate(first, kind) : linearRgb(first));
  const b = oklabFromLinear(kind ? simulate(second, kind) : linearRgb(second));
  return 100 * Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
}

function relativeLuminance(hex) {
  const [r, g, b] = linearRgb(hex);
  return 0.2126 * r + 0.7152 * g + 0.0722 * b;
}

function contrast(first, second) {
  const luminances = [relativeLuminance(first), relativeLuminance(second)].sort((a, b) => b - a);
  return (luminances[0] + 0.05) / (luminances[1] + 0.05);
}

function pairsFor(length, pairs) {
  if (pairs === 'all') {
    return Array.from({ length }, (_, first) => (
      Array.from({ length: length - first - 1 }, (_, offset) => [first, first + offset + 1])
    )).flat();
  }
  return Array.from({ length: Math.max(0, length - 1) }, (_, index) => [index, index + 1]);
}

function rounded(value) {
  return Number(value.toFixed(3));
}

/** Return deterministic check records; WARN bands do not make `ok` false. */
export function validatePalette(palette, { mode = 'light', surface, pairs = 'adjacent' } = {}) {
  if (!Array.isArray(palette) || palette.length === 0) throw new Error('palette must be a non-empty array');
  if (!(mode in BAND)) throw new Error(`unsupported palette mode: ${mode}`);
  if (!['adjacent', 'all'].includes(pairs)) throw new Error(`unsupported pair list: ${pairs}`);
  surface ??= DEFAULT_SURFACE[mode];
  for (const color of [...palette, surface]) linearRgb(color); // validate the complete input boundary

  const checks = [];
  let ok = true;
  const [lowL, highL] = BAND[mode];
  const offBand = palette.filter((color) => {
    const lightness = oklch(color)[0];
    return lightness < lowL || lightness > highL;
  }).map((color) => [color, rounded(oklch(color)[0])]);
  if (offBand.length) ok = false;
  checks.push({
    name: 'Lightness band',
    status: offBand.length ? 'fail' : 'pass',
    detail: offBand.length ? `outside band: ${JSON.stringify(offBand)}` : `all ${palette.length} inside L ${lowL}–${highL}`,
  });

  const lowChroma = palette.filter((color) => oklch(color)[1] < CHROMA_FLOOR)
    .map((color) => [color, rounded(oklch(color)[1])]);
  if (lowChroma.length) ok = false;
  checks.push({
    name: 'Chroma floor',
    status: lowChroma.length ? 'fail' : 'pass',
    detail: lowChroma.length ? `below ${CHROMA_FLOOR}: ${JSON.stringify(lowChroma)}` : `all ${palette.length} >= ${CHROMA_FLOOR}`,
  });

  const pairList = pairsFor(palette.length, pairs);
  let worstCvd = null;
  for (const kind of ['protan', 'deutan']) {
    for (const [first, second] of pairList) {
      const value = deltaE(palette[first], palette[second], kind);
      if (!worstCvd || value < worstCvd.value) {
        worstCvd = { value, kind, first: palette[first], second: palette[second] };
      }
    }
  }
  const tritan = pairList.length
    ? Math.min(...pairList.map(([first, second]) => deltaE(palette[first], palette[second], 'tritan')))
    : 99;
  const cvdValue = worstCvd?.value ?? 99;
  const cvdStatus = cvdValue >= CVD_TARGET ? 'pass' : cvdValue >= CVD_FLOOR ? 'warn' : 'fail';
  if (cvdStatus === 'fail') ok = false;
  checks.push({
    name: 'CVD separation',
    status: cvdStatus,
    detail: worstCvd
      ? `worst ${pairs} ${worstCvd.second}↔${worstCvd.first} ΔE ${cvdValue.toFixed(1)} (${worstCvd.kind}) · tritan ${tritan.toFixed(1)}`
      : 'n/a',
  });

  let worstNormal = null;
  for (const [first, second] of pairList) {
    const value = deltaE(palette[first], palette[second]);
    if (!worstNormal || value < worstNormal.value) {
      worstNormal = { value, first: palette[first], second: palette[second] };
    }
  }
  const normalValue = worstNormal?.value ?? 99;
  const normalStatus = normalValue >= NORMAL_FLOOR ? 'pass' : 'fail';
  if (normalStatus === 'fail') ok = false;
  checks.push({
    name: 'Normal-vision floor',
    status: normalStatus,
    detail: worstNormal
      ? `worst ${pairs} ${worstNormal.second}↔${worstNormal.first} ΔE ${normalValue.toFixed(1)} (normal; floor ${NORMAL_FLOOR})`
      : 'n/a',
  });

  const lowContrast = palette.filter((color) => contrast(color, surface) < CONTRAST_MIN)
    .map((color) => [color, Number(contrast(color, surface).toFixed(2))]);
  checks.push({
    name: 'Contrast vs surface',
    status: lowContrast.length ? 'warn' : 'pass',
    detail: lowContrast.length
      ? `below ${CONTRAST_MIN}:1; visible labels/table required: ${JSON.stringify(lowContrast)}`
      : `all ${palette.length} >= ${CONTRAST_MIN}:1`,
  });

  return {
    ok,
    checks,
    metrics: {
      worstCvd: cvdValue,
      worstNormal: normalValue,
      tritan,
      surface,
      mode,
      pairs,
    },
  };
}
