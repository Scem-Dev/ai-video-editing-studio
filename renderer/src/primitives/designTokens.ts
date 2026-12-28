export interface ColorPalette {
  name: string;
  topHex: string;
  bottomHex: string;
  glowHex: string;
}

export const COLOR_PALETTES: Record<string, ColorPalette> = {
  golden_glow: {
    name: "Golden Glow",
    topHex: "#fffcd2",
    bottomHex: "#facc15",
    glowHex: "rgba(250, 204, 21, 0.62)",
  },
  hot_magenta: {
    name: "Hot Magenta",
    topHex: "#ff8ad0",
    bottomHex: "#ff1e9a",
    glowHex: "rgba(255, 30, 154, 0.62)",
  },
  cyber_lime: {
    name: "Cyber Lime",
    topHex: "#ecfccb",
    bottomHex: "#a3e635",
    glowHex: "rgba(163, 230, 53, 0.58)",
  },
  electric_cyan: {
    name: "Electric Cyan",
    topHex: "#cffafe",
    bottomHex: "#22d3ee",
    glowHex: "rgba(34, 211, 238, 0.58)",
  },
  coral_editorial: {
    name: "Coral Editorial",
    topHex: "#fed7aa",
    bottomHex: "#fb7185",
    glowHex: "rgba(251, 113, 133, 0.58)",
  },
  violet_aurora: {
    name: "Violet Aurora",
    topHex: "#e9d5ff",
    bottomHex: "#a855f7",
    glowHex: "rgba(168, 85, 247, 0.58)",
  },
};

const ROTATION = [
  "golden_glow",
  "hot_magenta",
  "cyber_lime",
  "electric_cyan",
  "coral_editorial",
  "violet_aurora",
];

const LIGHT_WORDS = new Set([
  "a", "an", "the", "that", "this", "these", "those", "here", "there", "where",
  "when", "what", "which", "who", "how", "why", "with", "from", "into", "over",
  "under", "about", "after", "before", "your", "our", "their", "my", "you", "we",
  "they", "them", "just", "only", "very", "also", "even", "still", "will", "would",
  "could", "should", "can", "have", "has", "had", "are", "was", "were", "is", "for",
  "and", "but", "or", "so", "to", "of", "in", "on", "at", "by", "as", "if", "than",
]);

export function resolvePalette(paletteName?: string, seed = ""): ColorPalette {
  const key = (paletteName || "auto_rainbow").toLowerCase().trim();
  if (COLOR_PALETTES[key]) return COLOR_PALETTES[key];
  let hash = 0;
  for (let i = 0; i < seed.length; i++) {
    hash = (hash * 31 + seed.charCodeAt(i)) >>> 0;
  }
  return COLOR_PALETTES[ROTATION[hash % ROTATION.length]];
}

export function pickHeroWordIndex(words: Array<{ text: string; active?: boolean }>): number {
  if (words.length === 0) return 0;
  let bestIdx = 0;
  let bestScore = -999;
  words.forEach((w, idx) => {
    const clean = w.text.replace(/[^\w%$₹+]/g, "").toLowerCase();
    let score = 0;
    if (/\d/.test(clean)) score += 6.5;
    if (LIGHT_WORDS.has(clean)) score -= 5.0;
    else score += 2.5 + Math.min(2.8, clean.length * 0.34);
    if (words.length === 3 && idx === 1 && !LIGHT_WORDS.has(clean)) score += 1.1;
    if (w.active && !LIGHT_WORDS.has(clean)) score += 0.9;
    if (score > bestScore) {
      bestScore = score;
      bestIdx = idx;
    }
  });
  return bestIdx;
}

export const FONT_STACKS = {
  displayCondensed: "Impact, Bahnschrift, 'Arial Narrow', 'Segoe UI Black', sans-serif",
  scriptCalligraphic: "'Script MT Bold', 'Brush Script MT', 'Segoe Script', Gabriola, cursive",
  handwriting: "'Segoe Script', 'Ink Free', 'Comic Sans MS', cursive",
  serifItalic: "Georgia, 'Palatino Linotype', 'Times New Roman', serif",
  sansLight: "'Segoe UI Light', 'Segoe UI Semilight', 'Segoe UI', system-ui, sans-serif",
  sansBold: "'Segoe UI', system-ui, -apple-system, sans-serif",
  mono: "Consolas, 'Cascadia Mono', 'Courier New', monospace",
};
