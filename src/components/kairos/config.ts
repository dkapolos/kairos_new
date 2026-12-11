export const API = "/api/kairos";
export const AUTH_HEADERS: Record<string, string> = {};
export const PALETTE = {
  ink: "var(--background)", panel: "var(--kairos-panel)", surface: "var(--card)",
  line: "var(--border)", teal: "var(--primary)", tealDim: "var(--kairos-tealDim)",
  gold: "var(--kairos-gold)", text: "var(--foreground)", soft: "var(--muted-foreground)",
  warn: "var(--kairos-warn)", wash: "var(--kairos-wash)",
};
export function currentQuarter(now = new Date()) {
  return `${now.getFullYear()}Q${Math.floor(now.getMonth() / 3) + 1}`;
}
