/**
 * Shared frontend constants.
 *
 * These lived at the top of App.jsx until the twin view needed the same
 * backend URL, auth header and palette — duplicating them would have let the
 * two views drift onto different API hosts or different accent colours.
 *
 * Set the backend URL here (or via window.KAIROS_API).
 */
export const API =
  (typeof window !== "undefined" && window.KAIROS_API) ||
  import.meta.env.VITE_KAIROS_API ||
  "http://localhost:8000";

// Only sent if set (window.KAIROS_API_KEY) — the backend's KAIROS_API_KEY is
// unset by default (no auth) for local dev, so omitting the header keeps
// working exactly as before unless the deployment has opted into auth.
export const API_KEY =
  (typeof window !== "undefined" ? window.KAIROS_API_KEY : undefined) ||
  import.meta.env.VITE_KAIROS_API_KEY;
// ngrok's free tier serves a browser-warning interstitial instead of the API
// unless this header is present; any other host simply ignores it.
export const AUTH_HEADERS = {
  "ngrok-skip-browser-warning": "1",
  ...(API_KEY ? { "X-API-Key": API_KEY } : {}),
};

export const PALETTE = {
  ink: "#0E1A1B",        // near-black teal-navy (background)
  panel: "#12252622",    // translucent panel
  surface: "#0F2122",    // raised surface
  line: "#1E3A3B",       // hairline
  teal: "#2FB8A0",       // primary accent (signal green-teal)
  tealDim: "#1C6B5E",
  gold: "#C9A24B",       // secondary accent (sparingly)
  text: "#E8EFEC",       // primary text
  soft: "#8AA3A0",       // muted text
  warn: "#D98A5B",       // caution
};

// Mirrors kairos/core/state.py's current_quarter() — "2026Q3"-style label for
// right now. Used as the default "Reference quarter" so an unspecified quarter
// means "latest data" (matching the backend's default), not a stale hardcoded
// date — the backend now actually truncates data to this quarter, so a stale
// frontend default would silently show old data instead of current.
export function currentQuarter() {
  const now = new Date();
  return `${now.getFullYear()}Q${Math.floor(now.getMonth() / 3) + 1}`;
}
