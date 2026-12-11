/** Shared line icons for the Kairos workspace (16px grid, inherit text colour). */
export const ICONS = {
  arrow: "M3 8h10M9 4l4 4-4 4",
  chevron: "M6 4l4 4-4 4",
  close: "M4 4l8 8M12 4l-8 8",
  settings: "M2 5h7M12 5h2M2 11h2M7 11h7M10.5 3.5v3M5.5 9.5v3",
  warning: "M8 2.5 14 13H2L8 2.5ZM8 6.5v3M8 11.4v.1",
  reroute: "M3 8a5 5 0 0 1 8.5-3.5L13 6M13 3v3h-3M13 8a5 5 0 0 1-8.5 3.5L3 10M3 13v-3h3",
};

export function Icon({ d, size = 16 }) {
  return (
    <svg width={size} height={size} viewBox="0 0 16 16" fill="none" stroke="currentColor"
      strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true"
      className="kx-icon">
      <path d={d} />
    </svg>
  );
}
