import type { ReactElement } from "react";
export const ICONS: Record<
  "arrow" | "chevron" | "close" | "settings" | "warning" | "reroute",
  string
>;
export function Icon(props: { d: string; size?: number }): ReactElement;
