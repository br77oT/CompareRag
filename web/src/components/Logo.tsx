type Props = {
  /** Pixel size — width and height of the square tile. */
  size?: number;
  className?: string;
};

/**
 * BenchRag brand mark: three horizontal bars of descending length in a
 * rounded blue tile. Visually evokes a leaderboard's top-N ranking —
 * the headline output of the app. Mirrored on disk as
 * ``web/public/favicon.svg`` so the in-app logo and the browser tab
 * favicon stay in sync.
 */
export function Logo({ size = 20, className }: Props) {
  return (
    <svg
      xmlns="http://www.w3.org/2000/svg"
      viewBox="0 0 32 32"
      width={size}
      height={size}
      role="img"
      aria-label="BenchRag"
      className={className}
    >
      <rect width="32" height="32" rx="7" fill="#2563EB" />
      <rect x="7" y="9" width="18" height="3.5" rx="1.5" fill="#FFFFFF" />
      <rect x="7" y="14.5" width="13" height="3.5" rx="1.5" fill="#DBEAFE" />
      <rect x="7" y="20" width="9" height="3.5" rx="1.5" fill="#93C5FD" />
    </svg>
  );
}
