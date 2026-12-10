"use client";

interface LoadingIndicatorProps {
  label?: string;
}

export function LoadingIndicator({
  label = "Searching portfolio knowledge...",
}: LoadingIndicatorProps) {
  return (
    <div
      className="py-1 font-body text-body-sm text-on-surface-variant"
      role="status"
      aria-live="polite"
    >
      {label}
    </div>
  );
}
