import type { ReactNode } from "react";

type Props = {
  /** Plain-language definition shown on hover/focus. */
  define: string;
  children: ReactNode;
};

/**
 * Inline glossary term: dotted underline + cursor-help + native tooltip
 * with a plain-language definition. Use inside copy where a single word
 * is technical jargon and a reader might want a one-sentence definition
 * without leaving the page.
 */
export function Term({ define, children }: Props) {
  // Native <dfn> + title gets us the semantic "definition term" element,
  // a hover tooltip, and a dotted-underline cursor-help affordance — all
  // without an aria-label that would collide with form-field label
  // lookups elsewhere on the page.
  return (
    <dfn
      tabIndex={0}
      title={define}
      className="cursor-help border-b border-dotted border-slate-500 font-medium not-italic text-slate-900"
    >
      {children}
    </dfn>
  );
}
