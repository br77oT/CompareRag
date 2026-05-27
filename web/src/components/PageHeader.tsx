import { Info } from "lucide-react";
import type { ReactNode } from "react";

type Props = {
  title: string;
  description?: string;
  /**
   * Optional plain-English explanation rendered under the description in a
   * soft info callout. Use this to spell out jargon — the app is also a
   * teaching tool, so first-time readers should be able to learn what each
   * page is *really* doing.
   */
  plainEnglish?: ReactNode;
  actions?: ReactNode;
};

export function PageHeader({ title, description, plainEnglish, actions }: Props) {
  return (
    <div className="mb-2 space-y-3">
      <div className="flex items-start justify-between gap-4">
        <div className="min-w-0">
          <h1 className="text-2xl font-bold text-slate-900">{title}</h1>
          {description && (
            <p className="mt-1 max-w-2xl text-sm text-slate-500">
              {description}
            </p>
          )}
        </div>
        {actions && <div className="shrink-0">{actions}</div>}
      </div>
      {plainEnglish && (
        <aside
          aria-label="plain-english explanation"
          className="flex max-w-3xl gap-3 rounded-md border border-blue-100 bg-blue-50/60 p-3 text-sm leading-relaxed text-slate-700"
        >
          <Info
            aria-hidden="true"
            width={16}
            height={16}
            strokeWidth={1.75}
            className="mt-0.5 shrink-0 text-blue-700"
          />
          <div>{plainEnglish}</div>
        </aside>
      )}
    </div>
  );
}
