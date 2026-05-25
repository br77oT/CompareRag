import { useState } from "react";
import { Chat } from "./pages/Chat";
import { Datasets } from "./pages/Datasets";
import { Trace } from "./pages/Trace";

type View =
  | { kind: "datasets" }
  | { kind: "chat" }
  | { kind: "trace"; traceId: number };

export function App() {
  const [view, setView] = useState<View>({ kind: "datasets" });

  return (
    <div>
      <nav
        aria-label="primary"
        className="flex gap-4 border-b border-slate-200 bg-white px-6 py-3 text-sm"
      >
        <button
          type="button"
          aria-current={view.kind === "datasets" ? "page" : undefined}
          onClick={() => setView({ kind: "datasets" })}
          className={view.kind === "datasets" ? "font-semibold" : "text-slate-500"}
        >
          Datasets
        </button>
        <button
          type="button"
          aria-current={view.kind === "chat" ? "page" : undefined}
          onClick={() => setView({ kind: "chat" })}
          className={view.kind === "chat" ? "font-semibold" : "text-slate-500"}
        >
          Chat
        </button>
      </nav>
      {view.kind === "datasets" && <Datasets onSelect={() => setView({ kind: "chat" })} />}
      {view.kind === "chat" && (
        <Chat onViewTrace={(traceId) => setView({ kind: "trace", traceId })} />
      )}
      {view.kind === "trace" && (
        <Trace traceId={view.traceId} onBack={() => setView({ kind: "chat" })} />
      )}
    </div>
  );
}
