import { useState } from "react";
import { Chat } from "./pages/Chat";
import { Datasets } from "./pages/Datasets";

type Tab = "chat" | "datasets";

export function App() {
  const [tab, setTab] = useState<Tab>("datasets");

  return (
    <div>
      <nav
        aria-label="primary"
        className="flex gap-4 border-b border-slate-200 bg-white px-6 py-3 text-sm"
      >
        <button
          type="button"
          aria-current={tab === "datasets" ? "page" : undefined}
          onClick={() => setTab("datasets")}
          className={tab === "datasets" ? "font-semibold" : "text-slate-500"}
        >
          Datasets
        </button>
        <button
          type="button"
          aria-current={tab === "chat" ? "page" : undefined}
          onClick={() => setTab("chat")}
          className={tab === "chat" ? "font-semibold" : "text-slate-500"}
        >
          Chat
        </button>
      </nav>
      {tab === "datasets" ? <Datasets onSelect={() => setTab("chat")} /> : <Chat />}
    </div>
  );
}
