import { useEffect, useMemo, useState } from "react";
import { api, type Trace as TraceData } from "@/lib/api";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { PageHeader } from "@/components/PageHeader";
import { Term } from "@/components/Term";
import { CitationChip } from "@/components/CitationChip";

type Props = {
  traceId: number;
  onBack?: () => void;
};

export function Trace({ traceId, onBack }: Props) {
  const [trace, setTrace] = useState<TraceData | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let live = true;
    void (async () => {
      try {
        const t = await api.getTrace(traceId);
        if (live) setTrace(t);
      } catch (e: unknown) {
        if (live) setError(e instanceof Error ? e.message : String(e));
      }
    })();
    return () => {
      live = false;
    };
  }, [traceId]);

  const totalMs = useMemo(
    () => (trace?.stages ?? []).reduce((acc, s) => acc + s.duration_ms, 0),
    [trace],
  );

  if (error) {
    return (
      <div className="mx-auto max-w-3xl p-6">
        <p className="text-sm text-red-600">{error}</p>
      </div>
    );
  }
  if (!trace) {
    return (
      <div className="mx-auto max-w-3xl p-6">
        <p className="text-sm text-slate-500">Loading trace…</p>
      </div>
    );
  }

  return (
    <div className="mx-auto max-w-3xl space-y-6 p-6">
      <PageHeader
        title={`Trace #${trace.id}`}
        description="Forensics for one query: per-stage timings, retrieval scores, the assembled prompt, the answer, and the USD cost. Linked from Chat answers and Leaderboard rows."
        plainEnglish={
          <>
            Every time you ask a question, the app records each step it
            took — which passages it found and how confident it was about
            them (a score), the exact text it sent to the AI model (the{" "}
            <Term define="The full text sent to the language model. It usually includes the question plus the retrieved passages, formatted with instructions like 'answer using only the sources below'.">
              prompt
            </Term>
            ), the model's reply, how long every step took (
            <Term define="The piece of time-elapsed work a step took, in milliseconds. Stages include: embed the question, search the vector store, optional rerank, generate the answer.">
              stage timings
            </Term>
            ), and how much it cost in dollars. This page replays that
            record so you can see <em>why</em> a question got the answer it
            did.
          </>
        }
        actions={
          onBack && (
            <Button onClick={onBack} aria-label="back to chat">
              Back
            </Button>
          )
        }
      />

      <Card>
        <CardHeader>
          <CardTitle>
            Stage timeline ({totalMs} ms total) — retriever:{" "}
            <span className="font-mono text-xs">{trace.retriever}</span>
            {trace.generator && (
              <>
                {" "}
                · generator:{" "}
                <span className="font-mono text-xs">{trace.generator}</span>
              </>
            )}
            <span className="ml-2 font-mono text-xs text-slate-600">
              · cost: ${trace.cost_usd.toFixed(4)}
            </span>
            {trace.prices_as_of && (
              <span
                className="ml-1 text-[10px] font-normal text-slate-400"
                title="USD computed from the checked-in price table"
              >
                (prices as of {trace.prices_as_of})
              </span>
            )}
          </CardTitle>
        </CardHeader>
        <CardContent>
          <ul className="space-y-2" aria-label="stages">
            {trace.stages.map((s) => {
              const pct = totalMs > 0 ? (s.duration_ms / totalMs) * 100 : 0;
              return (
                <li key={s.stage_name} className="text-xs">
                  <div className="flex justify-between font-mono">
                    <span>{s.stage_name}</span>
                    <span>{s.duration_ms} ms</span>
                  </div>
                  <div
                    className="mt-1 h-2 rounded bg-slate-100"
                    aria-label={`${s.stage_name} bar`}
                  >
                    <div
                      className="h-2 rounded bg-slate-400"
                      style={{ width: `${pct}%` }}
                    />
                  </div>
                </li>
              );
            })}
          </ul>
        </CardContent>
      </Card>

      <Card>
        <CardHeader>
          <CardTitle>Retrieval scores</CardTitle>
        </CardHeader>
        <CardContent>
          {trace.retrieval_results.length === 0 ? (
            <p className="text-sm text-slate-500">No chunks retrieved.</p>
          ) : (
            <table className="w-full text-xs">
              <thead className="text-left text-slate-500">
                <tr>
                  <th className="py-1">chunk_id</th>
                  <th className="py-1">score</th>
                  <th className="py-1">page</th>
                  <th className="py-1">heading</th>
                </tr>
              </thead>
              <tbody>
                {trace.retrieval_results.map((r) => (
                  <tr key={r.chunk_id} className="border-t border-slate-100">
                    <td className="py-1">
                      <CitationChip chunk={r} />
                    </td>
                    <td className="py-1">{r.score.toFixed(3)}</td>
                    <td className="py-1">{r.page ?? ""}</td>
                    <td className="py-1">{(r.heading_path ?? []).join(" › ")}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}
        </CardContent>
      </Card>

      <Card>
        <CardHeader>
          <CardTitle>
            Prompt — {trace.prompt_tokens} prompt / {trace.completion_tokens} completion tokens
          </CardTitle>
        </CardHeader>
        <CardContent>
          <pre className="whitespace-pre-wrap rounded bg-slate-50 p-3 text-xs">
            {trace.prompt}
          </pre>
        </CardContent>
      </Card>

      <Card>
        <CardHeader>
          <CardTitle>Answer</CardTitle>
        </CardHeader>
        <CardContent>
          <p className="whitespace-pre-wrap text-sm">{trace.answer}</p>
        </CardContent>
      </Card>
    </div>
  );
}
