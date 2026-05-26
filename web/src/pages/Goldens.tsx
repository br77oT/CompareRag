import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import type { Dataset } from "@/lib/api";

type Props = {
  dataset: Dataset;
};

export function Goldens({ dataset }: Props) {
  return (
    <div className="mx-auto max-w-3xl space-y-6 p-6">
      <h1 className="text-2xl font-bold">Goldens</h1>
      <p className="text-sm text-slate-500">
        Dataset: <span className="font-mono">{dataset.name}</span>
      </p>
      <Card>
        <CardHeader>
          <CardTitle>No goldens yet</CardTitle>
        </CardHeader>
        <CardContent className="space-y-2 text-sm text-slate-600">
          <p>
            The QA generator will populate this page once it lands. See
            <span className="font-mono"> #09</span> (QA harness) and
            <span className="font-mono"> #17</span> (viewer + editor) for
            what fills in here.
          </p>
        </CardContent>
      </Card>
    </div>
  );
}
