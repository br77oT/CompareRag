import { useEffect, useState } from "react";
import { api, type Dataset } from "@/lib/api";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";

type Props = {
  onSelect?: (dataset: Dataset) => void;
  selectedDatasetId?: number | null;
};

export function Datasets({ onSelect, selectedDatasetId }: Props) {
  const [datasets, setDatasets] = useState<Dataset[]>([]);
  const [name, setName] = useState("");
  const [corpusPath, setCorpusPath] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  async function refresh() {
    try {
      setDatasets(await api.listDatasets());
    } catch (e: unknown) {
      setError(e instanceof Error ? e.message : String(e));
    }
  }

  useEffect(() => {
    void refresh();
  }, []);

  async function handleCreate() {
    if (!name || !corpusPath) return;
    setBusy(true);
    setError(null);
    try {
      await api.createDataset(name, corpusPath);
      setName("");
      setCorpusPath("");
      await refresh();
    } catch (e: unknown) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  }

  async function handleDelete(id: number) {
    setBusy(true);
    setError(null);
    try {
      await api.deleteDataset(id);
      await refresh();
    } catch (e: unknown) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="mx-auto max-w-3xl space-y-6 p-6">
      <h1 className="text-2xl font-bold">Datasets</h1>

      <Card>
        <CardHeader>
          <CardTitle>Add a dataset</CardTitle>
        </CardHeader>
        <CardContent className="space-y-3">
          <Input
            placeholder="name (e.g. transformers-papers)"
            value={name}
            onChange={(e) => setName(e.target.value)}
            aria-label="dataset name"
          />
          <Input
            placeholder="/absolute/path/to/corpus/folder"
            value={corpusPath}
            onChange={(e) => setCorpusPath(e.target.value)}
            aria-label="corpus path"
          />
          <Button onClick={handleCreate} disabled={busy || !name || !corpusPath}>
            Create
          </Button>
        </CardContent>
      </Card>

      {error && (
        <Card>
          <CardContent>
            <p className="text-sm text-red-600">{error}</p>
          </CardContent>
        </Card>
      )}

      <Card>
        <CardHeader>
          <CardTitle>All datasets</CardTitle>
        </CardHeader>
        <CardContent>
          {datasets.length === 0 ? (
            <p className="text-sm text-slate-500">No datasets yet.</p>
          ) : (
            <ul className="space-y-2" aria-label="datasets">
              {datasets.map((d) => {
                const isSelected = d.id === selectedDatasetId;
                return (
                <li
                  key={d.id}
                  aria-current={isSelected ? "true" : undefined}
                  className={`flex items-center justify-between rounded border p-2 text-sm ${
                    isSelected
                      ? "border-blue-300 bg-blue-50"
                      : "border-slate-100"
                  }`}
                >
                  <div>
                    <div className="font-semibold">{d.name}</div>
                    <div className="font-mono text-xs text-slate-500">{d.corpus_path}</div>
                  </div>
                  <div className="flex gap-2">
                    {onSelect && (
                      <Button
                        onClick={() => onSelect(d)}
                        disabled={busy}
                        aria-label={`select ${d.name}`}
                      >
                        Select
                      </Button>
                    )}
                    <Button
                      onClick={() => handleDelete(d.id)}
                      disabled={busy}
                      aria-label={`delete ${d.name}`}
                    >
                      Delete
                    </Button>
                  </div>
                </li>
                );
              })}
            </ul>
          )}
        </CardContent>
      </Card>
    </div>
  );
}
