import { useEffect, useState } from "react";
import { Cell, Pie, PieChart, ResponsiveContainer, Tooltip } from "recharts";
import Card from "../components/Card.jsx";
import { api } from "../services/api.js";

export default function Segmentation() {
  const [file, setFile] = useState(null);
  const [result, setResult] = useState(null);
  const [status, setStatus] = useState(null);
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(false);
  const [training, setTraining] = useState(false);

  async function refreshStatus() {
    try {
      setStatus(await api.segmentationStatus());
    } catch (err) {
      setError(err.message || "Could not load segmentation status");
    }
  }

  useEffect(() => {
    refreshStatus();
  }, []);

  async function trainUnet() {
    setTraining(true);
    setError("");
    try {
      const metrics = await api.train("unet", { epochs: 5, batch_size: 8, learning_rate: 0.001 });
      setStatus((current) => ({
        ...(current ?? {}),
        model: metrics,
        dataset: metrics.dataset ?? current?.dataset
      }));
    } catch (err) {
      setError(err.message || "U-Net training failed");
    } finally {
      setTraining(false);
    }
  }

  async function runSegmentation() {
    if (!file) {
      setError("Choose a satellite chip first.");
      return;
    }
    setLoading(true);
    setError("");
    setResult(null);
    try {
      setResult(await api.segment(file));
    } catch (err) {
      setError(err.message || "Segmentation failed");
    } finally {
      setLoading(false);
    }
  }

  const chartData =
    result?.class_distribution?.map((item) => ({
      name: item.class_name.replace("_", " / "),
      value: item.percentage,
      color: item.color
    })) ?? [];
  const datasetReady = status?.dataset?.ready;
  const modelReady = status?.model?.status === "trained";
  const modelMetrics = result?.metrics ?? status?.model;

  return (
    <div className="space-y-6">
      <div className="flex flex-col justify-between gap-4 lg:flex-row lg:items-end">
        <div>
          <h1 className="text-3xl font-semibold text-white">U-Net Segmentation</h1>
          <p className="mt-2 max-w-3xl text-sm leading-6 text-slate-300">
            Four-class pixel segmentation for Builtup, Cropland, Forest, and Water.
          </p>
        </div>
        <button className="btn btn-primary" onClick={trainUnet} disabled={training || !datasetReady}>
          {training ? "Training..." : modelReady ? "Retrain U-Net" : "Train U-Net"}
        </button>
      </div>

      <div className="grid gap-4 md:grid-cols-4">
        <Card title="Dataset Pairs">
          <p className="text-3xl font-semibold text-white">{status?.dataset?.total_pairs ?? "..."}</p>
          <p className="mt-1 text-sm text-slate-400">{datasetReady ? "ready" : "needs 2,000 pairs"}</p>
        </Card>
        <Card title="Checkpoint">
          <p className="text-3xl font-semibold text-white">{modelReady ? "Ready" : "Missing"}</p>
          <p className="mt-1 text-sm text-slate-400">U-Net 4-class</p>
        </Card>
        <Card title="Mean IoU">
          <p className="text-3xl font-semibold text-white">
            {modelMetrics?.mean_iou != null ? modelMetrics.mean_iou.toFixed(4) : "--"}
          </p>
          <p className="mt-1 text-sm text-slate-400">validation split</p>
        </Card>
        <Card title="Dice Score">
          <p className="text-3xl font-semibold text-white">
            {modelMetrics?.mean_dice != null ? modelMetrics.mean_dice.toFixed(4) : "--"}
          </p>
          <p className="mt-1 text-sm text-slate-400">mean class dice</p>
        </Card>
      </div>

      <Card title="Segment Image" subtitle="Upload a Sentinel-2 RGB chip and run the trained U-Net">
        <div className="grid gap-3 md:grid-cols-[1fr_auto]">
          <input className="field" type="file" accept="image/*" onChange={(event) => setFile(event.target.files?.[0])} />
          <button className="btn btn-primary" onClick={runSegmentation} disabled={loading || !modelReady}>
            {loading ? "Segmenting..." : "Run U-Net"}
          </button>
        </div>
        {!modelReady && <p className="mt-3 text-sm text-amber-300">Train the U-Net once before running segmentation.</p>}
        {error && <p className="mt-3 text-sm text-rose-300">{error}</p>}
      </Card>
      <div className="grid gap-5 xl:grid-cols-3">
        <Card title="Original Image">
          {result ? (
            <img src={result.original} alt="original" className="aspect-square w-full rounded-md object-cover" />
          ) : (
            <div className="aspect-square rounded-md border border-dashed border-line bg-panelSoft" />
          )}
        </Card>
        <Card title="Predicted Mask">
          {result ? (
            <img src={result.mask} alt="predicted mask" className="aspect-square w-full rounded-md object-cover" />
          ) : (
            <div className="aspect-square rounded-md border border-dashed border-line bg-panelSoft" />
          )}
        </Card>
        <Card title="Class Area Chart">
          <div className="h-64">
            {chartData.length ? (
              <ResponsiveContainer>
                <PieChart>
                  <Pie data={chartData} dataKey="value" nameKey="name" innerRadius={54} outerRadius={92}>
                    {chartData.map((item) => (
                      <Cell key={item.name} fill={item.color} />
                    ))}
                  </Pie>
                  <Tooltip formatter={(value) => `${Number(value).toFixed(2)}%`} />
                </PieChart>
              </ResponsiveContainer>
            ) : (
              <div className="flex h-full items-center justify-center rounded-md border border-dashed border-line bg-panelSoft text-sm text-slate-400">
                Waiting for mask.
              </div>
            )}
          </div>
          {chartData.length > 0 && (
            <div className="mt-3 grid gap-2 text-xs text-slate-300">
              {chartData.map((item) => (
                <div key={item.name} className="flex items-center justify-between">
                  <span className="flex items-center gap-2">
                    <span className="h-2.5 w-2.5 rounded-full" style={{ background: item.color }} />
                    {item.name}
                  </span>
                  <span>{item.value.toFixed(2)}%</span>
                </div>
              ))}
            </div>
          )}
        </Card>
      </div>
      {result && (
        <Card title="Overlay Preview">
          <img src={result.overlay} alt="segmentation overlay" className="max-h-[560px] w-full rounded-md object-contain" />
          <div className="mt-3 flex flex-wrap gap-3 text-sm text-slate-300">
            <span>Mean confidence: {(result.mean_confidence * 100).toFixed(2)}%</span>
            <span>Inference: {result.inference_time_ms.toFixed(2)} ms</span>
          </div>
          <p className="mt-2 text-sm text-slate-400">{result.note}</p>
        </Card>
      )}
      {modelMetrics?.class_metrics?.length > 0 && (
        <Card title="Validation Metrics">
          <div className="grid gap-3 md:grid-cols-4">
            {modelMetrics.class_metrics.map((item) => (
              <div key={item.class_name} className="rounded-md border border-line bg-panelSoft p-3">
                <p className="text-sm font-semibold text-white">{item.class_name}</p>
                <p className="mt-2 text-xs text-slate-400">IoU {item.iou.toFixed(4)}</p>
                <p className="text-xs text-slate-400">Dice {item.dice.toFixed(4)}</p>
              </div>
            ))}
          </div>
        </Card>
      )}
    </div>
  );
}
