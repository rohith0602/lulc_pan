import { useState } from "react";
import Card from "../components/Card.jsx";
import { api } from "../services/api.js";

export default function GradCam() {
  const [file, setFile] = useState(null);
  const [model, setModel] = useState("efficientnet");
  const [result, setResult] = useState(null);
  const [error, setError] = useState("");

  async function submit() {
    if (!file) return;
    setError("");
    setResult(null);
    try {
      setResult(await api.gradcam(file, model));
    } catch (err) {
      setError(err.message || "Grad-CAM failed");
    }
  }

  return (
    <div className="space-y-6">
      <h1 className="text-3xl font-semibold text-white">Grad-CAM Explainability</h1>
      <Card title="Generate Heatmap" subtitle="Uses true CNN Grad-CAM after the EfficientNet-B0 checkpoint is loaded; otherwise returns fallback visual saliency">
        <div className="grid gap-3 md:grid-cols-[1fr_220px_auto]">
          <input className="field" type="file" accept="image/*" onChange={(event) => setFile(event.target.files?.[0])} />
          <select className="field" value={model} onChange={(event) => setModel(event.target.value)}>
            <option value="random-forest">Random Forest</option>
            <option value="resnet18">ResNet18</option>
            <option value="efficientnet">EfficientNet-B0</option>
            <option value="resnet50">ResNet50</option>
          </select>
          <button className="btn btn-primary" onClick={submit}>Generate</button>
        </div>
        {error && <p className="mt-3 text-sm text-rose-300">{error}</p>}
      </Card>
      <div className="grid gap-5 md:grid-cols-3">
        {["original", "heatmap", "overlay"].map((key) => (
          <Card key={key} title={key[0].toUpperCase() + key.slice(1)}>
            {result ? <img src={result[key]} alt={key} className="w-full rounded-md" /> : <p className="text-sm text-slate-400">Waiting for upload.</p>}
          </Card>
        ))}
      </div>
      {result && (
        <Card title="Highlighted Regions">
          {result.predicted_class && (
            <p className="mb-2 text-sm text-accent">
              {result.predicted_class} · {(result.confidence * 100).toFixed(2)}%
            </p>
          )}
          <p className="text-sm leading-6 text-slate-300">{result.summary}</p>
        </Card>
      )}
    </div>
  );
}
