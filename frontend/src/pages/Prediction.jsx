import { useState } from "react";
import Card from "../components/Card.jsx";
import { api } from "../services/api.js";

export default function Prediction() {
  const [file, setFile] = useState(null);
  const [model, setModel] = useState("efficientnet");
  const [result, setResult] = useState(null);
  const [error, setError] = useState("");

  async function submit() {
    if (!file) return;
    setError("");
    setResult(null);
    try {
      setResult(await api.predict(file, model));
    } catch (err) {
      setError(err.message);
    }
  }

  return (
    <div className="space-y-6">
      <h1 className="text-3xl font-semibold text-white">Prediction</h1>
      <div className="grid gap-5 xl:grid-cols-2">
        <Card title="Upload Satellite Chip" subtitle="Uses the trained EfficientNet-B0 checkpoint when available; otherwise shows a fallback result instead of blocking the demo">
          <div className="space-y-4">
            <input className="field" type="file" accept="image/*" onChange={(event) => setFile(event.target.files?.[0])} />
            <select className="field" value={model} onChange={(event) => setModel(event.target.value)}>
              <option value="random-forest">Random Forest</option>
              <option value="resnet18">ResNet18</option>
              <option value="efficientnet">EfficientNet-B0</option>
              <option value="resnet50">ResNet50</option>
            </select>
            <button className="btn btn-primary" onClick={submit}>Run Prediction</button>
            {error && <p className="text-sm text-rose-300">{error}</p>}
          </div>
        </Card>
        <Card title="Prediction Output">
          {result ? (
            <div className="space-y-4">
              <div className="rounded-lg bg-panelSoft p-4">
                <p className="text-sm text-slate-400">Predicted class</p>
                <p className="text-3xl font-semibold text-accent">{result.predicted_class}</p>
                <p className="mt-2 text-sm text-slate-300">Confidence: {(result.confidence * 100).toFixed(2)}%</p>
              </div>
              <div className="space-y-2">
                {result.top3?.map((item) => (
                  <div key={item.class_name} className="flex justify-between rounded-md bg-panelSoft p-3">
                    <span>{item.class_name}</span>
                    <span>{(item.confidence * 100).toFixed(2)}%</span>
                  </div>
                ))}
              </div>
              {result.note && <p className="text-sm text-amber-300">{result.note}</p>}
            </div>
          ) : (
            <p className="text-sm text-slate-400">
              Upload a chip to classify it. The trained EfficientNet-B0 checkpoint is now the primary model.
            </p>
          )}
        </Card>
      </div>
    </div>
  );
}
