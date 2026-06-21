import { useState } from "react";
import { Play, Upload } from "lucide-react";
import { Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import Card from "../components/Card.jsx";
import { api } from "../services/api.js";
import { useAsync } from "../hooks.js";

export default function ModelTraining() {
  const [status, setStatus] = useState("");
  const [metrics, setMetrics] = useState(null);
  const [error, setError] = useState("");
  const [checkpoint, setCheckpoint] = useState(null);
  const modelStatus = useAsync(api.modelStatus, []);

  async function trainResNet18() {
    setStatus("Training ResNet18 locally...");
    setError("");
    setMetrics(null);
    try {
      const result = await api.train("resnet18");
      setMetrics(result);
      setStatus(`${result.model} training complete`);
      modelStatus.setData(await api.modelStatus());
    } catch (err) {
      setError(err.message || "Training failed");
      setStatus("");
    }
  }

  async function uploadCheckpoint() {
    if (!checkpoint) return;
    setStatus("Uploading trained checkpoint...");
    setError("");
    try {
      const result = await api.uploadPrimaryModel(checkpoint);
      modelStatus.setData(result);
      setStatus("Checkpoint uploaded and ready");
    } catch (err) {
      setError(err.message || "Upload failed");
      setStatus("");
    }
  }

  const history = metrics?.history?.loss?.map((loss, index) => ({
    epoch: index + 1,
    loss,
    accuracy: metrics.history.accuracy[index]
  })) || [];

  return (
    <div className="space-y-6">
      <h1 className="text-3xl font-semibold text-white">Model Training</h1>
      <Card title="Primary Model Setup" subtitle="Use your trained EfficientNet-B0 checkpoint for prediction and Grad-CAM">
        {modelStatus.data && (
          <div className="mb-4 grid gap-3 sm:grid-cols-3">
            <div className="rounded-md bg-panelSoft p-3">
              <p className="text-xs uppercase text-slate-400">Primary model</p>
              <p className="mt-1 text-lg font-semibold">{modelStatus.data.primary_model}</p>
            </div>
            <div className="rounded-md bg-panelSoft p-3">
              <p className="text-xs uppercase text-slate-400">Checkpoint</p>
              <p className="mt-1 text-lg font-semibold">
                {modelStatus.data.checkpoint_exists ? "Loaded" : "Missing"}
              </p>
            </div>
            <div className="rounded-md bg-panelSoft p-3">
              <p className="text-xs uppercase text-slate-400">Size</p>
              <p className="mt-1 text-lg font-semibold">{modelStatus.data.checkpoint_size_mb} MB</p>
            </div>
          </div>
        )}
        <div className="grid gap-3 md:grid-cols-[1fr_auto]">
          <input
            className="field"
            type="file"
            accept=".pt,.pth"
            onChange={(event) => setCheckpoint(event.target.files?.[0])}
          />
          <button className="btn btn-primary" onClick={uploadCheckpoint}>
            <Upload size={16} /> Upload .pth
          </button>
        </div>
        <p className="mt-3 text-sm text-slate-400">
          Expected architecture: EfficientNet-B0 with final classifier changed to 6 LULC classes.
          Supported file formats include a raw state dict, `state_dict`, or `model_state_dict`.
        </p>
      </Card>

      <Card title="Optional Local Training" subtitle="Use this only if you want the dashboard to train ResNet18 locally">
        <button className="btn btn-primary" onClick={trainResNet18}>
          <Play size={16} /> Train ResNet18
        </button>
        {status && <p className="mt-4 text-sm text-accent">{status}</p>}
        {error && <p className="mt-4 text-sm text-rose-300">{error}</p>}
      </Card>
      <div className="grid gap-5 xl:grid-cols-2">
        <Card title="Latest Metrics">
          {metrics ? (
            <div className="grid gap-3 sm:grid-cols-2">
              {["accuracy", "precision", "recall", "f1_score", "training_time_sec", "inference_time_ms"].map((key) => (
                <div key={key} className="rounded-md bg-panelSoft p-3">
                  <p className="text-xs uppercase text-slate-400">{key.replaceAll("_", " ")}</p>
                  <p className="mt-1 text-xl font-semibold">{Number(metrics[key]).toFixed(3)}</p>
                </div>
              ))}
            </div>
          ) : (
            <p className="text-sm text-slate-400">No model has been trained from this page yet.</p>
          )}
        </Card>
        <Card title="Loss and Accuracy Curves">
          {history.length ? (
            <div className="h-72">
              <ResponsiveContainer>
                <LineChart data={history}>
                  <XAxis dataKey="epoch" stroke="#94a3b8" />
                  <YAxis stroke="#94a3b8" />
                  <Tooltip contentStyle={{ background: "#121a2e", border: "1px solid #263656" }} />
                  <Line type="monotone" dataKey="loss" stroke="#f59e0b" strokeWidth={2} />
                  <Line type="monotone" dataKey="accuracy" stroke="#22c55e" strokeWidth={2} />
                </LineChart>
              </ResponsiveContainer>
            </div>
          ) : (
            <p className="text-sm text-slate-400">Deep model curves appear after CNN training.</p>
          )}
        </Card>
      </div>
    </div>
  );
}
