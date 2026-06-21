import { useState } from "react";
import Card from "../components/Card.jsx";
import { api } from "../services/api.js";

export default function Simulation() {
  const [file, setFile] = useState(null);
  const [urban, setUrban] = useState(20);
  const [vegetation, setVegetation] = useState(15);
  const [result, setResult] = useState(null);
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(false);

  async function simulate() {
    if (!file) {
      setError("Choose a satellite image first.");
      return;
    }
    setLoading(true);
    setError("");
    setResult(null);
    try {
      setResult(await api.simulate(file, urban, vegetation));
    } catch (err) {
      setError(err.message || "Simulation failed");
    } finally {
      setLoading(false);
    }
  }

  return (
    <div className="space-y-6">
      <h1 className="text-3xl font-semibold text-white">Future Scenario Simulation</h1>
      <Card title="Scenario Controls" subtitle="Scenario-based land-cover transition simulation">
        <div className="grid gap-4 lg:grid-cols-3">
          <input className="field" type="file" accept="image/*" onChange={(event) => setFile(event.target.files?.[0])} />
          <label className="text-sm text-slate-300">
            Urban growth {urban}%
            <input className="mt-2 w-full" type="range" min="0" max="80" value={urban} onChange={(event) => setUrban(event.target.value)} />
          </label>
          <label className="text-sm text-slate-300">
            Vegetation loss {vegetation}%
            <input className="mt-2 w-full" type="range" min="0" max="80" value={vegetation} onChange={(event) => setVegetation(event.target.value)} />
          </label>
        </div>
          <button className="btn btn-primary mt-4" onClick={simulate} disabled={loading}>
            {loading ? "Running..." : "Run Simulation"}
          </button>
          {error && <p className="mt-3 text-sm text-rose-300">{error}</p>}
      </Card>
      {result && (
        <>
          <div className="grid gap-5 md:grid-cols-2">
            <Card title="Before"><img src={result.before} alt="before" className="w-full rounded-md" /></Card>
            <Card title="Simulated After"><img src={result.after} alt="after" className="w-full rounded-md" /></Card>
          </div>
          <Card title="Before / After Visualization">
            <img src={result.before_after} alt="before after" className="w-full rounded-md" />
            <p className="mt-3 text-sm text-amber-300">{result.note}</p>
          </Card>
        </>
      )}
    </div>
  );
}
