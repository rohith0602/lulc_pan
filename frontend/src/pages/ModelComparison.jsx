import { Bar, BarChart, CartesianGrid, Legend, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import Card from "../components/Card.jsx";
import Status from "../components/Status.jsx";
import { useAsync } from "../hooks.js";
import { api } from "../services/api.js";

export default function ModelComparison() {
  const { data, loading, error } = useAsync(api.metrics, []);
  const rows = data
    ? Object.entries(data)
        .filter(([, value]) => value.accuracy !== undefined)
        .map(([key, value]) => ({ key, ...value }))
    : [];

  return (
    <div className="space-y-6">
      <h1 className="text-3xl font-semibold text-white">Model Comparison</h1>
      <Status loading={loading} error={error}>
        <Card title="Comparison Table">
          <div className="overflow-x-auto">
            <table className="w-full min-w-[760px] text-left text-sm">
              <thead className="text-slate-400">
                <tr>
                  {["Model", "Accuracy", "Precision", "Recall", "F1-score", "Training Time", "Inference Time"].map((head) => (
                    <th key={head} className="border-b border-line px-3 py-3">{head}</th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {rows.map((row) => (
                  <tr key={row.key} className="border-b border-line/60">
                    <td className="px-3 py-3 font-medium">{row.model}</td>
                    <td className="px-3 py-3">{row.accuracy?.toFixed(3)}</td>
                    <td className="px-3 py-3">{row.precision?.toFixed(3)}</td>
                    <td className="px-3 py-3">{row.recall?.toFixed(3)}</td>
                    <td className="px-3 py-3">{row.f1_score?.toFixed(3)}</td>
                    <td className="px-3 py-3">{row.training_time_sec}s</td>
                    <td className="px-3 py-3">{row.inference_time_ms}ms</td>
                  </tr>
                ))}
              </tbody>
            </table>
            {!rows.length && <p className="mt-4 text-sm text-slate-400">Train models to populate comparison metrics.</p>}
          </div>
        </Card>
        <Card title="Metric Bar Chart">
          <div className="h-80">
            <ResponsiveContainer>
              <BarChart data={rows}>
                <CartesianGrid stroke="#263656" />
                <XAxis dataKey="model" stroke="#94a3b8" />
                <YAxis stroke="#94a3b8" />
                <Tooltip contentStyle={{ background: "#121a2e", border: "1px solid #263656" }} />
                <Legend />
                <Bar dataKey="accuracy" fill="#38bdf8" />
                <Bar dataKey="f1_score" fill="#22c55e" />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </Card>
      </Status>
    </div>
  );
}
