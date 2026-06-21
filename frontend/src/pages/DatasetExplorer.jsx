import { Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import Card from "../components/Card.jsx";
import MetricGrid from "../components/MetricGrid.jsx";
import Status from "../components/Status.jsx";
import { api } from "../services/api.js";
import { useAsync } from "../hooks.js";

export default function DatasetExplorer() {
  const { data, loading, error } = useAsync(api.datasetSummary, []);
  const chartData = data
    ? Object.entries(data.class_distribution).map(([name, count]) => ({ name, count }))
    : [];

  return (
    <div className="space-y-6">
      <h1 className="text-3xl font-semibold text-white">Dataset Explorer</h1>
      <Status loading={loading} error={error}>
        {data && (
          <>
            <MetricGrid
              items={[
                { label: "Total Images", value: data.total_images },
                { label: "Classes", value: data.class_count },
                { label: "Balance", value: data.balance_status },
                { label: "Train/Test", value: "80 / 20" }
              ]}
            />
            <div className="grid gap-5 xl:grid-cols-2">
              <Card title="Class Distribution">
                <div className="h-80">
                  <ResponsiveContainer>
                    <BarChart data={chartData}>
                      <CartesianGrid stroke="#263656" />
                      <XAxis dataKey="name" stroke="#94a3b8" tick={{ fontSize: 12 }} />
                      <YAxis stroke="#94a3b8" />
                      <Tooltip contentStyle={{ background: "#121a2e", border: "1px solid #263656" }} />
                      <Bar dataKey="count" fill="#38bdf8" radius={[4, 4, 0, 0]} />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              </Card>
              <Card title="Train/Test Split">
                <div className="space-y-3">
                  {Object.entries(data.train_test_split).map(([name, split]) => (
                    <div key={name} className="flex items-center justify-between rounded-md bg-panelSoft p-3">
                      <span>{name}</span>
                      <span className="text-sm text-slate-300">{split.train} train / {split.test} test</span>
                    </div>
                  ))}
                </div>
              </Card>
            </div>
            <Card title="Sample Images by Class">
              <div className="grid gap-5 md:grid-cols-2 xl:grid-cols-3">
                {Object.entries(data.sample_images).map(([name, samples]) => (
                  <div key={name} className="rounded-lg border border-line bg-panelSoft p-3">
                    <h3 className="mb-3 font-semibold">{name}</h3>
                    <div className="grid grid-cols-2 gap-2">
                      {samples.map((sample) => (
                        <img
                          key={sample.filename}
                          src={sample.image}
                          alt={sample.filename}
                          className="aspect-square w-full rounded-md object-cover"
                        />
                      ))}
                    </div>
                  </div>
                ))}
              </div>
            </Card>
          </>
        )}
      </Status>
    </div>
  );
}
