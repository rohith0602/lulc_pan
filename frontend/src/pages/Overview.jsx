import Card from "../components/Card.jsx";
import MetricGrid from "../components/MetricGrid.jsx";
import Status from "../components/Status.jsx";
import { api } from "../services/api.js";
import { useAsync } from "../hooks.js";

const mapPoints = [
  { lat: 28.7041, lon: 77.1025, className: "Builtup", color: "#ef4444" },
  { lat: 19.076, lon: 72.8777, className: "Builtup", color: "#ef4444" },
  { lat: 12.9716, lon: 77.5946, className: "Builtup", color: "#ef4444" },
  { lat: 30.901, lon: 75.8573, className: "Cropland", color: "#facc15" },
  { lat: 26.9124, lon: 75.7873, className: "Cropland", color: "#facc15" },
  { lat: 16.5062, lon: 80.648, className: "Cropland", color: "#facc15" },
  { lat: 30.3165, lon: 78.0322, className: "Forest", color: "#16a34a" },
  { lat: 26.2006, lon: 92.9376, className: "Forest", color: "#16a34a" },
  { lat: 11.4102, lon: 76.695, className: "Forest", color: "#16a34a" },
  { lat: 19.8399, lon: 85.4788, className: "Water", color: "#2563eb" },
  { lat: 23.47, lon: 77.45, className: "Water", color: "#2563eb" },
  { lat: 26.15, lon: 91.75, className: "Water", color: "#2563eb" },
  { lat: 34.1526, lon: 77.5771, className: "Bareland", color: "#b45309" },
  { lat: 26.2389, lon: 73.0243, className: "Bareland", color: "#b45309" },
  { lat: 23.0225, lon: 72.5714, className: "Bareland", color: "#b45309" },
  { lat: 22.5726, lon: 88.3639, className: "Wetland / Grassland", color: "#65a30d" },
  { lat: 25.5788, lon: 91.8933, className: "Wetland / Grassland", color: "#65a30d" },
  { lat: 10.8505, lon: 76.2711, className: "Wetland / Grassland", color: "#65a30d" }
];

const lulcLegend = [
  ["Builtup", "#ef4444"],
  ["Cropland", "#facc15"],
  ["Forest", "#16a34a"],
  ["Water", "#2563eb"],
  ["Bareland", "#b45309"],
  ["Wetland / Grassland", "#65a30d"]
];

const mapBounds = {
  minLat: 6,
  maxLat: 36.8,
  minLon: 68,
  maxLon: 97.6
};

const tileZoom = 5;
const tileProvider = "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile";

function lonToTile(lon, zoom) {
  return ((lon + 180) / 360) * 2 ** zoom;
}

function latToTile(lat, zoom) {
  const radians = (lat * Math.PI) / 180;
  return ((1 - Math.log(Math.tan(radians) + 1 / Math.cos(radians)) / Math.PI) / 2) * 2 ** zoom;
}

function projectPoint(lat, lon) {
  const leftEdge = lonToTile(mapBounds.minLon, tileZoom);
  const rightEdge = lonToTile(mapBounds.maxLon, tileZoom);
  const topEdge = latToTile(mapBounds.maxLat, tileZoom);
  const bottomEdge = latToTile(mapBounds.minLat, tileZoom);
  const left = ((lonToTile(lon, tileZoom) - leftEdge) / (rightEdge - leftEdge)) * 100;
  const top = ((latToTile(lat, tileZoom) - topEdge) / (bottomEdge - topEdge)) * 100;
  return { left: `${left}%`, top: `${top}%` };
}

function mapTiles() {
  const minX = Math.floor(lonToTile(mapBounds.minLon, tileZoom));
  const maxX = Math.floor(lonToTile(mapBounds.maxLon, tileZoom));
  const minY = Math.floor(latToTile(mapBounds.maxLat, tileZoom));
  const maxY = Math.floor(latToTile(mapBounds.minLat, tileZoom));
  const leftEdge = lonToTile(mapBounds.minLon, tileZoom);
  const rightEdge = lonToTile(mapBounds.maxLon, tileZoom);
  const topEdge = latToTile(mapBounds.maxLat, tileZoom);
  const bottomEdge = latToTile(mapBounds.minLat, tileZoom);
  const tiles = [];

  for (let x = minX; x <= maxX; x += 1) {
    for (let y = minY; y <= maxY; y += 1) {
      tiles.push({
        x,
        y,
        left: `${((x - leftEdge) / (rightEdge - leftEdge)) * 100}%`,
        top: `${((y - topEdge) / (bottomEdge - topEdge)) * 100}%`,
        width: `${(1 / (rightEdge - leftEdge)) * 100}%`,
        height: `${(1 / (bottomEdge - topEdge)) * 100}%`
      });
    }
  }
  return tiles;
}

function IndiaGisMap({ totalImages }) {
  const tiles = mapTiles();

  return (
    <Card title="Earth Engine Style GIS View" subtitle="Representative Pan-India LULC state sampling layer">
      <div className="gee-workbench">
        <div className="gee-map">
          <div className="gee-toolbar">
            <button type="button">Map</button>
            <button type="button">Satellite</button>
            <button type="button">Terrain</button>
          </div>

          <div className="gee-zoom">
            <button type="button">+</button>
            <button type="button">-</button>
          </div>

          <div className="gee-scale">500 km</div>

          <div className="gee-tiles">
            {tiles.map((tile) => (
              <img
                key={`${tile.x}-${tile.y}`}
                src={`${tileProvider}/${tileZoom}/${tile.y}/${tile.x}`}
                alt=""
                style={{
                  left: tile.left,
                  top: tile.top,
                  width: tile.width,
                  height: tile.height
                }}
              />
            ))}
            <div className="gee-tint" />
            <div className="gee-grid" />
            {mapPoints.map((point, index) => (
              <div
                key={`${point.className}-${index}`}
                className="gee-marker"
                style={{ ...projectPoint(point.lat, point.lon), "--marker-color": point.color }}
                title={`${point.className}: ${point.lat.toFixed(3)}, ${point.lon.toFixed(3)}`}
              >
                <span />
              </div>
            ))}
          </div>
        </div>

        <aside className="gee-sidecar">
          <div className="rounded-md border border-line bg-panelSoft p-4">
            <p className="text-xs uppercase tracking-wide text-slate-400">Dataset footprint</p>
            <p className="mt-1 text-3xl font-semibold text-white">{totalImages ?? 6000}</p>
            <p className="mt-1 text-xs text-slate-300">balanced LULC chips with representative on-land state markers</p>
          </div>
          <div className="rounded-md border border-line bg-panelSoft p-4">
            <div className="flex items-center justify-between gap-3">
              <p className="text-sm font-semibold text-white">Layers</p>
              <span className="rounded bg-white/10 px-2 py-1 text-[11px] text-slate-300">z{tileZoom}</span>
            </div>
            <div className="mt-3 space-y-2">
            {["Satellite basemap", "Sentinel-2 RGB chips", "ESA WorldCover masks", "U-Net 4-class output"].map(
                (layer, index) => (
                  <label key={layer} className="flex items-center gap-2 text-xs text-slate-200">
                    <input type="checkbox" checked readOnly />
                    <span>{layer}</span>
                    <span className="ml-auto text-slate-500">{index === 0 ? "base" : "on"}</span>
                  </label>
                )
              )}
            </div>
          </div>
          <div className="rounded-md border border-line bg-panelSoft p-4">
            <p className="text-sm font-semibold text-white">Class Legend</p>
            <div className="mt-3 grid gap-2">
              {lulcLegend.map(([name, color]) => (
                <div key={name} className="flex items-center gap-2 text-xs text-white">
                  <span className="h-3 w-3 rounded-full border border-white/60" style={{ backgroundColor: color }} />
                  <span>{name}</span>
                </div>
              ))}
            </div>
          </div>
        </aside>
      </div>
    </Card>
  );
}

export default function Overview() {
  const dataset = useAsync(api.datasetSummary, []);
  const model = useAsync(api.modelStatus, []);
  const metrics = useAsync(api.metrics, []);

  const trainedModels = metrics.data
    ? Object.values(metrics.data).filter((item) => item && item.accuracy !== undefined)
    : [];

  return (
    <div className="space-y-6">
      <section className="hero-panel">
        <div className="hero-inner">
          <span className="status-pill">Pan-India LULC · Sentinel-2 · Explainable AI</span>
          <h1 className="mt-5 max-w-4xl text-4xl font-semibold leading-tight text-white md:text-6xl">
            GeoVision AI
          </h1>
          <p className="mt-4 max-w-3xl text-lg leading-8 text-slate-200">
            Explainable deep learning dashboard for Indian land use and land cover classification,
            using a balanced 6000-chip Sentinel-2 dataset, trained EfficientNet-B0 inference,
            Grad-CAM visual evidence, U-Net segmentation, and scenario simulation.
          </p>
          <div className="mt-6 flex flex-wrap gap-3">
            <span className="status-pill">Accuracy 94.92%</span>
            <span className="status-pill">Weighted F1 94.92%</span>
            <span className="status-pill">6 LULC Classes</span>
          </div>
        </div>
      </section>

      <Status loading={dataset.loading || model.loading} error={dataset.error || model.error}>
        {dataset.data && model.data && (
          <MetricGrid
            items={[
              { label: "Dataset Images", value: dataset.data.total_images },
              { label: "Class Balance", value: dataset.data.balance_status },
              {
                label: "Model Checkpoint",
                value: model.data.checkpoint_exists ? "Loaded" : "Waiting"
              },
              { label: "Primary Model", value: model.data.primary_model }
            ]}
          />
        )}
      </Status>

      <IndiaGisMap totalImages={dataset.data?.total_images} />

      {metrics.data?.["EfficientNet-B0"] && (
        <Card title="Final Model Performance" subtitle="Evaluated on stratified 20% held-out split">
          <div className="grid gap-4 md:grid-cols-4">
            {[
              ["Accuracy", metrics.data["EfficientNet-B0"].accuracy],
              ["Precision", metrics.data["EfficientNet-B0"].precision],
              ["Recall", metrics.data["EfficientNet-B0"].recall],
              ["F1-score", metrics.data["EfficientNet-B0"].f1_score]
            ].map(([label, value]) => (
              <div key={label} className="rounded-lg bg-panelSoft p-4">
                <p className="text-sm text-slate-400">{label}</p>
                <p className="mt-2 text-3xl font-semibold text-accent">
                  {(value * 100).toFixed(2)}%
                </p>
              </div>
            ))}
          </div>
        </Card>
      )}

      <div className="grid gap-5 lg:grid-cols-3">
        <Card title="Dataset Source" subtitle="Custom Pan-India LULC image chips">
          <p className="text-sm leading-6 text-slate-300">
            Sentinel-2 RGB chips generated from balanced coordinate points and ESA WorldCover-derived labels.
            The current ImageFolder dataset has six classes and is ready for PyTorch training.
          </p>
        </Card>
        <Card title="Primary Model" subtitle="EfficientNet-B0 checkpoint workflow">
          <p className="text-sm leading-6 text-slate-300">
            The dashboard is ready for your trained EfficientNet-B0 `.pth` file. Prediction and Grad-CAM use
            fallback visual logic until the checkpoint is uploaded or placed in the backend model folder.
          </p>
        </Card>
        <Card title="Research Contribution" subtitle="Transparent model validation">
          <p className="text-sm leading-6 text-slate-300">
            The dashboard combines dataset creation, model validation, Grad-CAM heatmaps, U-Net segmentation,
            and clearly labeled simulation tools for evaluator-friendly interpretation.
          </p>
        </Card>
      </div>

      <Card title="Feature Readiness">
        <div className="grid gap-3 md:grid-cols-2 xl:grid-cols-3">
          {[
            ["Dataset Explorer", "Ready", "Reads class counts, samples, and 80/20 split directly from the ImageFolder dataset."],
            ["Prediction", model.data?.checkpoint_exists ? "Model ready" : "Fallback ready", "Accepts uploaded chips and returns class, confidence, and top-3 predictions."],
            ["Grad-CAM", model.data?.checkpoint_exists ? "True Grad-CAM ready" : "Fallback ready", "Returns original image, heatmap, and overlay. Uses visual saliency until the trained CNN is supplied."],
            ["Segmentation", "Ready", "Runs the trained 4-class U-Net and returns mask, overlay, area chart, IoU, and Dice metrics."],
            ["Scenario Simulation", "Ready", "Produces before/after visualization with the required scenario-only warning."]
          ].map(([name, status, description]) => (
            <div key={name} className="rounded-lg border border-line bg-panelSoft p-4">
              <div className="flex items-center justify-between gap-3">
                <h3 className="font-semibold text-white">{name}</h3>
                <span className="rounded-md bg-accent/10 px-2 py-1 text-xs font-medium text-accent">
                  {status}
                </span>
              </div>
              <p className="mt-3 text-sm leading-6 text-slate-300">{description}</p>
            </div>
          ))}
        </div>
      </Card>

      <Card title="System Architecture">
        <div className="grid gap-3 text-sm text-slate-200 md:grid-cols-5">
          {["Sentinel-2 Chips", "FastAPI Backend", "Training Modules", "Explainability", "React Dashboard"].map(
            (step, index) => (
              <div key={step} className="rounded-lg border border-line bg-panelSoft p-4">
                <p className="text-xs text-accent">0{index + 1}</p>
                <p className="mt-2 font-semibold">{step}</p>
              </div>
            )
          )}
        </div>
      </Card>
    </div>
  );
}
