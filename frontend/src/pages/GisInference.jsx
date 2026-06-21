import { useMemo, useState } from "react";
import { Crosshair, Loader2, MapPin, Satellite } from "lucide-react";
import { MapContainer, Marker, Popup, TileLayer, useMapEvents } from "react-leaflet";
import L from "leaflet";
import "leaflet/dist/leaflet.css";
import Card from "../components/Card.jsx";
import { api } from "../services/api.js";

const INDIA_CENTER = [22.3511, 78.6677];

function ClickCapture({ onSelect }) {
  useMapEvents({
    click(event) {
      onSelect(event.latlng);
    }
  });
  return null;
}

function percent(value) {
  if (typeof value !== "number") return "--";
  return `${(value * 100).toFixed(2)}%`;
}

export default function GisInference() {
  const [selected, setSelected] = useState(null);
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  const markerIcon = useMemo(
    () =>
      L.divIcon({
        className: "location-inference-marker",
        html: "<span></span>",
        iconSize: [28, 28],
        iconAnchor: [14, 14],
        popupAnchor: [0, -16]
      }),
    []
  );

  async function runLocationInference(latlng) {
    setSelected(latlng);
    setResult(null);
    setError("");
    setLoading(true);
    try {
      setResult(await api.predictLocation(latlng.lat, latlng.lng));
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  }

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-start justify-between gap-4">
        <div>
          <p className="status-pill mb-3">
            <Satellite size={14} />
            Earth Engine Sentinel-2
          </p>
          <h1 className="text-3xl font-semibold text-white">Interactive GIS LULC Inference</h1>
          <p className="mt-2 max-w-3xl text-sm text-slate-400">
            Click a location on the satellite map to fetch a 224x224 Sentinel-2 RGB chip,
            classify it with the trained model, and inspect the Grad-CAM explanation.
          </p>
        </div>
        <div className="rounded-md border border-line bg-panelSoft px-4 py-3 text-sm text-slate-300">
          <div className="flex items-center gap-2 text-white">
            <Crosshair size={16} />
            Click map to infer
          </div>
          {selected && (
            <p className="mt-1 font-mono text-xs text-slate-400">
              {selected.lat.toFixed(5)}, {selected.lng.toFixed(5)}
            </p>
          )}
        </div>
      </div>

      <Card>
        <div className="gis-inference-map">
          <MapContainer center={INDIA_CENTER} zoom={5} minZoom={4} maxZoom={18} scrollWheelZoom>
            <TileLayer
              attribution="Tiles &copy; Esri, Maxar, Earthstar Geographics, and the GIS User Community"
              url="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}"
            />
            <TileLayer
              attribution="Labels &copy; Esri"
              url="https://services.arcgisonline.com/ArcGIS/rest/services/Reference/World_Boundaries_and_Places/MapServer/tile/{z}/{y}/{x}"
            />
            <ClickCapture onSelect={runLocationInference} />
            {selected && (
              <Marker position={[selected.lat, selected.lng]} icon={markerIcon}>
                <Popup minWidth={250}>
                  <div className="space-y-2 text-slate-900">
                    <div className="flex items-center gap-2 font-semibold">
                      <MapPin size={16} />
                      Selected Location
                    </div>
                    <p className="font-mono text-xs">
                      {selected.lat.toFixed(5)}, {selected.lng.toFixed(5)}
                    </p>
                    {loading && (
                      <p className="flex items-center gap-2 text-sm text-slate-600">
                        <Loader2 className="animate-spin" size={15} />
                        Fetching Sentinel-2 chip...
                      </p>
                    )}
                    {result && (
                      <div className="space-y-2">
                        <p className="text-sm">
                          <strong>{result.predicted_class}</strong> with{" "}
                          <strong>{percent(result.confidence)}</strong> confidence
                        </p>
                        <div className="space-y-1">
                          {result.top3?.map((item) => (
                            <div key={item.class_name} className="flex justify-between gap-4 text-xs">
                              <span>{item.class_name}</span>
                              <span>{percent(item.confidence)}</span>
                            </div>
                          ))}
                        </div>
                      </div>
                    )}
                    {error && <p className="text-sm text-red-700">{error}</p>}
                  </div>
                </Popup>
              </Marker>
            )}
          </MapContainer>
        </div>
      </Card>

      {error && (
        <div className="rounded-md border border-rose-400/40 bg-rose-500/10 p-4 text-sm text-rose-200">
          {error}
        </div>
      )}

      <div className="grid gap-5 xl:grid-cols-[0.9fr_1.1fr]">
        <Card title="Location Prediction" subtitle="Model output from the Earth Engine chip">
          {result ? (
            <div className="space-y-4">
              <div className="rounded-md bg-panelSoft p-4">
                <p className="text-sm text-slate-400">Predicted class</p>
                <p className="mt-1 text-3xl font-semibold text-accent">{result.predicted_class}</p>
                <p className="mt-2 text-sm text-slate-300">Confidence: {percent(result.confidence)}</p>
              </div>
              <div className="space-y-2">
                {result.top3?.map((item) => (
                  <div key={item.class_name} className="flex justify-between rounded-md bg-panelSoft p-3">
                    <span>{item.class_name}</span>
                    <span>{percent(item.confidence)}</span>
                  </div>
                ))}
              </div>
              <p className="rounded-md border border-amber-400/35 bg-amber-400/10 p-3 text-sm text-amber-200">
                {result.disclaimer}
              </p>
            </div>
          ) : (
            <p className="text-sm text-slate-400">
              Select any point on the map. The backend will fetch recent Sentinel-2 imagery around
              that coordinate and run the trained classifier.
            </p>
          )}
        </Card>

        <Card title="Ollama Explanation" subtitle="Uses local Ollama when available, otherwise a rule-based fallback">
          {result ? (
            <div className="space-y-3">
              <p className="text-sm leading-6 text-slate-200">{result.explanation}</p>
              <p className="text-xs uppercase tracking-wider text-slate-500">
                Source: {result.explanation_source || "fallback"}
              </p>
            </div>
          ) : (
            <p className="text-sm text-slate-400">The explanation appears after a location is classified.</p>
          )}
        </Card>
      </div>

      <div className="grid gap-5 xl:grid-cols-3">
        <Card title="Sentinel-2 Chip" subtitle="224x224 RGB image, bands B4/B3/B2">
          {result?.satellite_chip ? (
            <img className="gis-result-image" src={result.satellite_chip} alt="Sentinel-2 RGB chip" />
          ) : (
            <div className="gis-empty-panel">No chip selected</div>
          )}
        </Card>
        <Card title="Grad-CAM Heatmap" subtitle="Model attention intensity">
          {result?.gradcam_heatmap ? (
            <img className="gis-result-image" src={result.gradcam_heatmap} alt="Grad-CAM heatmap" />
          ) : (
            <div className="gis-empty-panel">No heatmap yet</div>
          )}
        </Card>
        <Card title="Grad-CAM Overlay" subtitle="Heatmap over the Sentinel-2 chip">
          {result?.gradcam_overlay ? (
            <img className="gis-result-image" src={result.gradcam_overlay} alt="Grad-CAM overlay" />
          ) : (
            <div className="gis-empty-panel">No overlay yet</div>
          )}
        </Card>
      </div>
    </div>
  );
}
