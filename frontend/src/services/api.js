const API_BASE = "/api";

async function request(path, options = {}) {
  const response = await fetch(`${API_BASE}${path}`, options);
  if (!response.ok) {
    const text = await response.text();
    throw new Error(text || `Request failed: ${response.status}`);
  }
  return response.json();
}

export const api = {
  datasetSummary: () => request("/dataset/summary"),
  validateDataset: () => request("/dataset/validate"),
  metrics: () => request("/metrics"),
  segmentationStatus: () => request("/segmentation/status"),
  modelStatus: () => request("/model/status"),
  uploadPrimaryModel: (file) => {
    const form = new FormData();
    form.append("file", file);
    return request("/model/upload-primary", { method: "POST", body: form });
  },
  train: (model, params = {}) => {
    const query = new URLSearchParams(params).toString();
    return request(`/train/${model}${query ? `?${query}` : ""}`, { method: "POST" });
  },
  predict: (file, model) => {
    const form = new FormData();
    form.append("file", file);
    form.append("model", model);
    return request("/predict", { method: "POST", body: form });
  },
  predictLocation: (latitude, longitude, model = "efficientnet") =>
    request("/predict-location", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ latitude, longitude, model })
    }),
  gradcam: (file, model) => {
    const form = new FormData();
    form.append("file", file);
    form.append("model", model);
    return request("/gradcam", { method: "POST", body: form });
  },
  segment: (file) => {
    const form = new FormData();
    form.append("file", file);
    return request("/segment", { method: "POST", body: form });
  },
  explain: (payload) =>
    request("/explain", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload)
    }),
  simulate: (file, urbanGrowth, vegetationLoss) => {
    const form = new FormData();
    form.append("file", file);
    form.append("urban_growth_percentage", urbanGrowth);
    form.append("vegetation_reduction_percentage", vegetationLoss);
    return request("/scenario-simulation", { method: "POST", body: form });
  }
};
