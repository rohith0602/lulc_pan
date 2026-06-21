import { Route, Routes } from "react-router-dom";
import Layout from "./components/Layout.jsx";
import Overview from "./pages/Overview.jsx";
import DatasetExplorer from "./pages/DatasetExplorer.jsx";
import GisInference from "./pages/GisInference.jsx";
import Prediction from "./pages/Prediction.jsx";
import GradCam from "./pages/GradCam.jsx";
import Segmentation from "./pages/Segmentation.jsx";
import Simulation from "./pages/Simulation.jsx";

export default function App() {
  return (
    <Routes>
      <Route element={<Layout />}>
        <Route path="/" element={<Overview />} />
        <Route path="/dataset" element={<DatasetExplorer />} />
        <Route path="/gis-inference" element={<GisInference />} />
        <Route path="/prediction" element={<Prediction />} />
        <Route path="/gradcam" element={<GradCam />} />
        <Route path="/segmentation" element={<Segmentation />} />
        <Route path="/simulation" element={<Simulation />} />
      </Route>
    </Routes>
  );
}
