import { NavLink, Outlet } from "react-router-dom";
import {
  Camera,
  Database,
  FlaskConical,
  Home,
  Layers3,
  Map,
  MapPinned,
  Sparkles
} from "lucide-react";

const navItems = [
  { to: "/", label: "Overview", icon: Home },
  { to: "/dataset", label: "Dataset", icon: Database },
  { to: "/gis-inference", label: "GIS Inference", icon: MapPinned },
  { to: "/prediction", label: "Prediction", icon: Camera },
  { to: "/gradcam", label: "Grad-CAM", icon: Sparkles },
  { to: "/segmentation", label: "Segmentation", icon: Layers3 },
  { to: "/simulation", label: "Simulation", icon: Map }
];

export default function Layout() {
  return (
    <div className="app-shell">
      <aside className="sidebar">
        <div className="mb-8">
          <div className="flex h-11 w-11 items-center justify-center rounded-lg bg-accent/15 text-accent">
            <FlaskConical size={24} />
          </div>
          <h1 className="mt-4 text-xl font-semibold">GeoVision AI</h1>
          <p className="mt-1 text-sm text-slate-400">Explainable Pan-India LULC dashboard</p>
        </div>
        <nav className="space-y-1">
          {navItems.map(({ to, label, icon: Icon }) => (
            <NavLink
              key={to}
              to={to}
              end={to === "/"}
              className={({ isActive }) =>
                `flex items-center gap-3 rounded-md px-3 py-2.5 text-sm transition ${
                  isActive
                    ? "bg-accent/15 text-accent"
                    : "text-slate-300 hover:bg-panelSoft hover:text-white"
                }`
              }
            >
              <Icon size={18} />
              <span>{label}</span>
            </NavLink>
          ))}
        </nav>
      </aside>
      <main className="main-content">
        <div className="page-wrap">
          <Outlet />
        </div>
      </main>
    </div>
  );
}
