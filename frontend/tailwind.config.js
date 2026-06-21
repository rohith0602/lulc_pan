/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{js,jsx}"],
  theme: {
    extend: {
      colors: {
        ink: "#0b1020",
        panel: "#121a2e",
        panelSoft: "#18223a",
        line: "#263656",
        accent: "#38bdf8",
        green: "#22c55e",
        amber: "#f59e0b"
      },
      boxShadow: {
        glow: "0 18px 50px rgba(56, 189, 248, 0.12)"
      }
    }
  },
  plugins: []
};
