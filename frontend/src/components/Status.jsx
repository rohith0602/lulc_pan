export default function Status({ loading, error, children }) {
  if (loading) return <p className="text-sm text-slate-400">Loading...</p>;
  if (error) return <p className="text-sm text-rose-300">{error}</p>;
  return children;
}
