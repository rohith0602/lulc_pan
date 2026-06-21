import { useEffect, useState } from "react";

export function useAsync(factory, deps = []) {
  const [data, setData] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");

  useEffect(() => {
    let active = true;
    setLoading(true);
    setError("");
    factory()
      .then((result) => active && setData(result))
      .catch((err) => active && setError(err.message || "Request failed"))
      .finally(() => active && setLoading(false));
    return () => {
      active = false;
    };
  }, deps);

  return { data, loading, error, setData };
}
