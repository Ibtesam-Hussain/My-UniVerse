"use client";
import { useEffect, useState } from "react";
import dynamic from "next/dynamic";
import type { UniverseData } from "@/lib/types";

const Universe = dynamic(() => import("@/components/Universe"), { ssr: false });

export default function Page() {
  const [data, setData] = useState<UniverseData | null>(null);
  const [err, setErr] = useState("");
  useEffect(() => {
    fetch("/data/universe.json")
      .then((r) => { if (!r.ok) throw new Error(String(r.status)); return r.json(); })
      .then(setData)
      .catch((e) => setErr(String(e)));
  }, []);
  if (err) return <p className="p-6 text-red-400">Could not load universe.json ({err}). Run export_universe.py first.</p>;
  if (!data) return <p className="p-6 text-slate-400">Loading…</p>;
  return <Universe data={data} />;
}