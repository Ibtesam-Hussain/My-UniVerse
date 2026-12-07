"use client";
import { Canvas, useFrame, useThree } from "@react-three/fiber";
import { Billboard, OrbitControls, Stars as BgStars, Text } from "@react-three/drei";
import { EffectComposer, Bloom } from "@react-three/postprocessing";
import { useEffect, useMemo, useRef, useState, type ComponentRef } from "react";
import * as THREE from "three";
import type { Star, UniverseData } from "@/lib/types";

const TYPE_COLORS: Record<string, string> = {
  course: "#6fc3ff", faculty: "#a99bff", peer: "#7ee0a5", "third party": "#8d97b8",
  society: "#ff8fb1", office: "#ffd166", "accounts office": "#ffa94d",
  library: "#5eead4", personal: "#ffffff",
};
const norm = (t: string) => t.toLowerCase().replace(/_/g, " ");
const colorOf = (t: string) => TYPE_COLORS[norm(t)] ?? "#aab4d8";
const DEFAULT_VIEW_DIRECTION = new THREE.Vector3(0, -280, 330).normalize();

function makeGlow() {
  const c = document.createElement("canvas");
  c.width = c.height = 128;
  const g = c.getContext("2d")!;
  const gr = g.createRadialGradient(64, 64, 0, 64, 64, 64);
  gr.addColorStop(0, "rgba(255,255,255,1)");
  gr.addColorStop(0.2, "rgba(255,255,255,0.4)");
  gr.addColorStop(1, "rgba(255,255,255,0)");
  g.fillStyle = gr;
  g.fillRect(0, 0, 128, 128);
  return new THREE.CanvasTexture(c);
}

function Dust({ n, r, color }: { n: number; r: number; color: string }) {
  const ref = useRef<THREE.Points>(null);
  const geo = useMemo(() => {
    const p = new Float32Array(n * 3);
    for (let i = 0; i < n; i++) {
      const a = Math.random() * Math.PI * 2;
      const d = r * (2 + Math.random() * 4);
      p[i * 3] = Math.cos(a) * d;
      p[i * 3 + 1] = (Math.random() - 0.5) * r * 0.8;
      p[i * 3 + 2] = Math.sin(a) * d;
    }
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.BufferAttribute(p, 3));
    return g;
  }, [n, r]);
  useFrame((_, dt) => { if (ref.current) ref.current.rotation.y += dt * 0.15; });
  return (
    <points ref={ref} geometry={geo}>
      <pointsMaterial color={color} size={0.7} sizeAttenuation transparent opacity={0.7}
        depthWrite={false} blending={THREE.AdditiveBlending} />
    </points>
  );
}

function GalaxyDust() {
  const geo = useMemo(() => {
    const N = 7000, arms = 3, p = new Float32Array(N * 3);
    for (let i = 0; i < N; i++) {
      const t = Math.random(), rad = 40 + t * 380;
      const ang = t * 5 + ((i % arms) / arms) * Math.PI * 2 + (Math.random() - 0.5) * 0.7;
      p[i * 3] = Math.cos(ang) * rad;
      p[i * 3 + 1] = Math.sin(ang) * rad;
      p[i * 3 + 2] = (Math.random() - 0.5) * 24 * (1 - t * 0.6);
    }
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.BufferAttribute(p, 3));
    return g;
  }, []);
  return (
    <points geometry={geo}>
      <pointsMaterial color="#5f78d0" size={0.9} sizeAttenuation transparent opacity={0.3}
        depthWrite={false} blending={THREE.AdditiveBlending} />
    </points>
  );
}

function HoverLabel({ name, position }: { name: string; position: [number, number, number] }) {
  const text = useRef<THREE.Mesh>(null);
  const { camera, size } = useThree();
  const labelPosition = useMemo(() => new THREE.Vector3(), []);

  useFrame(() => {
    if (!text.current || !size.height) return;

    text.current.getWorldPosition(labelPosition);
    labelPosition.applyMatrix4(camera.matrixWorldInverse);
    const depth = Math.abs(labelPosition.z);
    const viewHeight = camera instanceof THREE.PerspectiveCamera
      ? 2 * depth * Math.tan(THREE.MathUtils.degToRad(camera.fov / 2))
      : camera instanceof THREE.OrthographicCamera
        ? (camera.top - camera.bottom) / camera.zoom
        : 1;
    text.current.scale.setScalar((viewHeight * 14) / size.height);
  });

  return (
    <Billboard position={position}>
      <Text
        ref={text}
        anchorX="center"
        anchorY="bottom"
        fontSize={1}
        color="#e8ecff"
        outlineColor="#000000"
        outlineWidth={0.08}
        raycast={() => null}
      >
        {name}
      </Text>
    </Billboard>
  );
}

const radiusOf = (s: Star) => 0.35 + Math.sqrt(s.total) * 0.045;

function StarNode(p: {
  s: Star; active: boolean; label: boolean; glow: THREE.Texture;
  onSelect: (id: string) => void; onHover: (id: string | null) => void;
}) {
  const { s } = p;
  const hex = colorOf(s.type);
  const r = radiusOf(s);
  const core = useMemo(
    () => new THREE.Color(hex).multiplyScalar(p.active ? 3 : 2),
    [hex, p.active]
  );
  return (
    <group position={s.pos}>
      <sprite scale={[r * (p.active ? 14 : 10), r * (p.active ? 14 : 10), 1]}>
        <spriteMaterial map={p.glow} color={hex} transparent opacity={0.9}
          depthWrite={false} blending={THREE.AdditiveBlending} />
      </sprite>
      <mesh
        onClick={(e) => { e.stopPropagation(); p.onSelect(s.id); }}
        onPointerOver={(e) => { e.stopPropagation(); p.onHover(s.id); document.body.style.cursor = "pointer"; }}
        onPointerOut={() => { p.onHover(null); document.body.style.cursor = "auto"; }}
      >
        <sphereGeometry args={[r, 16, 16]} />
        <meshBasicMaterial color={core} toneMapped={false} />
      </mesh>
      <Dust n={Math.min(60, 8 + Math.floor(Math.sqrt(s.total)))} r={r} color={hex} />
      {p.label && (
        <HoverLabel name={s.name} position={[0, r + 3, 0]} />
      )}
    </group>
  );
}

function Links({ data, selected, hidden }: { data: UniverseData; selected: string | null; hidden: Set<string> }) {
  const { all, hi } = useMemo(() => {
    const byId = new Map(data.stars.map((s) => [s.id, s]));
    const a: number[] = [], h: number[] = [];
    for (const l of data.links) {
      const x = byId.get(l.source), y = byId.get(l.target);
      if (!x || !y || hidden.has(x.type) || hidden.has(y.type)) continue;
      a.push(...x.pos, ...y.pos);
      if (selected && (l.source === selected || l.target === selected)) h.push(...x.pos, ...y.pos);
    }
    const mk = (pts: number[]) => {
      const g = new THREE.BufferGeometry();
      g.setAttribute("position", new THREE.Float32BufferAttribute(pts, 3));
      return g;
    };
    return { all: mk(a), hi: mk(h) };
  }, [data, selected, hidden]);
  return (
    <>
      <lineSegments geometry={all}><lineBasicMaterial color="#7f93e6" transparent opacity={0.14} /></lineSegments>
      <lineSegments geometry={hi}><lineBasicMaterial color="#ffffff" transparent opacity={0.8} /></lineSegments>
    </>
  );
}

const SPREAD = 2.6, FLAT = 0.3;

export default function Universe({ data: raw }: { data: UniverseData }) {
  const data = useMemo<UniverseData>(() => ({
    ...raw,
    stars: raw.stars.map((s) => ({
      ...s,
      pos: [s.pos[0] * SPREAD, s.pos[1] * SPREAD, s.pos[2] * SPREAD * FLAT] as [number, number, number],
    })),
  }), [raw]);
  const glow = useMemo(() => makeGlow(), []);
  const [selected, setSelected] = useState<string | null>(null);
  const [hover, setHover] = useState<string | null>(null);
  const [hidden, setHidden] = useState<Set<string>>(new Set());
  const [expandedStar, setExpandedStar] = useState<string | null>(null);
  const [expandedSubjectsStar, setExpandedSubjectsStar] = useState<string | null>(null);
  const [resettingRotation, setResettingRotation] = useState(false);
  const controls = useRef<ComponentRef<typeof OrbitControls>>(null);
  const resetFrame = useRef<number | null>(null);

  const byId = useMemo(() => new Map(data.stars.map((s) => [s.id, s])), [data]);
  const sel = selected ? byId.get(selected) ?? null : null;
  const detailsExpanded = sel !== null && expandedStar === sel.id;
  const subjectsExpanded = sel !== null && expandedSubjectsStar === sel.id;
  const recentWeeks = sel
    ? Object.entries(sel.weekly).sort(([a], [b]) => a.localeCompare(b)).slice(-12)
    : [];
  const related = useMemo(() => {
    if (!sel) return [];
    return data.links
      .filter((l) => l.source === sel.id || l.target === sel.id)
      .sort((a, b) => b.strength - a.strength)
      .slice(0, 6)
      .map((l) => byId.get(l.source === sel.id ? l.target : l.source)!)
      .filter(Boolean);
  }, [sel, data, byId]);

  const toggle = (t: string) =>
    setHidden((h) => { const n = new Set(h); n.has(t) ? n.delete(t) : n.add(t); return n; });

  useEffect(() => () => {
    if (resetFrame.current !== null) cancelAnimationFrame(resetFrame.current);
  }, []);

  const resetRotation = () => {
    const control = controls.current;
    if (!control) return;

    if (resetFrame.current !== null) cancelAnimationFrame(resetFrame.current);
    setResettingRotation(true);

    const distance = control.getDistance();
    const startPosition = control.object.position.clone();
    const startTarget = control.target.clone();
    const targetPosition = new THREE.Vector3(0, 0, 0);
    const endPosition = targetPosition.clone().addScaledVector(DEFAULT_VIEW_DIRECTION, distance);
    const duration = 700;
    let startTime: number | null = null;

    const animate = (time: number) => {
      if (startTime === null) startTime = time;
      const progress = Math.min((time - startTime) / duration, 1);
      const eased = 1 - Math.pow(1 - progress, 3);

      control.object.position.lerpVectors(startPosition, endPosition, eased);
      control.target.lerpVectors(startTarget, targetPosition, eased);
      control.update();

      if (progress < 1) {
        resetFrame.current = requestAnimationFrame(animate);
      } else {
        resetFrame.current = null;
        setResettingRotation(false);
      }
    };

    resetFrame.current = requestAnimationFrame(animate);
  };

  return (
    <div className="fixed inset-0 bg-[#05070f] text-[#e8ecff]">
      <Canvas camera={{ position: [0, -280, 330], fov: 55, far: 2000 }} onPointerMissed={() => setSelected(null)}>
        <color attach="background" args={["#05070f"]} />
        <BgStars radius={900} depth={80} count={4000} factor={6} fade speed={0.5} />
        <GalaxyDust />
        <Links data={data} selected={selected} hidden={hidden} />
        {data.stars.filter((s) => !hidden.has(s.type)).map((s) => (
          <StarNode key={s.id} s={s} glow={glow}
            active={s.id === selected || s.id === hover}
            label={s.id === hover}
            onSelect={setSelected} onHover={setHover} />
        ))}
        <OrbitControls ref={controls} enableDamping autoRotate={!selected && !resettingRotation} autoRotateSpeed={0.25} />
        <EffectComposer>
          <Bloom intensity={0.7} luminanceThreshold={0.35} mipmapBlur />
        </EffectComposer>
      </Canvas>

      <div className="pointer-events-none absolute left-4 top-3">
        <h1 className="text-xl font-bold">My UniVerse</h1>
        <p className="text-sm text-slate-400">{data.stars.length} stars · {data.links.length} links</p>
      </div>

      <button
        type="button"
        onClick={resetRotation}
        className="absolute left-4 top-20 rounded-full border border-slate-600 bg-slate-900/80 px-3 py-1 text-xs text-slate-200 hover:bg-slate-800"
      >
        Reset rotation
      </button>

      <div className="absolute bottom-4 left-4 flex max-w-[60vw] flex-wrap gap-2">
        {Object.entries(data.types).map(([t, n]) => (
          <button
            key={t} onClick={() => toggle(t)}
            className="rounded-full border border-slate-600 bg-slate-900/80 px-3 py-1 text-xs"
            style={{ opacity: hidden.has(t) ? 0.35 : 1 }}
          >
            <span className="mr-1.5 inline-block h-2 w-2 rounded-full" style={{ background: colorOf(t) }} />
            {t} ({n})
          </button>
        ))}
      </div>

      {sel && (
        <aside className="absolute right-4 top-4 max-h-[calc(100vh-2rem)] w-72 overflow-y-auto rounded-xl border border-slate-700 bg-slate-900/90 p-4 text-sm">
          <div className="flex items-start justify-between gap-3">
            <h2 className="text-base font-semibold" style={{ color: colorOf(sel.type) }}>{sel.name}</h2>
            <button
              type="button"
              aria-expanded={detailsExpanded}
              onClick={() => setExpandedStar(detailsExpanded ? null : sel.id)}
              className="shrink-0 text-xs text-slate-300 underline underline-offset-2 hover:text-white"
            >
              {detailsExpanded ? "Show less" : "See more"}
            </button>
          </div>
          <p className="text-slate-400">{sel.type} · {sel.total} emails · {sel.active_weeks} active weeks</p>
          <p className="mt-1 text-slate-400">{sel.first_seen} → {sel.last_seen}</p>
          <p className="mt-1 text-slate-400">
            Busiest: {data.semesters[sel.busiest_semester]?.label} ({sel.per_semester[sel.busiest_semester]})
          </p>
          {sel.top_subjects.length > 0 && (
            <>
              <div className="mt-3 flex items-center justify-between gap-2">
                <h3 className="text-xs uppercase text-slate-500">Top subjects</h3>
                {sel.top_subjects.length > 3 && (
                  <button
                    type="button"
                    aria-expanded={subjectsExpanded}
                    onClick={() => setExpandedSubjectsStar(subjectsExpanded ? null : sel.id)}
                    className="text-xs text-slate-300 underline underline-offset-2 hover:text-white"
                  >
                    {subjectsExpanded ? "Show less" : "Show all"}
                  </button>
                )}
              </div>
              <ul>
                {(subjectsExpanded ? sel.top_subjects : sel.top_subjects.slice(0, 3)).map((x) => (
                  <li key={x.subject} className="whitespace-normal break-words">
                    {x.subject} <span className="text-slate-500">({x.count})</span>
                  </li>
                ))}
              </ul>
            </>
          )}
          {detailsExpanded && (
            <div className="mt-3 space-y-3 border-t border-slate-700 pt-3">
              <div>
                <h3 className="text-xs uppercase text-slate-500">Activity details</h3>
                <p className="mt-1 text-slate-400">Senders: {sel.sender_count}</p>
                <p className="text-slate-400">
                  Typical reply gap: {sel.reply_gap_hours_median === null
                    ? "Unavailable"
                    : `${sel.reply_gap_hours_median.toFixed(1)} hours`}
                </p>
              </div>
              {sel.names_used.length > 0 && (
                <div>
                  <h3 className="text-xs uppercase text-slate-500">Names used</h3>
                  <ul className="mt-1 text-slate-400">
                    {sel.names_used.map((name) => <li key={name}>{name}</li>)}
                  </ul>
                </div>
              )}
              <div>
                <h3 className="text-xs uppercase text-slate-500">Semester activity</h3>
                <ul className="mt-1 text-slate-400">
                  {data.semesters.map((semester, index) => ({
                    semester,
                    count: sel.per_semester[index] ?? 0,
                  })).filter(({ count }) => count > 0).map(({ semester, count }) => (
                    <li key={semester.id}>{semester.label}: {count}</li>
                  ))}
                </ul>
              </div>
              {recentWeeks.length > 0 && (
                <div>
                  <h3 className="text-xs uppercase text-slate-500">Recent weekly activity</h3>
                  <ul className="mt-1 text-slate-400">
                    {recentWeeks.map(([week, count]) => <li key={week}>{week}: {count}</li>)}
                  </ul>
                </div>
              )}
            </div>
          )}
          {related.length > 0 && (
            <>
              <h3 className="mt-3 text-xs uppercase text-slate-500">Related</h3>
              <ul>
                {related.map((r) => (
                  <li key={r.id}><button className="underline-offset-2 hover:underline" onClick={() => setSelected(r.id)}>{r.name}</button></li>
                ))}
              </ul>
            </>
          )}
        </aside>
      )}
    </div>
  );
}