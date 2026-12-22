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



// helper function to make the space dust more realistic on zooming in 
let _dot: THREE.CanvasTexture | null = null;
function dotTex() {
  if (_dot) return _dot;
  const c = document.createElement("canvas");
  c.width = c.height = 64;
  const g = c.getContext("2d")!;
  const gr = g.createRadialGradient(32, 32, 0, 32, 32, 32);
  gr.addColorStop(0, "rgba(255,255,255,1)");
  gr.addColorStop(0.4, "rgba(255,255,255,0.6)");
  gr.addColorStop(1, "rgba(255,255,255,0)");
  g.fillStyle = gr;
  g.fillRect(0, 0, 64, 64);
  return (_dot = new THREE.CanvasTexture(c));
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
      <pointsMaterial map={dotTex()} alphaTest={0.01} color={color} size={0.7} sizeAttenuation
      transparent opacity={0.7} depthWrite={false} blending={THREE.AdditiveBlending} />
    </points>
  );
}


function FocusRig({ target }: { target: THREE.Vector3 | null }) {
  const controls = useThree((s) => s.controls) as any;
  const camera = useThree((s) => s.camera);
  useFrame(() => {
    if (!target || !controls) return;
    controls.target.lerp(target, 0.08);
    const dir = camera.position.clone().sub(controls.target).normalize();
    const want = controls.target.clone().add(dir.multiplyScalar(40));
    camera.position.lerp(want, 0.06);
    controls.update();
  });
  return null;
}


const ARMS = 3, K = 1 / Math.tan((20 * Math.PI) / 180), R0 = 40;
const armAngle = (j: number, r: number) =>
  (j * 2 * Math.PI) / ARMS + K * Math.log(Math.max(r, R0) / R0);
const gauss = () => (Math.random() + Math.random() + Math.random() - 1.5) * 2;

const V = 0.9;                       // rotation speed (units/s). Lower = calmer
const omega = (r: number) => V / Math.max(r, 40); // flat rotation curve, solid core

function GalaxyDust() {
  const { geo, rad, ang0 } = useMemo(() => {
    const NB = 4500, ND = 20000, N = NB + ND;
    const p = new Float32Array(N * 3), c = new Float32Array(N * 3);
    const rad = new Float32Array(N), ang0 = new Float32Array(N);
    const tmp = new THREE.Color();
    const warm = new THREE.Color("#ffe3bd"), cool = new THREE.Color("#a9c6ff");

    for (let i = 0; i < NB; i++) { // bulge
      const x = gauss() * 26, y = gauss() * 26, z = gauss() * 16;
      p.set([x, y, z], i * 3);
      rad[i] = Math.hypot(x, y); ang0[i] = Math.atan2(y, x);
      tmp.set("#ffd9a6").lerp(warm, Math.random());
      c.set([tmp.r, tmp.g, tmp.b], i * 3);
    }
    for (let i = NB; i < N; i++) { // disk
      let r: number;
      do { r = -Math.log(1 - Math.random()) * 95; } while (r > 380);
      const onArm = Math.random() < 0.72;
      const a = onArm
        ? armAngle(Math.floor(Math.random() * ARMS), r) + gauss() * Math.min(0.6, 22 / Math.max(r, 30))
        : Math.random() * Math.PI * 2;
      p.set([Math.cos(a) * r, Math.sin(a) * r, gauss() * (2.5 + r * 0.008)], i * 3);
      rad[i] = r; ang0[i] = a;
      tmp.copy(warm).lerp(cool, Math.min(1, r / 260));
      if (onArm && r > 90 && Math.random() < 0.07) tmp.set("#ff7fb0");
      c.set([tmp.r, tmp.g, tmp.b], i * 3);
    }
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.BufferAttribute(p, 3));
    g.setAttribute("color", new THREE.BufferAttribute(c, 3));
    return { geo: g, rad, ang0 };
  }, []);

  useFrame(({ clock }) => {
    const t = clock.getElapsedTime();
    const attr = geo.getAttribute("position") as THREE.BufferAttribute;
    const pos = attr.array as Float32Array;
    for (let i = 0; i < rad.length; i++) {
      const a = ang0[i] - omega(rad[i]) * t; // minus = trailing arms
      pos[i * 3] = Math.cos(a) * rad[i];
      pos[i * 3 + 1] = Math.sin(a) * rad[i];
    }
    attr.needsUpdate = true;
  });

  return (
    <points geometry={geo} frustumCulled={false}>
      <pointsMaterial map={dotTex()} alphaTest={0.01} vertexColors size={1.4} sizeAttenuation
        transparent opacity={0.8} depthWrite={false} blending={THREE.AdditiveBlending} />
    </points>
  );
}


function BlackHole({ glow }: { glow: THREE.Texture }) {
  const ringColor = useMemo(() => new THREE.Color("#ffb066").multiplyScalar(2.5), []);
  return (
    <group>
      <sprite scale={[60, 60, 1]}>
        <spriteMaterial map={glow} color="#ff9a4d" transparent opacity={0.35}
          depthWrite={false} blending={THREE.AdditiveBlending} />
      </sprite>
      <mesh>
        <ringGeometry args={[4.2, 8.5, 96]} />
        <meshBasicMaterial color={ringColor} toneMapped={false} transparent opacity={0.85}
          side={THREE.DoubleSide} depthWrite={false} blending={THREE.AdditiveBlending} />
      </mesh>
      <mesh>
        <sphereGeometry args={[3.6, 32, 32]} />
        <meshBasicMaterial color="#000000" />
      </mesh>
    </group>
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
  s: Star; active: boolean; label: boolean; glow: THREE.Texture; count: number;
  onSelect: (id: string) => void; onHover: (id: string | null) => void;
}) {
  const { s } = p;
  const hex = colorOf(s.type);
  const r = 0.35 + Math.sqrt(p.count) * 0.045;
  const ref = useRef<THREE.Group>(null);
  const grow = useRef(0);
  useFrame(() => {
    grow.current += (1 - grow.current) * 0.1;
    ref.current?.scale.setScalar(grow.current);
  });
  const core = useMemo(
    () => new THREE.Color(hex).multiplyScalar(p.active ? 3 : 2),
    [hex, p.active]
  );
  return (
    <group ref={ref} position={s.pos}>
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
      <Dust n={Math.min(60, 8 + Math.floor(Math.sqrt(p.count)))} r={r} color={hex} />
      {p.label && (
        <HoverLabel name={s.name} position={[0, r + 3, 0]} />
      )}
    </group>
  );
}

const MAX_LINK = 120; // longest link drawn in the faint background layer

function Links({ data, selected, visible }: { data: UniverseData; selected: string | null; visible: Set<string> }) {
  const { all, hi } = useMemo(() => {
    const byId = new Map(data.stars.map((s) => [s.id, s]));
    const a: number[] = [], h: number[] = [];
    for (const l of data.links) {
      const x = byId.get(l.source), y = byId.get(l.target);
      if (!x || !y || !visible.has(x.id) || !visible.has(y.id)) continue;
      const d = Math.hypot(x.pos[0] - y.pos[0], x.pos[1] - y.pos[1], x.pos[2] - y.pos[2]);
      if (d < MAX_LINK) a.push(...x.pos, ...y.pos);                 // faint layer: short links only
      if (selected && (l.source === selected || l.target === selected)) h.push(...x.pos, ...y.pos); // highlight: any length
    }
    const mk = (pts: number[]) => {
      const g = new THREE.BufferGeometry();
      g.setAttribute("position", new THREE.Float32BufferAttribute(pts, 3));
      return g;
    };
    return { all: mk(a), hi: mk(h) };
  }, [data, selected, visible]);

  return (
    <>
      <lineSegments geometry={all}><lineBasicMaterial color="#7f93e6" transparent opacity={0.08} /></lineSegments>
      <lineSegments geometry={hi}><lineBasicMaterial color="#ffffff" transparent opacity={0.8} /></lineSegments>
    </>
  );
}

const R = 280;

function formatGap(h: number | null): string {
  if (h === null) return "n/a";
  if (h < 1) return "<1 h";
  if (h < 48) return `${h.toFixed(1)} h`;
  return `${(h / 24).toFixed(1)} d`;
}

// Zero-filled weekly series from week_range[0] to week_range[1], stepping 7 days (UTC).
function buildWeekly(weekly: Record<string, number>, range: [string, string]): { week: string; n: number }[] {
  const out: { week: string; n: number }[] = [];
  const end = new Date(range[1] + "T00:00:00Z").getTime();
  for (let t = new Date(range[0] + "T00:00:00Z").getTime(); t <= end; t += 7 * 86400000) {
    const key = new Date(t).toISOString().slice(0, 10);
    out.push({ week: key, n: weekly[key] ?? 0 });
  }
  return out;
}

function Sparkline({ values, color }: { values: number[]; color: string }) {
  const w = 248, h = 44, max = Math.max(1, ...values);
  const pts = values
    .map((v, i) => `${(i / Math.max(1, values.length - 1)) * w},${h - 2 - (v / max) * (h - 6)}`)
    .join(" ");
  return (
    <svg viewBox={`0 0 ${w} ${h}`} className="h-11 w-full" preserveAspectRatio="none" role="img" aria-label="Weekly emails">
      <polyline points={pts} fill="none" stroke={color} strokeWidth={1.2} vectorEffect="non-scaling-stroke" />
    </svg>
  );
}

function SemesterBars(p: { values: number[]; labels: string[]; busiest: number; upto: number; color: string }) {
  const w = 248, h = 56, max = Math.max(1, ...p.values), bw = w / p.values.length;
  return (
    <svg viewBox={`0 0 ${w} ${h}`} className="h-14 w-full" role="img" aria-label="Emails per semester">
      {p.values.map((v, i) => {
        const bh = (v / max) * (h - 4);
        return (
          <rect key={i} x={i * bw + 1.5} y={h - bh} width={bw - 3} height={Math.max(bh, v > 0 ? 1.5 : 0)} rx={1.5}
            fill={p.color} opacity={i > p.upto ? 0.18 : i === p.busiest ? 1 : 0.6}>
            <title>{`${p.labels[i]}: ${v}`}</title>
          </rect>
        );
      })}
    </svg>
  );
}

type WrappedStats = {
  totalEmails: number;
  activeStars: number;
  busiestSemester: { label: string; n: number };
  quietestSemester: { label: string; n: number };
  busiestWeek: { week: string; n: number };
  topByType: { type: string; star: Star }[];
  topStars: Star[];
  longestActive: Star;
  fastestReply: Star | null;
  typeShare: { type: string; n: number }[];
};

function computeWrapped(data: UniverseData): WrappedStats {
  const perSem = data.semesters.map((_, i) => data.stars.reduce((a, s) => a + (s.per_semester[i] ?? 0), 0));
  const maxI = perSem.indexOf(Math.max(...perSem));
  // quietest = lowest FULL semester (ignore semesters marked partial)
  const fullIdx = data.semesters.map((s, i) => (s.partial ? -1 : i)).filter((i) => i >= 0);
  const minI = fullIdx.reduce((best, i) => (perSem[i] < perSem[best] ? i : best), fullIdx[0] ?? 0);

  const weekTotals = new Map<string, number>();
  for (const s of data.stars) for (const [w, n] of Object.entries(s.weekly)) weekTotals.set(w, (weekTotals.get(w) ?? 0) + n);
  let bestWeek = { week: data.week_range[0], n: 0 };
  for (const [week, n] of weekTotals) if (n > bestWeek.n) bestWeek = { week, n };

  // personal and third-party senders are not competitors for "top" awards
  const ranked = data.stars.filter((s) => !["personal", "third party"].includes(norm(s.type)));
  const topByType = ["course", "society", "office"]
    .map((t) => ({ type: t, star: ranked.filter((s) => norm(s.type) === t).sort((a, b) => b.total - a.total)[0] }))
    .filter((x): x is { type: string; star: Star } => Boolean(x.star));

  const byType = new Map<string, number>();
  for (const s of data.stars) byType.set(norm(s.type), (byType.get(norm(s.type)) ?? 0) + s.total);

  const replyPool = data.stars.filter((s) => s.reply_gap_hours_median !== null && s.total >= 20);

  return {
    totalEmails: data.stars.reduce((a, s) => a + s.total, 0),
    activeStars: data.stars.length,
    busiestSemester: { label: data.semesters[maxI]?.label ?? "", n: perSem[maxI] ?? 0 },
    quietestSemester: { label: data.semesters[minI]?.label ?? "", n: perSem[minI] ?? 0 },
    busiestWeek: bestWeek,
    topByType,
    topStars: [...ranked].sort((a, b) => b.total - a.total).slice(0, 5),
    longestActive: [...data.stars].sort((a, b) => b.active_weeks - a.active_weeks)[0]!,
    fastestReply: replyPool.sort((a, b) => a.reply_gap_hours_median! - b.reply_gap_hours_median!)[0] ?? null,
    typeShare: [...byType.entries()].map(([type, n]) => ({ type, n })).sort((a, b) => b.n - a.n),
  };
}

function WrappedModal(p: { data: UniverseData; onClose: () => void; onPick: (id: string) => void }) {
  const w = useMemo(() => computeWrapped(p.data), [p.data]);
  const maxTop = Math.max(1, ...w.topStars.map((s) => s.total));
  const totalShare = Math.max(1, w.typeShare.reduce((a, x) => a + x.n, 0));
  const card = "rounded-xl border border-slate-700 bg-slate-800/60 p-4";
  const label = "text-xs uppercase tracking-wide text-slate-400";
  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/70 p-4" onClick={p.onClose} role="dialog" aria-modal="true" aria-label="Wrapped">
      <div className="max-h-[90vh] w-full max-w-3xl overflow-y-auto rounded-2xl border border-slate-600 bg-[#0b1026] p-6 text-[#e8ecff]" onClick={(e) => e.stopPropagation()}>
        <div className="mb-4 flex items-start justify-between">
          <div>
            <h2 className="text-2xl font-bold">Your Wrapped</h2>
            <p className="text-sm text-slate-400">
              {p.data.semesters[0]?.label} to {p.data.semesters[p.data.semesters.length - 1]?.label}
            </p>
          </div>
          <button className="rounded-md border border-slate-600 px-3 py-1 text-sm" onClick={p.onClose}>Close</button>
        </div>

        <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
          <div className={card}><div className={label}>Emails</div><div className="text-3xl font-bold">{w.totalEmails.toLocaleString()}</div></div>
          <div className={card}><div className={label}>Stars</div><div className="text-3xl font-bold">{w.activeStars}</div></div>
          <div className={card}>
            <div className={label}>Busiest week</div>
            <div className="text-xl font-bold">{w.busiestWeek.n} emails</div>
            <div className="text-xs text-slate-400">week of {w.busiestWeek.week}</div>
          </div>
        </div>

        <div className="mt-3 grid grid-cols-1 gap-3 sm:grid-cols-2">
          <div className={card}>
            <div className={label}>Most chaotic semester</div>
            <div className="text-xl font-bold">{w.busiestSemester.label}</div>
            <div className="text-xs text-slate-400">{w.busiestSemester.n.toLocaleString()} emails</div>
          </div>
          <div className={card}>
            <div className={label}>Calmest full semester</div>
            <div className="text-xl font-bold">{w.quietestSemester.label}</div>
            <div className="text-xs text-slate-400">{w.quietestSemester.n.toLocaleString()} emails</div>
          </div>
        </div>

        <div className="mt-3 grid grid-cols-1 gap-3 sm:grid-cols-3">
          {w.topByType.map(({ type, star }) => (
            <button key={type} className={`${card} text-left hover:border-slate-400`} onClick={() => p.onPick(star.id)}>
              <div className={label}>{type === "course" ? "Busiest course" : type === "society" ? "Loudest society" : "Chattiest office"}</div>
              <div className="truncate text-lg font-bold" style={{ color: colorOf(star.type) }}>{star.name}</div>
              <div className="text-xs text-slate-400">{star.total.toLocaleString()} emails</div>
            </button>
          ))}
        </div>

        <div className="mt-3 grid grid-cols-1 gap-3 sm:grid-cols-2">
          <button className={`${card} text-left hover:border-slate-400`} onClick={() => p.onPick(w.longestActive.id)}>
            <div className={label}>Longest-running star</div>
            <div className="truncate text-lg font-bold">{w.longestActive.name}</div>
            <div className="text-xs text-slate-400">active in {w.longestActive.active_weeks} weeks</div>
          </button>
          {w.fastestReply && (
            <button className={`${card} text-left hover:border-slate-400`} onClick={() => p.onPick(w.fastestReply!.id)}>
              <div className={label}>Fastest follow-up (approx.)</div>
              <div className="truncate text-lg font-bold">{w.fastestReply.name}</div>
              <div className="text-xs text-slate-400">{formatGap(w.fastestReply.reply_gap_hours_median)} median gap</div>
            </button>
          )}
        </div>

        <div className={`${card} mt-3`}>
          <div className={`${label} mb-2`}>Top 5 stars</div>
          {w.topStars.map((s) => (
            <button key={s.id} className="mb-1.5 block w-full text-left" onClick={() => p.onPick(s.id)}>
              <div className="flex justify-between text-sm"><span className="truncate">{s.name}</span><span className="text-slate-400">{s.total.toLocaleString()}</span></div>
              <div className="h-1.5 rounded bg-slate-700"><div className="h-1.5 rounded" style={{ width: `${(s.total / maxTop) * 100}%`, background: colorOf(s.type) }} /></div>
            </button>
          ))}
        </div>

        <div className={`${card} mt-3`}>
          <div className={`${label} mb-2`}>Where your email comes from</div>
          <div className="flex h-3 overflow-hidden rounded">
            {w.typeShare.map((x) => <div key={x.type} title={`${x.type}: ${x.n}`} style={{ width: `${(x.n / totalShare) * 100}%`, background: colorOf(x.type) }} />)}
          </div>
          <div className="mt-2 flex flex-wrap gap-x-4 gap-y-1 text-xs text-slate-300">
            {w.typeShare.map((x) => (
              <span key={x.type}><span className="mr-1 inline-block h-2 w-2 rounded-full" style={{ background: colorOf(x.type) }} />{x.type} {Math.round((x.n / totalShare) * 100)}%</span>
            ))}
          </div>
        </div>
      </div>
    </div>
  );
}

export default function Universe({ data: raw }: { data: UniverseData }) {
  const data = useMemo<UniverseData>(() => {
    const n = raw.stars.length;
    const rank = new Map(
      raw.stars
        .map((s, i) => ({ i, r: Math.hypot(s.pos[0], s.pos[1]) }))
        .sort((a, b) => a.r - b.r)
        .map((o, k) => [o.i, k] as [number, number])
    );
    return {
      ...raw,
      stars: raw.stars.map((s, i) => {
        const ang = Math.atan2(s.pos[1], s.pos[0]);
        const r = 40 + R * Math.sqrt((rank.get(i)! + 0.5) / n);
        let best = 0, bestD = Infinity;
        for (let j = 0; j < ARMS; j++) {
          let d = ang - armAngle(j, r);
          d = Math.atan2(Math.sin(d), Math.cos(d)); // wrap to [-π, π]
          if (Math.abs(d) < Math.abs(bestD)) { best = j; bestD = d; }
        }
        const a = armAngle(best, r) + bestD * 0.25; // keep 25% of the layout offset
        return { ...s, pos: [Math.cos(a) * r, Math.sin(a) * r, s.pos[2] * 0.12] as [number, number, number] };
      }),
    };
  }, [raw]);
  const glow = useMemo(() => makeGlow(), []);
  const [selected, setSelected] = useState<string | null>(null);
  const [hover, setHover] = useState<string | null>(null);
  const [hidden, setHidden] = useState<Set<string>>(new Set());
  const [expandedStar, setExpandedStar] = useState<string | null>(null);
  const [expandedSubjectsStar, setExpandedSubjectsStar] = useState<string | null>(null);
  const [resettingRotation, setResettingRotation] = useState(false);
  const [sem, setSem] = useState(raw.semesters.length - 1);
  const [playing, setPlaying] = useState(false);
  const [showWrapped, setShowWrapped] = useState(false);
  const controls = useRef<ComponentRef<typeof OrbitControls>>(null);
  const resetFrame = useRef<number | null>(null);

  const byId = useMemo(() => new Map(data.stars.map((s) => [s.id, s])), [data]);
  const counts = useMemo(
    () => new Map(data.stars.map((s) => [s.id, s.per_semester.slice(0, sem + 1).reduce((a, b) => a + b, 0)])),
    [data, sem]
  );
  const shown = useMemo(
    () => data.stars.filter((s) => (counts.get(s.id) ?? 0) > 0 && !hidden.has(s.type)),
    [data, counts, hidden]
  );
  const visible = useMemo(() => new Set(shown.map((s) => s.id)), [shown]);
  const totalMails = useMemo(() => [...counts.values()].reduce((a, b) => a + b, 0), [counts]);
  const sel = selected && visible.has(selected) ? byId.get(selected) ?? null : null;
  const focus = useMemo(() => (sel ? new THREE.Vector3(...sel.pos) : null), [sel]);
  const detailsExpanded = sel !== null && expandedStar === sel.id;
  const subjectsExpanded = sel !== null && expandedSubjectsStar === sel.id;
  const recentWeeks = sel
    ? Object.entries(sel.weekly).sort(([a], [b]) => a.localeCompare(b)).slice(-12)
    : [];
  const weeklySeries = useMemo(() => (sel ? buildWeekly(sel.weekly, data.week_range) : []), [sel, data.week_range]);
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

  useEffect(() => {
    if (!playing) return;
    const t = setInterval(() => setSem((s) => {
      if (s >= data.semesters.length - 1) { setPlaying(false); return s; }
      return s + 1;
    }), 1200);
    return () => clearInterval(t);
  }, [playing, data.semesters.length]);

  useEffect(() => {
    if (!showWrapped) return;
    const onKey = (e: KeyboardEvent) => { if (e.key === "Escape") setShowWrapped(false); };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [showWrapped]);

  const resetRotation = () => {
    const control = controls.current;
    if (!control) return;

    if (resetFrame.current !== null) cancelAnimationFrame(resetFrame.current);
    setResettingRotation(true);

    const targetPosition = focus?.clone() ?? new THREE.Vector3(0, 0, 0);
    const distance = focus ? 40 : control.getDistance();
    const startPosition = control.object.position.clone();
    const startTarget = control.target.clone();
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
        <BlackHole glow={glow} />
        <FocusRig target={resettingRotation ? null : focus} />
        <Links data={data} selected={selected} visible={visible} />
        {shown.map((s) => (
          <StarNode key={s.id} s={s} glow={glow} count={counts.get(s.id)!}
            active={s.id === selected || s.id === hover}
            label={s.id === hover}
            onSelect={setSelected} onHover={setHover} />
        ))}
        <OrbitControls
          ref={controls}
          makeDefault
          enableDamping
          dampingFactor={0.08}
          zoomToCursor
          screenSpacePanning
          minDistance={5}
          maxDistance={900}
          zoomSpeed={1.2}
          autoRotate={!selected}
          autoRotateSpeed={0.25}
        />
        <EffectComposer>
          <Bloom intensity={0.8} luminanceThreshold={0.3} mipmapBlur />
        </EffectComposer>
      </Canvas>

      <div className="pointer-events-none absolute left-4 top-3">
        <h1 className="text-xl font-bold">My UniVerse</h1>
        <p className="text-sm text-slate-400">
          {data.semesters[sem].label}{data.semesters[sem].partial ? " (partial)" : ""} · {totalMails.toLocaleString()} emails · {shown.length} stars lit
        </p>
      </div>

      <button
        type="button"
        onClick={resetRotation}
        className="absolute left-4 top-20 rounded-full border border-slate-600 bg-slate-900/80 px-3 py-1 text-xs text-slate-200 hover:bg-slate-800"
      >
        Reset rotation
      </button>
      <button
        type="button"
        onClick={() => setShowWrapped(true)}
        className="absolute left-36 top-20 rounded-full border border-slate-600 bg-slate-900/80 px-3 py-1 text-xs text-slate-200 hover:bg-slate-800"
      >
        Wrapped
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

      <div className="absolute left-1/2 top-4 flex w-[min(640px,90vw)] -translate-x-1/2 items-center gap-3 rounded-xl border border-slate-700 bg-slate-900/85 px-4 py-2">
        <button
          className="rounded-md border border-slate-600 px-3 py-1 text-sm"
          onClick={() => {
            if (sem >= data.semesters.length - 1) setSem(0);
            setPlaying((p) => !p);
          }}
        >
          {playing ? "Pause" : "Play"}
        </button>
        <input
          type="range" min={0} max={data.semesters.length - 1} value={sem}
          onChange={(e) => { setPlaying(false); setSem(+e.target.value); }}
          className="flex-1"
        />
        <span className="w-28 text-right text-sm">{data.semesters[sem].label}</span>
      </div>

      {sel && (
        <aside className="absolute right-4 top-4 w-80 max-h-[calc(100vh-2rem)] overflow-y-auto rounded-xl border border-slate-700 bg-slate-900/90 p-4 text-sm">
          <div className="flex items-start justify-between gap-3">
            <div className="min-w-0">
              <h2 className="truncate text-base font-semibold" style={{ color: colorOf(sel.type) }}>{sel.name}</h2>
              <span className="mt-1 inline-block rounded-full border border-slate-700 px-2 py-0.5 text-xs text-slate-300">
                {sel.type}
              </span>
            </div>
            <button
              type="button"
              aria-label="Close star profile"
              onClick={() => setSelected(null)}
              className="shrink-0 rounded px-2 text-lg leading-none text-slate-400 hover:bg-slate-800 hover:text-white"
            >
              ×
            </button>
          </div>

          <div className="mt-4 grid grid-cols-2 gap-2">
            <div className="rounded-lg border border-slate-700/80 p-2">
              <p className="text-xs text-slate-500">Emails</p>
              <p className="mt-1 font-semibold">{sel.total.toLocaleString()}</p>
            </div>
            <div className="rounded-lg border border-slate-700/80 p-2">
              <p className="text-xs text-slate-500">Active weeks</p>
              <p className="mt-1 font-semibold">{sel.active_weeks}</p>
            </div>
            <div className="rounded-lg border border-slate-700/80 p-2">
              <p className="text-xs text-slate-500">Senders</p>
              <p className="mt-1 font-semibold">{sel.sender_count}</p>
            </div>
            <div className="rounded-lg border border-slate-700/80 p-2">
              <p className="text-xs text-slate-500">Reply time <span className="text-slate-600">approx.</span></p>
              <p className="mt-1 font-semibold">{formatGap(sel.reply_gap_hours_median)}</p>
            </div>
          </div>
          <p className="mt-2 text-xs text-slate-500">{sel.first_seen} → {sel.last_seen}</p>

          <section className="mt-4 border-t border-slate-700 pt-3">
            <h3 className="text-xs font-semibold uppercase tracking-wide text-slate-400">Per semester</h3>
            <div className="mt-2">
              <SemesterBars
                values={sel.per_semester}
                labels={data.semesters.map((s) => s.label)}
                busiest={sel.busiest_semester}
                upto={sem}
                color={colorOf(sel.type)}
              />
            </div>
            <p className="text-xs text-slate-500">
              Busiest: {data.semesters[sel.busiest_semester]?.label} ({sel.per_semester[sel.busiest_semester]})
            </p>
          </section>

          <section className="mt-4 border-t border-slate-700 pt-3">
            <h3 className="text-xs font-semibold uppercase tracking-wide text-slate-400">Weekly activity</h3>
            <div className="mt-2">
              <Sparkline values={weeklySeries.map((x) => x.n)} color={colorOf(sel.type)} />
            </div>
            <div className="flex justify-between text-xs text-slate-500">
              <span>{weeklySeries[0]?.week}</span>
              <span>{weeklySeries[weeklySeries.length - 1]?.week}</span>
            </div>
          </section>

          {sel.names_used.length > 0 && (
            <section className="mt-4 border-t border-slate-700 pt-3">
              <h3 className="text-xs font-semibold uppercase tracking-wide text-slate-400">Names used</h3>
              <div className="mt-2 flex flex-wrap gap-1.5">
                {(detailsExpanded ? sel.names_used : sel.names_used.slice(0, 4)).map((name) => (
                  <span key={name} className="max-w-full truncate rounded-full bg-slate-800 px-2 py-1 text-xs text-slate-300">
                    {name}
                  </span>
                ))}
                {sel.names_used.length > 4 && (
                  <button
                    type="button"
                    aria-expanded={detailsExpanded}
                    onClick={() => setExpandedStar(detailsExpanded ? null : sel.id)}
                    className="rounded-full px-2 py-1 text-xs text-slate-300 hover:bg-slate-800"
                  >
                    {detailsExpanded ? "Show less" : `+${sel.names_used.length - 4} more`}
                  </button>
                )}
              </div>
            </section>
          )}

          {sel.top_subjects.length > 0 && (
            <section className="mt-4 border-t border-slate-700 pt-3">
              <div className="flex items-center justify-between gap-2">
                <h3 className="text-xs font-semibold uppercase tracking-wide text-slate-400">Top subjects</h3>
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
              <ul className="mt-2 space-y-1">
                {(subjectsExpanded ? sel.top_subjects : sel.top_subjects.slice(0, 3)).map((x) => (
                  <li key={x.subject} className="flex min-w-0 items-center gap-1 text-slate-300">
                    <span className="truncate">{x.subject}</span>
                    <span className="shrink-0 text-slate-500">· {x.count}</span>
                  </li>
                ))}
              </ul>
            </section>
          )}

          {related.length > 0 && (
            <section className="mt-4 border-t border-slate-700 pt-3">
              <h3 className="text-xs font-semibold uppercase tracking-wide text-slate-400">Related stars</h3>
              <ul className="mt-2 space-y-1">
                {related.map((r) => (
                  <li key={r.id}>
                    <button
                      type="button"
                      onClick={() => setSelected(r.id)}
                      className="flex w-full items-center gap-2 rounded px-2 py-1 text-left text-slate-300 hover:bg-slate-800 hover:text-white"
                    >
                      <span className="h-2 w-2 shrink-0 rounded-full" style={{ background: colorOf(r.type) }} />
                      <span className="truncate">{r.name}</span>
                    </button>
                  </li>
                ))}
              </ul>
            </section>
          )}

          <section className="mt-4 border-t border-slate-700 pt-3">
            <h3 className="text-xs font-semibold uppercase tracking-wide text-slate-400">Insights (coming soon)</h3>
            <div className="mt-2 space-y-1.5">
              {["Unusual weeks", "Next contact window", "Usually follows"].map((label) => (
                <div key={label} className="flex items-center justify-between gap-2 rounded border border-slate-700/80 px-2 py-1.5">
                  <span>{label}</span>
                  <span className="text-xs text-slate-500">Not computed yet</span>
                </div>
              ))}
            </div>
            <p className="mt-2 text-xs text-slate-500">
              Predictions will show confidence and supporting emails.
            </p>
          </section>
        </aside>
      )}
      {showWrapped && (
        <WrappedModal
          data={data}
          onClose={() => setShowWrapped(false)}
          onPick={(id) => {
            // picking a star from the recap: jump the timeline to the latest semester so the star is visible, select it, and close
            setSem(data.semesters.length - 1);
            setPlaying(false);
            setSelected(id);
            setShowWrapped(false);
          }}
        />
      )}
    </div>
  );
}