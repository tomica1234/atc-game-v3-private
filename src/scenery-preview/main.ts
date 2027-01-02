import * as T from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { Surface } from '../tower/geometry';
import { loadLocalAirport, localSceneryDirectory, type LocalAirport } from '../tower/local-scenery';
import { runways as itamiRunways, type Runway as GameRunway } from '../content/airports/rjoo';
import { kixApronPads, kixRunways } from '../content/airports/kansai';
import { fukApronPads, fukRunways } from '../content/airports/fukuoka';
import type { XY } from '../content/airports/types';
import './preview.css';

interface Viewpoint {
  name: string;
  center: XY;
  span: number;
  from: XY;
}

const airports: Record<
  LocalAirport,
  { name: string; label: string; game?: { id: string; path: string }; views: Viewpoint[] }
> = {
  rjtt: {
    name: '羽田空港',
    label: '羽田',
    views: [
      { name: '第1ターミナル', center: [-1218, 290], span: 740, from: [-0.79, 0.5] },
      { name: '第2ターミナル', center: [-650, 225], span: 720, from: [0.81, -0.4] },
      { name: '第3ターミナル', center: [-2440, 861], span: 620, from: [0.69, -0.65] },
    ],
  },
  roah: {
    name: '那覇空港',
    label: '那覇',
    views: [{ name: '旅客ターミナル', center: [1735, -1928], span: 650, from: [-0.91, 0.28] }],
  },
  rjbb: {
    name: '関西国際空港',
    label: '関空',
    game: { id: 'KIX', path: 'kix' },
    views: [
      { name: '第1ターミナル', center: [3190, 1695], span: 990, from: [0.38, 0.9] },
      { name: '第2ターミナル', center: [2503, 686], span: 340, from: [0.31, 0.85] },
    ],
  },
  rjoo: {
    name: '大阪国際空港',
    label: '伊丹',
    game: { id: 'ITM', path: 'itm' },
    views: [{ name: '旅客ターミナル', center: [2135, 720], span: 535, from: [-0.31, -0.88] }],
  },
  rjff: {
    name: '福岡空港',
    label: '福岡',
    game: { id: 'FUK', path: 'fuk' },
    views: [
      { name: '国内線ターミナル', center: [2695, 625], span: 560, from: [-0.27, -0.93] },
      { name: '国際線ターミナル', center: [1650, -354], span: 380, from: [0.28, 0.94] },
    ],
  },
};

interface Runway {
  center: XY;
  length: number;
  width: number;
  heading: number;
  names: [string, string];
}

interface Layout {
  land: XY[][];
  aprons: XY[][];
  runways: Runway[];
  taxiways: [XY, XY, number, boolean][];
  stands?: XY[][];
  roads?: [number, XY[]][];
}

async function json<T>(url: string): Promise<T> {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`HTTP ${response.status} ${url}`);
  return (await response.json()) as T;
}

async function gameLayout(path: string): Promise<Layout> {
  const data = await json<{
    islands?: XY[][];
    apron: XY[][];
    taxi: [string, XY[]][];
    parking: [string, XY[]][];
    roads?: [number, XY[]][];
  }>(`${import.meta.env.BASE_URL}${path}/airport.json`);
  const catalog = path === 'kix' ? kixRunways : path === 'fuk' ? fukRunways : itamiRunways;
  const names = path === 'kix' ? ['06L', '06R'] : path === 'fuk' ? ['34L', '34R'] : ['32L', '32R'];
  const runway = (config: GameRunway, name: string): Runway => ({
    center: [config.start + config.length / 2, config.z],
    length: config.length,
    width: config.width,
    heading: 90,
    names: [name, config.endName],
  });
  return {
    land: data.islands ?? [],
    aprons: [
      ...data.apron,
      ...(path === 'kix' ? kixApronPads : path === 'fuk' ? fukApronPads : []),
    ],
    runways: [runway(catalog['32L'], names[0]!), runway(catalog['32R'], names[1]!)],
    taxiways: data.taxi.flatMap(([, points]) =>
      points.slice(1).map((point, i) => [points[i]!, point, 21, true]),
    ),
    stands: data.parking.map(([, path]) => path),
    ...(data.roads ? { roads: data.roads } : {}),
  };
}

function pavement(scene: T.Scene, layout: Layout): void {
  const land = new Surface();
  const aprons = new Surface();
  const taxi = new Surface();
  const taxiLines = new Surface();
  const runway = new Surface();
  const lines = new Surface();
  const roads = new Surface();
  for (const polygon of layout.land) land.polygon(polygon, -0.6);
  for (const polygon of layout.aprons) aprons.polygon(polygon, -0.48);
  for (const [a, b, width, marked] of layout.taxiways) {
    if (Math.hypot(a[0] - b[0], a[1] - b[1]) > 500) continue;
    taxi.ribbon([a, b], width, -0.35);
    if (marked) taxiLines.ribbon([a, b], 0.36, -0.3);
  }
  for (const path of layout.stands ?? []) taxiLines.ribbon(path, 0.23, -0.29);
  for (const [width, path] of layout.roads ?? []) roads.ribbon(path, width, -0.4);
  for (const r of layout.runways) {
    const h = T.MathUtils.degToRad(r.heading);
    const [x, z] = r.center;
    const dx = Math.sin(h);
    const dz = -Math.cos(h);
    const at = (along: number, across = 0): XY => [
      x + dx * along - dz * across,
      z + dz * along + dx * across,
    ];
    const half = r.length / 2;
    runway.ribbon([at(-half), at(half)], r.width, -0.26);
    for (const side of [-1, 1]) {
      const edge = side * (r.width / 2 - 1.5);
      lines.ribbon([at(-half + 4, edge), at(half - 4, edge)], 0.9, -0.2);
      for (let k = -4; k <= 4; k++) {
        if (!k) continue;
        const offset = (k * r.width) / 12;
        lines.ribbon([at(side * (half - 8), offset), at(side * (half - 34), offset)], 1.6, -0.2);
      }
    }
    for (let d = -half + 58; d < half - 70; d += 64) {
      lines.ribbon([at(d), at(d + 29)], 1.1, -0.2);
    }
  }
  const surface = (layer: Surface, color: string): void => {
    layer.place(scene, new T.MeshStandardMaterial({ color, roughness: 0.93, side: T.DoubleSide }));
  };
  surface(land, '#54634f');
  surface(aprons, '#838b89');
  surface(roads, '#60666b');
  surface(taxi, '#596868');
  surface(taxiLines, '#c79845');
  surface(runway, '#303b42');
  surface(lines, '#e6e9df');
}

async function main(): Promise<void> {
  const root = document.querySelector<HTMLElement>('#scenery-preview')!;
  const params = new URLSearchParams(location.search);
  const embedded = params.get('embed') === '1';
  const query = params.get('airport')?.toLowerCase();
  const code = query && Object.hasOwn(airports, query) ? (query as LocalAirport) : 'rjtt';
  const airport = airports[code];
  const base = import.meta.env.BASE_URL;
  document.title = `${airport.name} 3Dビュー | SKYPORT`;
  document.documentElement.dataset.airport = code;
  root.innerHTML = `<header>
    ${embedded ? '' : `<a class="brand" href="${base}aircraft-preview/?view=airport&amp;airport=${code}">SKYPORT</a>`}
    <nav aria-label="空港選択">${Object.entries(airports)
      .map(
        ([id, item]) =>
          `<a href="?airport=${id}${embedded ? '&amp;embed=1' : ''}"${id === code ? ' aria-current="page"' : ''}>${item.label} <span>${id.toUpperCase()}</span></a>`,
      )
      .join('')}</nav>
    </header>
    <section class="view" aria-label="${airport.name}の3Dモデル">
      <div class="details">
        <h1>${airport.name}</h1>
        <p id="runways"></p>
        <p class="detail-note"><a href="${localSceneryDirectory}SOURCES.md" target="_blank" rel="noreferrer">SKYPORT 自作モデル・出典 ↗</a></p>
        <p class="detail-note">地図データ © <a href="https://www.openstreetmap.org/copyright" target="_blank" rel="noreferrer">OpenStreetMap contributors</a></p>
      </div>
      <p class="status" role="status">3Dモデルを読み込み中…</p>
      <div class="controls" hidden>
        ${airport.game ? `<a href="${base}?airport=${airport.game.id}" target="_top">管制ゲームを開く</a>` : ''}
        <select id="viewpoint" aria-label="ターミナル"><option value="" disabled>ターミナルを選択</option>${airport.views.map((view, i) => `<option value="${i}">${view.name}</option>`).join('')}</select>
        <button type="button" id="overview">空港全体</button>
        <button type="button" id="top-view">真上から</button>
      </div>
    </section>
    <footer>ドラッグで回転 · 右ドラッグで移動 · スクロールでズーム</footer>`;
  const status = root.querySelector<HTMLElement>('.status')!;
  const view = root.querySelector<HTMLElement>('.view')!;
  const toolbar = root.querySelector<HTMLElement>('.controls')!;
  const layoutPromise = airport.game
    ? gameLayout(airport.game.path)
    : json<Layout>(`${localSceneryDirectory}${code}.json`);
  const [model, layout] = await Promise.all([loadLocalAirport(code), layoutPromise]);
  if (!model) throw new Error('空港モデルが見つかりません');

  const renderer = new T.WebGLRenderer({ antialias: true, logarithmicDepthBuffer: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 1.6));
  renderer.toneMapping = T.ACESFilmicToneMapping;
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = T.PCFShadowMap;
  renderer.shadowMap.autoUpdate = false;
  renderer.domElement.setAttribute('aria-label', `${airport.name}の3D表示`);
  view.prepend(renderer.domElement);

  const scene = new T.Scene();
  scene.background = new T.Color('#9cbdd0');
  scene.fog = new T.FogExp2('#9cbdd0', 0.000041);
  const sun = new T.DirectionalLight('#fff4dc', 2.45);
  sun.castShadow = true;
  sun.shadow.mapSize.set(2048, 2048);
  sun.shadow.normalBias = 0.24;
  sun.shadow.camera.near = 1;
  sun.shadow.camera.far = 8000;
  scene.add(model, sun, sun.target, new T.HemisphereLight('#e3f3ff', '#888076', 1.62));
  const coastal = code !== 'rjoo' && code !== 'rjff';
  const floor = new T.Mesh(
    new T.PlaneGeometry(120000, 120000, 64, 64),
    new T.MeshStandardMaterial({ color: coastal ? '#476d83' : '#607056', roughness: 0.92 }),
  );
  floor.rotation.x = -Math.PI / 2;
  floor.position.y = coastal ? -12 : -1.2;
  floor.receiveShadow = !coastal;
  scene.add(floor);
  pavement(scene, layout);
  root.querySelector<HTMLElement>('#runways')!.textContent = layout.runways
    .map((runway) => runway.names.join('/'))
    .join('  ·  ');

  const framing = new T.Box3().setFromObject(model);
  for (const r of layout.runways) {
    const h = T.MathUtils.degToRad(r.heading);
    for (const side of [-1, 1]) {
      framing.expandByPoint(
        new T.Vector3(
          r.center[0] + (side * Math.sin(h) * r.length) / 2,
          0,
          r.center[1] - (side * Math.cos(h) * r.length) / 2,
        ),
      );
    }
  }
  framing.expandByScalar(130);
  const center = framing.getCenter(new T.Vector3());
  center.y = 5;
  const size = framing.getSize(new T.Vector3());
  const distance = Math.max(size.x, size.z);
  const camera = new T.PerspectiveCamera(45, 1, 2, 90000);
  const controls = new OrbitControls(camera, renderer.domElement);
  controls.maxPolarAngle = 1.55;
  controls.minDistance = 35;
  controls.maxDistance = distance * 5;
  const render = (): void => renderer.render(scene, camera);
  controls.addEventListener('change', render);
  const reset = (top = false, focus?: Viewpoint): void => {
    const origin = focus ? new T.Vector3(focus.center[0], 7, focus.center[1]) : center;
    const span = focus?.span ?? distance;
    const from = focus?.from ?? [0.62, 0.78];
    const offset = top ? new T.Vector3(0, 1.36, 0.0001) : new T.Vector3(from[0], 0.56, from[1]);
    camera.position.copy(origin).addScaledVector(offset, span / Math.min(camera.aspect, 1));
    controls.target.copy(origin);
    sun.target.position.copy(origin);
    sun.position.copy(origin).add(new T.Vector3(-1200, 1900, 840));
    const bounds = Math.min(1800, Math.max(330, span * 1.05));
    Object.assign(sun.shadow.camera, {
      left: -bounds,
      right: bounds,
      bottom: -bounds,
      top: bounds,
    });
    sun.shadow.camera.updateProjectionMatrix();
    renderer.shadowMap.needsUpdate = true;
    controls.update();
    render();
  };
  const resize = (): void => {
    const { clientWidth, clientHeight } = view;
    if (!clientWidth || !clientHeight) return;
    renderer.setSize(clientWidth, clientHeight);
    camera.aspect = clientWidth / clientHeight;
    camera.updateProjectionMatrix();
    render();
  };
  const observer = new ResizeObserver(resize);
  observer.observe(view);
  const viewpoints = root.querySelector<HTMLSelectElement>('#viewpoint')!;
  viewpoints.addEventListener('change', () =>
    reset(false, airport.views[Number(viewpoints.value)]),
  );
  root.querySelector('#overview')?.addEventListener('click', () => {
    viewpoints.value = '';
    reset();
  });
  root.querySelector('#top-view')?.addEventListener('click', () => {
    viewpoints.value = '';
    reset(true);
  });
  viewpoints.value = '0';
  resize();
  reset(false, airport.views[0]);
  status.hidden = true;
  toolbar.hidden = false;
}

void main().catch((error: unknown) => {
  const status = document.querySelector<HTMLElement>('.status');
  if (status) status.textContent = '3Dビューを開けませんでした。';
  console.error(error);
});
