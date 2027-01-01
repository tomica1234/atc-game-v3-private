import * as T from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { Surface } from '../tower/geometry';
import { loadLocalAirport, localSceneryDirectory, type LocalAirport } from '../tower/local-scenery';
import type { XY } from '../content/airports/types';
import './preview.css';

const airports: Record<
  LocalAirport,
  { name: string; label: string; author: string; source: string; game?: string }
> = {
  rjtt: {
    name: '羽田空港',
    label: '羽田',
    author: 'karuchie · Haneda Fix 1.4.6',
    source:
      'https://flightsim.to/addon/12425/rjtt-tokyo-international-airport-revised-based-on-the-new-new-aerodrome-chart',
  },
  roah: {
    name: '那覇空港',
    label: '那覇',
    author: 'KAZE / Kuro',
    source: 'https://flightsim.to/addon/5768/naha-bouhatei/',
  },
  rjbb: {
    name: '関西国際空港',
    label: '関空',
    author: 'nsajid',
    source: 'https://flightsim.to/addon/55970/rjbb-kansai-international-airport',
    game: '?airport=KIX',
  },
  rjoo: {
    name: '大阪国際空港',
    label: '伊丹',
    author: 'KADO',
    source: 'https://flightsim.to/addon/51064/osaka-intl-airport-japan',
    game: '?airport=ITM',
  },
  rjff: {
    name: '福岡空港',
    label: '福岡',
    author: 'Homohageki',
    source: 'https://flightsim.to/addon/15388/rjff-fukuoka-airport-domestic-terminal',
    game: '?airport=FUK',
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
}

function pavement(scene: T.Scene, layout: Layout): void {
  const land = new Surface();
  const aprons = new Surface();
  const taxi = new Surface();
  const taxiLines = new Surface();
  const runway = new Surface();
  const lines = new Surface();
  for (const polygon of layout.land) land.polygon(polygon, -0.6);
  for (const polygon of layout.aprons) aprons.polygon(polygon, -0.48);
  for (const [a, b, width, marked] of layout.taxiways) {
    if (Math.hypot(a[0] - b[0], a[1] - b[1]) > 500) continue;
    taxi.ribbon([a, b], width, -0.35);
    if (marked) taxiLines.ribbon([a, b], 0.36, -0.3);
  }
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
    layer.place(
      scene,
      new T.MeshStandardMaterial({ color, roughness: 0.93, side: T.DoubleSide }),
      false,
    );
  };
  surface(land, '#54634f');
  surface(aprons, '#838b89');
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
        <a class="credit" href="${airport.source}" target="_blank" rel="noreferrer">${airport.author} ↗</a>
        ${code === 'rjtt' || code === 'rjff' ? '<p class="detail-note">建物データ <a href="https://www.mlit.go.jp/plateau/" target="_blank" rel="noreferrer">国土交通省 Project PLATEAU</a>（加工）</p>' : ''}
        ${code === 'rjbb' ? '' : `<p class="detail-note">${code === 'rjtt' ? '海岸線' : '建物外形'} © <a href="https://www.openstreetmap.org/copyright" target="_blank" rel="noreferrer">OpenStreetMap contributors</a></p>`}
      </div>
      <p class="status" role="status">3Dモデルを読み込み中…</p>
      <div class="controls" hidden>
        ${airport.game ? `<a href="${base}${airport.game}" target="_top">管制ゲームを開く</a>` : ''}
        <button type="button" id="overview">初期視点</button>
        <button type="button" id="top-view">真上から</button>
      </div>
    </section>
    <footer>ドラッグで回転 · 右ドラッグで移動 · スクロールでズーム</footer>`;
  const status = root.querySelector<HTMLElement>('.status')!;
  const view = root.querySelector<HTMLElement>('.view')!;
  const toolbar = root.querySelector<HTMLElement>('.controls')!;
  const layoutPromise =
    code === 'rjtt' || code === 'roah'
      ? fetch(`${localSceneryDirectory}${code}.json`).then(async (response) => {
          if (!response.ok) throw new Error(`HTTP ${response.status}`);
          return (await response.json()) as Layout;
        })
      : undefined;
  const [model, layout] = await Promise.all([loadLocalAirport(code), layoutPromise]);
  if (!model) throw new Error('空港モデルが見つかりません');

  const renderer = new T.WebGLRenderer({ antialias: true, logarithmicDepthBuffer: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 1.6));
  renderer.toneMapping = T.ACESFilmicToneMapping;
  renderer.domElement.setAttribute('aria-label', `${airport.name}の3D表示`);
  view.prepend(renderer.domElement);

  const scene = new T.Scene();
  scene.background = new T.Color('#9cbdd0');
  scene.fog = new T.FogExp2('#9cbdd0', 0.000041);
  const sun = new T.DirectionalLight('#fff4dc', 2.6);
  sun.position.set(-3500, 4900, 2100);
  scene.add(model, sun, new T.HemisphereLight('#e3f3ff', '#888076', 1.8));
  const floor = new T.Mesh(
    new T.PlaneGeometry(120000, 120000),
    new T.MeshStandardMaterial({ color: layout ? '#476d83' : '#5a6665', roughness: 0.92 }),
  );
  floor.rotation.x = -Math.PI / 2;
  floor.position.y = layout ? -12 : -0.8;
  scene.add(floor);
  if (layout) {
    pavement(scene, layout);
    root.querySelector<HTMLElement>('#runways')!.textContent = layout.runways
      .map((runway) => runway.names.join('/'))
      .join('  ·  ');
  }

  const framing = new T.Box3().setFromObject(model);
  if (layout) {
    framing.makeEmpty();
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
    framing.expandByScalar(code === 'roah' ? 330 : 470);
  } else if (code === 'rjoo') {
    // The detached Shinkansen model extends well beyond the terminal area.
    framing.set(new T.Vector3(1570, 0, 515), new T.Vector3(2960, 80, 1110));
  }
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
  const reset = (top = false): void => {
    const offset = top ? new T.Vector3(0, 1.36, 0.0001) : new T.Vector3(0.62, 0.75, 0.78);
    camera.position.copy(center).addScaledVector(offset, distance / Math.min(camera.aspect, 1));
    controls.target.copy(center);
    controls.update();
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
  root.querySelector('#overview')?.addEventListener('click', () => reset());
  root.querySelector('#top-view')?.addEventListener('click', () => reset(true));
  resize();
  reset();
  status.hidden = true;
  toolbar.hidden = false;
}

void main().catch((error: unknown) => {
  const status = document.querySelector<HTMLElement>('.status');
  if (status) status.textContent = '3Dビューを開けませんでした。';
  console.error(error);
});
