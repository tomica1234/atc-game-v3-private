import * as T from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { MeshoptDecoder } from 'three/addons/libs/meshopt_decoder.module.js';

export type LocalAirport = 'rjoo' | 'rjbb' | 'rjff' | 'rjtt' | 'roah';
export const localSceneryDirectory = `${import.meta.env.BASE_URL}local-scenery/`;

/** Local development assets are exported in each airport's world coordinates. */
export async function loadLocalAirport(
  code: LocalAirport,
  signal?: AbortSignal,
): Promise<T.Group | undefined> {
  try {
    const response = await fetch(`${localSceneryDirectory}${code}.glb`, {
      cache: 'no-store',
      ...(signal ? { signal } : {}),
    });
    if (response.status === 404 || response.headers.get('content-type')?.startsWith('text/html')) {
      return undefined;
    }
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    const { scene } = await new GLTFLoader()
      .setMeshoptDecoder(MeshoptDecoder)
      .parseAsync(await response.arrayBuffer(), localSceneryDirectory);
    if (new T.Box3().setFromObject(scene).isEmpty()) throw new Error('No scenery geometry');
    scene.name = `${code.toUpperCase()} local scenery`;
    scene.traverse((node) => {
      if (node instanceof T.Mesh) {
        node.castShadow = true;
        node.receiveShadow = true;
      }
    });
    return scene;
  } catch (error) {
    if (!signal?.aborted) console.warn(`${code.toUpperCase()} local scenery`, error);
    return undefined;
  }
}

export function disposeLocalAirport(group: T.Object3D): void {
  const geometries = new Set<T.BufferGeometry>();
  const materials = new Set<T.Material>();
  const textures = new Set<T.Texture>();
  group.traverse((node) => {
    if (!(node instanceof T.Mesh)) return;
    const mesh = node as T.Mesh<T.BufferGeometry, T.Material | T.Material[]>;
    geometries.add(mesh.geometry);
    for (const material of Array.isArray(mesh.material) ? mesh.material : [mesh.material]) {
      materials.add(material);
      for (const value of Object.values(material)) {
        if (value instanceof T.Texture) textures.add(value);
      }
    }
  });
  for (const texture of textures) {
    texture.dispose();
    if (typeof ImageBitmap !== 'undefined' && texture.image instanceof ImageBitmap) {
      texture.image.close();
    }
  }
  for (const material of materials) material.dispose();
  for (const geometry of geometries) geometry.dispose();
  group.removeFromParent();
}
