// The scene, shared by main.ts (perry) and chrome.html (the browser, for comparison).
export function buildScene(THREE, W, H) {
  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(50, W / H, 0.1, 100);
  camera.position.set(3, 3, 5);
  camera.lookAt(0, 0.5, 0);

  scene.add(new THREE.AmbientLight(0xffffff, 0.3));
  const sun = new THREE.DirectionalLight(0xffffff, 2.5);
  sun.position.set(4, 6, 3);
  sun.castShadow = true;
  sun.shadow.mapSize.set(512, 512);
  scene.add(sun);

  const box = new THREE.Mesh(new THREE.BoxGeometry(1, 1, 1), new THREE.MeshStandardMaterial({ color: 0xcc3322, roughness: 0.5 }));
  box.position.set(0, 0.5, 0);
  box.castShadow = true;
  scene.add(box);

  const ground = new THREE.Mesh(new THREE.PlaneGeometry(8, 8), new THREE.MeshStandardMaterial({ color: 0x88aa66 }));
  ground.rotation.x = -Math.PI / 2;
  ground.receiveShadow = true;
  scene.add(ground);

  const N = 8;
  const tex = new Uint8Array(N * N * 4);
  for (let y = 0; y < N; y++) for (let x = 0; x < N; x++) {
    const on = (x + y) % 2 === 0, i = (y * N + x) * 4;
    tex[i] = on ? 255 : 30; tex[i + 1] = on ? 220 : 30; tex[i + 2] = on ? 40 : 120; tex[i + 3] = 255;
  }
  const checker = new THREE.DataTexture(tex, N, N);
  checker.needsUpdate = true;
  checker.colorSpace = THREE.SRGBColorSpace;
  const ball = new THREE.Mesh(new THREE.SphereGeometry(0.5, 24, 16), new THREE.MeshLambertMaterial({ map: checker }));
  ball.position.set(-1.6, 0.5, 0.8);
  ball.castShadow = true;
  scene.add(ball);

  const pts = new Float32Array(3 * 40);
  for (let i = 0; i < 40; i++) { pts[i * 3] = -3 + (i % 10) * 0.6; pts[i * 3 + 1] = 2 + Math.floor(i / 10) * 0.3; pts[i * 3 + 2] = -2; }
  const pg = new THREE.BufferGeometry();
  pg.setAttribute("position", new THREE.BufferAttribute(pts, 3));
  scene.add(new THREE.Points(pg, new THREE.PointsMaterial({ color: 0xffffff, size: 6, sizeAttenuation: false })));

  return { scene, camera };
}

export function setupRenderer(THREE, renderer) {
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFSoftShadowMap;
  renderer.setClearColor(0x203040, 1);
}
