// What Ashen Bell's renderer does, small: the scene into a HalfFloat target with a depth
// texture, a mipmapped mirror target read with textureLod, PMREM from a half-float equirect,
// onBeforeCompile, a custom RGBA-packed depth material for shadows, ShaderMaterial points and
// lines, then a post pass that reads colour and depth and writes the screen.
export async function buildTargets(THREE, renderer, W, H) {
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFSoftShadowMap;
  renderer.toneMapping = THREE.NoToneMapping;

  // Environment: a half-float equirect (sky gradient, a warm sun spot) through PMREM.
  const EW = 64, EH = 32;
  const env = new Uint16Array(EW * EH * 4);
  for (let y = 0; y < EH; y++) for (let x = 0; x < EW; x++) {
    const t = y / (EH - 1), i = (y * EW + x) * 4;
    const sun = Math.abs(x - 16) < 3 && Math.abs(y - 10) < 3 ? 6 : 0;
    env[i] = THREE.DataUtils.toHalfFloat(0.2 + 0.6 * t + sun);
    env[i + 1] = THREE.DataUtils.toHalfFloat(0.3 + 0.5 * t + sun * 0.8);
    env[i + 2] = THREE.DataUtils.toHalfFloat(0.6 + 0.3 * t + sun * 0.5);
    env[i + 3] = THREE.DataUtils.toHalfFloat(1);
  }
  const equirect = new THREE.DataTexture(env, EW, EH, THREE.RGBAFormat, THREE.HalfFloatType);
  equirect.mapping = THREE.EquirectangularReflectionMapping;
  equirect.needsUpdate = true;
  const pmrem = new THREE.PMREMGenerator(renderer);
  const envMap = pmrem.fromEquirectangular(equirect).texture;
  pmrem.dispose();

  const scene = new THREE.Scene();
  scene.environment = envMap;
  scene.background = new THREE.Color(0x101820);
  const camera = new THREE.PerspectiveCamera(55, W / H, 0.5, 40);
  camera.position.set(0, 2.2, 6);
  camera.lookAt(0, 0.6, 0);

  const sun = new THREE.DirectionalLight(0xffeedd, 2);
  sun.position.set(-3, 5, 2);
  sun.castShadow = true;
  sun.shadow.mapSize.set(512, 512);
  scene.add(sun);
  scene.add(new THREE.HemisphereLight(0x8899aa, 0x332211, 0.4));

  // A metal sphere that shows the environment.
  const metal = new THREE.Mesh(new THREE.SphereGeometry(0.7, 32, 16), new THREE.MeshStandardMaterial({ color: 0xffffff, metalness: 1, roughness: 0.25 }));
  metal.position.set(-1.4, 0.7, 0);
  metal.castShadow = true;
  scene.add(metal);

  // A box with stripes added by onBeforeCompile, and a custom depth material that keeps them in its shadow.
  const striped = new THREE.MeshStandardMaterial({ color: 0x3366cc, roughness: 0.6 });
  const hook = (shader) => {
    shader.uniforms.stripes = { value: 6 };
    shader.vertexShader = shader.vertexShader.replace("#include <common>", "#include <common>\nvarying vec3 vLocal;").replace("#include <begin_vertex>", "#include <begin_vertex>\nvLocal = position;");
    shader.fragmentShader = shader.fragmentShader.replace("#include <common>", "#include <common>\nuniform float stripes;\nvarying vec3 vLocal;")
      .replace("#include <map_fragment>", "#include <map_fragment>\nif (fract(vLocal.y * stripes) < 0.5) diffuseColor.rgb *= vec3(1.0, 0.8, 0.2) * 2.0;");
  };
  striped.onBeforeCompile = hook;
  striped.customProgramCacheKey = () => "striped";
  const box = new THREE.Mesh(new THREE.BoxGeometry(1, 1.2, 1), striped);
  box.position.set(1.2, 0.6, 0.3);
  box.rotation.y = 0.5;
  box.castShadow = true;
  box.customDepthMaterial = new THREE.MeshDepthMaterial({ depthPacking: THREE.RGBADepthPacking });
  scene.add(box);

  // The floor: a mirror read back with textureLod at a blur level.
  const mirrorTarget = new THREE.WebGLRenderTarget(W / 2, H / 2, { type: THREE.HalfFloatType, generateMipmaps: true, minFilter: THREE.LinearMipmapLinearFilter, magFilter: THREE.LinearFilter });
  const floorMat = new THREE.ShaderMaterial({
    uniforms: { mirror: { value: mirrorTarget.texture }, tint: { value: new THREE.Color(0x556655) } },
    vertexShader: `varying vec4 vClip; void main() { vClip = projectionMatrix * modelViewMatrix * vec4(position, 1.0); gl_Position = vClip; }`,
    fragmentShader: `uniform sampler2D mirror; uniform vec3 tint; varying vec4 vClip;
      void main() { vec2 uv = vClip.xy / vClip.w * 0.5 + 0.5; uv.y = 1.0 - uv.y;
        vec3 r = textureLod(mirror, uv, 2.0).rgb; gl_FragColor = vec4(tint * 0.6 + r * 0.5, 1.0); }`,
  });
  const floor = new THREE.Mesh(new THREE.PlaneGeometry(10, 10), floorMat);
  floor.rotation.x = -Math.PI / 2;
  floor.layers.set(1);
  scene.add(floor);
  // The floor also takes shadows: a ShadowMaterial over it.
  const shade = new THREE.Mesh(new THREE.PlaneGeometry(10, 10), new THREE.ShadowMaterial({ opacity: 0.5 }));
  shade.rotation.x = -Math.PI / 2;
  shade.position.y = 0.002;
  shade.receiveShadow = true;
  shade.layers.set(1);
  scene.add(shade);

  // Sparks: points with a round, soft sprite.
  const N = 60, sp = new Float32Array(N * 3), sz = new Float32Array(N);
  for (let i = 0; i < N; i++) { const a = i * 0.7; sp[i * 3] = Math.cos(a) * (1 + i * 0.03); sp[i * 3 + 1] = 1.6 + (i % 7) * 0.12; sp[i * 3 + 2] = Math.sin(a) * (1 + i * 0.03) - 1; sz[i] = 4 + (i % 5) * 3; }
  const pg = new THREE.BufferGeometry();
  pg.setAttribute("position", new THREE.BufferAttribute(sp, 3));
  pg.setAttribute("size", new THREE.BufferAttribute(sz, 1));
  const sparks = new THREE.Points(pg, new THREE.ShaderMaterial({
    transparent: true, depthWrite: false, blending: THREE.AdditiveBlending,
    vertexShader: `attribute float size; void main() { gl_PointSize = size; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }`,
    fragmentShader: `void main() { float d = length(gl_PointCoord - 0.5); if (d > 0.5) discard; gl_FragColor = vec4(1.0, 0.6, 0.2, 1.0) * (1.0 - d * 2.0); }`,
  }));
  scene.add(sparks);

  // Rain: line segments.
  const L = 30, lp = new Float32Array(L * 6);
  for (let i = 0; i < L; i++) { const x = -3 + i * 0.2, z = -2 + (i % 4) * 0.5, y = 1 + (i % 5) * 0.4; lp.set([x, y, z, x + 0.05, y - 0.4, z], i * 6); }
  const lg = new THREE.BufferGeometry();
  lg.setAttribute("position", new THREE.BufferAttribute(lp, 3));
  scene.add(new THREE.LineSegments(lg, new THREE.ShaderMaterial({ vertexShader: `void main() { gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }`, fragmentShader: `void main() { gl_FragColor = vec4(0.6, 0.7, 0.9, 1.0); }` })));

  // The main target: HalfFloat colour with a depth texture.
  const depth = new THREE.DepthTexture(W, H, THREE.UnsignedIntType);
  const main = new THREE.WebGLRenderTarget(W, H, { type: THREE.HalfFloatType, depthTexture: depth });

  // Post: colour, a fog from the depth texture, and a vignette.
  const post = new THREE.ShaderMaterial({
    uniforms: { frame: { value: main.texture }, depths: { value: depth }, nearZ: { value: camera.near }, farZ: { value: camera.far } },
    vertexShader: `varying vec2 vUv; void main() { vUv = uv; gl_Position = vec4(position.xy, 0.0, 1.0); }`,
    fragmentShader: `uniform sampler2D frame; uniform sampler2D depths; uniform float nearZ; uniform float farZ; varying vec2 vUv;
      void main() { vec3 c = texture2D(frame, vUv).rgb; float z = texture2D(depths, vUv).x;
        float lin = nearZ * farZ / (farZ - z * (farZ - nearZ));
        c = mix(c, vec3(0.25, 0.28, 0.32), clamp((lin - 6.0) / 20.0, 0.0, 0.6));
        float v = 1.0 - 0.35 * dot(vUv - 0.5, vUv - 0.5) * 4.0;
        gl_FragColor = vec4(pow(c * v, vec3(1.0 / 2.2)), 1.0); }`,
    depthTest: false, depthWrite: false,
  });
  const postScene = new THREE.Scene();
  postScene.add(new THREE.Mesh(new THREE.PlaneGeometry(2, 2), post));
  const postCamera = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1);

  await renderer.compileAsync(scene, camera);

  const mirrorCamera = camera.clone();
  return function frame() {
    // The mirror: the scene seen from below the floor, without the floor.
    mirrorCamera.position.set(camera.position.x, -camera.position.y, camera.position.z);
    mirrorCamera.up.set(0, -1, 0);
    mirrorCamera.lookAt(0, -0.6, 0);
    mirrorCamera.layers.set(0);
    renderer.setRenderTarget(mirrorTarget);
    renderer.render(scene, mirrorCamera);
    camera.layers.enableAll();
    renderer.setRenderTarget(main);
    renderer.render(scene, camera);
    renderer.setRenderTarget(null);
    renderer.render(postScene, postCamera);
  };
}
