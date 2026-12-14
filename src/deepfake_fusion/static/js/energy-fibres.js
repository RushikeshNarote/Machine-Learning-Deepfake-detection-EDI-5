// Pure WebGL2 Energy Fibres Engine + Fritsch-Carlson Story Choreography + Bloom

function clamp(v, lo, hi) {
  return Math.max(lo, Math.min(hi, v));
}

function lerp(a, b, t) {
  return a + (b - a) * t;
}

function smoothstep(e0, e1, x) {
  const t = clamp((x - e0) / Math.max(1e-6, e1 - e0), 0, 1);
  return t * t * (3 - 2 * t);
}

// Monotone cubic (Fritsch-Carlson) keyframe track with flat endpoint tangents
export function makeTrack(keys) {
  const n = keys.length;
  if (n === 1) return () => keys[0][1];
  const xs = keys.map((k) => k[0]);
  const ys = keys.map((k) => k[1]);
  const h = new Float64Array(n - 1);
  const d = new Float64Array(n - 1);
  for (let i = 0; i < n - 1; i++) {
    h[i] = Math.max(1e-6, xs[i + 1] - xs[i]);
    d[i] = (ys[i + 1] - ys[i]) / h[i];
  }
  const m = new Float64Array(n);
  m[0] = 0;
  m[n - 1] = 0;
  for (let i = 1; i < n - 1; i++) {
    if (d[i - 1] * d[i] <= 0) {
      m[i] = 0;
    } else {
      m[i] = 0.5 * (d[i - 1] + d[i]);
    }
  }
  for (let i = 0; i < n - 1; i++) {
    if (Math.abs(d[i]) < 1e-9) {
      m[i] = 0;
      m[i + 1] = 0;
    } else {
      const a = m[i] / d[i];
      const b = m[i + 1] / d[i];
      const s2 = a * a + b * b;
      if (s2 > 9) {
        const tau = 3 / Math.sqrt(s2);
        m[i] = tau * a * d[i];
        m[i + 1] = tau * b * d[i];
      }
    }
  }
  return (x) => {
    if (x <= xs[0]) return ys[0];
    if (x >= xs[n - 1]) return ys[n - 1];
    let i = 0;
    while (i < n - 2 && x > xs[i + 1]) i++;
    const dt = h[i];
    const t = (x - xs[i]) / dt;
    const t2 = t * t;
    const t3 = t2 * t;
    const h00 = 2 * t3 - 3 * t2 + 1;
    const h10 = t3 - 2 * t2 + t;
    const h01 = -2 * t3 + 3 * t2;
    const h11 = t3 - t2;
    return h00 * ys[i] + h10 * dt * m[i] + h01 * ys[i + 1] + h11 * dt * m[i + 1];
  };
}

// Piecewise-linear s -> story time tau mapping
const S_BREAKS = [0, 2.5, 3.0, 10.5, 11.1, 18.0];
const TAU_BREAKS = [3.2, 5.7, 7.0, 14.5, 15.7, 22.6];

export function mapScrollToTau(s) {
  if (s <= S_BREAKS[0]) return TAU_BREAKS[0];
  for (let i = 0; i < S_BREAKS.length - 1; i++) {
    if (s <= S_BREAKS[i + 1]) {
      const t = (s - S_BREAKS[i]) / (S_BREAKS[i + 1] - S_BREAKS[i]);
      return lerp(TAU_BREAKS[i], TAU_BREAKS[i + 1], t);
    }
  }
  return TAU_BREAKS[TAU_BREAKS.length - 1];
}

// Track table encoding all 12 story beats over tau (3.2 -> 22.6)
const TRACKS = {
  // Camera
  camDollyZ: makeTrack([[3.2, 0], [3.6, 0.5], [4.0, 2.4], [4.4, 3.2], [5.4, 3.5], [7.0, 3.0], [9.2, 1.4], [11.5, 0.0]]),
  camYaw: makeTrack([[3.2, 0], [4.4, 0.18], [7.0, 0.16], [9.4, 0.04], [11.5, 0.0]]),

  // Hero Fan (Beat 1 + Beat 5 fade)
  heroOriginDrop: makeTrack([[3.2, 0], [4.6, 0.25], [8.5, 0.28]]),
  heroWaveAmp: makeTrack([[3.2, 0.012], [4.4, 0.23], [7.0, 0.18], [9.0, 0.05]]),
  heroCurl: makeTrack([[3.2, 0], [4.4, 0.35], [7.2, 0.25], [9.2, 0.08]]),
  heroSpreadMul: makeTrack([[3.2, 1.0], [7.0, 1.0], [8.4, 0.38]]),
  heroDensity: makeTrack([[3.2, 1.0], [7.0, 1.0], [8.4, 0.3]]),
  heroAlpha: makeTrack([[3.2, 1.0], [7.0, 1.0], [8.4, 0.75], [9.2, 0.75], [11.6, 0.0]]),
  heroShiftX: makeTrack([[3.2, 0], [9.2, 0], [11.6, 0.38]]),

  // Wall 1 & Bokeh
  wall1X: makeTrack([[3.2, 0.47], [3.6, 0.48], [4.6, 0.53], [7.0, 0.55]]),
  wall1Glow: makeTrack([[3.2, 0.35], [3.4, 1.0], [7.2, 1.0], [8.2, 0.0]]),
  bokehScrollAlpha: makeTrack([[3.2, 1.0], [3.3, 1.0], [4.6, 0.0]]),

  // Beat 2: Connector line + Node dot
  lineGrow: makeTrack([[4.0, 0.0], [4.15, 0.0], [4.6, 1.0], [7.0, 1.0], [8.2, 0.0]]),
  nodeGlow: makeTrack([[4.15, 0.0], [4.55, 1.0], [8.5, 1.0], [10.4, 0.0]]),

  // Beat 3 + 5: Brush + Wall 2
  brushReveal: makeTrack([[4.55, 0.0], [4.6, 0.0], [4.7, 0.2], [4.85, 0.38], [5.0, 0.52], [5.2, 0.68], [5.5, 0.86], [5.9, 1.0]]),
  brushWidth: makeTrack([[4.6, 2.8], [7.0, 2.8], [8.2, 1.9], [10.2, 1.9], [11.6, 1.4]]),
  brushDroop: makeTrack([[4.6, 2.2], [7.0, 2.0], [7.6, 0.9], [8.2, 0.2], [9.2, 0.1]]),
  brushSpread: makeTrack([[4.6, 1.0], [7.0, 1.1], [8.2, 1.8], [9.2, 2.2]]),
  brushNodeX: makeTrack([[4.6, 0.6], [7.0, 0.6], [9.6, 1.08]]),
  brushNodeY: makeTrack([[4.6, 0.5], [7.0, 0.5], [9.6, 0.18]]),
  brushAlpha: makeTrack([[4.55, 0.0], [4.65, 1.0], [10.2, 1.0], [11.7, 0.0]]),

  wall2X: makeTrack([[8.5, 0.38], [9.05, 0.49], [9.25, 0.52], [9.8, 0.58], [10.5, 0.62], [11.5, 0.70]]),
  wall2Sharp: makeTrack([[8.5, 0.0], [9.05, 1.0]]),
  wall2Glow: makeTrack([[8.5, 0.0], [8.55, 0.0], [9.0, 1.0], [10.4, 1.0], [11.2, 0.0]]),

  // Beat 6-10: Beam -> Horn -> Hourglass -> Tube
  beamReveal: makeTrack([[8.95, 0.0], [9.0, 0.0], [9.3, 0.2], [9.6, 0.45], [10.0, 0.8], [10.4, 1.0]]),
  beamAnchorX: makeTrack([[9.0, 0.52], [9.3, 0.54], [9.8, 0.58], [10.5, 0.62], [11.2, 0.66], [12.0, 0.50]]),
  hornRadius: makeTrack([[9.0, 0.04], [10.4, 0.40], [12.0, 0.09], [13.4, 0.62]]),
  beamRoll: makeTrack([[9.0, 0.0], [12.0, -0.35], [12.4, -0.52], [12.8, -0.70], [13.1, -1.15], [13.4, -1.80], [13.7, -2.62], [14.0, -3.10], [14.5, -Math.PI]]),
  hgMorph: makeTrack([[12.6, 0.0], [13.5, 0.45], [14.4, 1.0]]),
  hgTwist: makeTrack([[13.2, 0.60], [14.6, 2.75], [16.0, 2.95]]),
  hgRadius: makeTrack([[13.2, 1.0], [14.5, 1.35], [15.7, 1.35], [16.4, 0.03]]),
  hgSnap72: makeTrack([[12.8, 0.0], [14.2, 1.0]]),
  beamWidth: makeTrack([[9.0, 1.8], [12.8, 2.2], [14.5, 2.9], [16.2, 3.3], [18.0, 3.6]]),
  beamDofBoost: makeTrack([[12.0, 0.0], [13.4, 9.0], [14.5, 0.0]]),

  tubeMorph: makeTrack([[15.7, 0.0], [16.4, 1.0]]),
  tubeRadius: makeTrack([[15.9, 0.045], [16.8, 0.050]]),
  tubeScale: makeTrack([[16.0, 0.70], [16.4, 0.82], [16.8, 0.98], [17.2, 1.08], [17.6, 1.22], [18.0, 1.50], [18.4, 1.90]]),
  tubePushZ: makeTrack([[16.0, 0.0], [16.5, 0.6], [17.0, 0.9], [17.5, 1.4], [18.0, 3.0], [18.4, 4.4]]),
  tubeDriftX: makeTrack([[16.0, 0.0], [18.4, 0.70]]),
  tubeTiltX: makeTrack([[16.0, 0.0], [18.4, 0.90]]),
  tubeAlpha: makeTrack([[8.95, 0.0], [9.15, 1.0], [18.2, 1.0], [18.6, 0.0]]),

  // Beat 11: Radial Iris
  irisAlpha: makeTrack([[18.5, 0.0], [18.6, 1.0], [22.6, 1.0]]),
  irisInner: makeTrack([[18.6, 0.03], [18.8, 0.04], [19.2, 0.09], [19.6, 0.16], [20.2, 0.32]]),
  irisOuter: makeTrack([[18.6, 0.05], [18.8, 0.09], [19.2, 0.19], [19.6, 0.45], [20.2, 0.95]]),
  irisTilt: makeTrack([[18.6, 0.80], [20.2, 0.50]]),
  irisY: makeTrack([[18.6, 0.50], [20.2, 0.40]]),

  // Beat 12: Dashboard rise & 48deg -> 0deg un-tilt
  dashProgress: makeTrack([[19.25, 0.0], [19.3, 0.0], [20.2, 0.45], [21.4, 0.85], [22.6, 1.0]]),
};

// Intro time curves
const INTRO_LEN = makeTrack([[0, 0], [0.2, 0], [0.4, 0.26], [0.6, 0.43], [1.0, 0.72], [1.5, 0.90], [2.1, 1.0]]);
const INTRO_DENS = makeTrack([[0, 0.3], [0.3, 0.3], [2.0, 1.0]]);
const INTRO_SETTLE = makeTrack([[0, 0], [1.9, 0], [3.0, 1.0]]);
const INTRO_BOKEH = makeTrack([[0, 0], [0.9, 0], [1.8, 1.0]]);

const STRAND_VS = `#version 300 es
precision highp float;

layout(location = 0) in float aU;
layout(location = 1) in float aSide;
layout(location = 2) in vec4 aSeed0; // [angleSeed, widthRand, brightRand, lenRand]
layout(location = 3) in vec4 aSeed1; // [phase, speed, freq, curlSeed]

uniform float uTime;
uniform vec2 uRes;
uniform float uDpr;
uniform float uWidth;
uniform float uFocus;
uniform float uDof;
uniform float uAspect;
uniform float uCamDollyZ;
uniform float uCamYaw;

// Common mode controls
uniform int uMode; // 0 = Fan, 1 = Beam/Hourglass/Tube, 2 = Iris, 3 = Single Line
uniform vec2 uOrigin;      // screen space (0..1)
uniform float uReveal;
uniform float uDensity;
uniform float uSpread;
uniform float uLength;
uniform float uDroop;
uniform float uWaveAmp;
uniform float uCurl;
uniform float uWallX;
uniform float uWallSharp;
uniform float uWallDim;    // 0..1 strength of wall cutoff left of uWallX
uniform float uAlpha;
uniform float uMirrorX;
uniform float uPortrait;

// Mode 1 (Beam -> Hourglass -> Tube)
uniform float uBeamRoll;
uniform float uHornR;
uniform float uHgMorph;
uniform float uHgTwist;
uniform float uHgR;
uniform float uHgSnap72;
uniform float uTubeMorph;
uniform float uTubeR;
uniform float uTubeScale;
uniform float uTubePushZ;
uniform float uTubeDriftX;
uniform float uTubeTiltX;
uniform vec4 uTubePts[16];

// Mode 2 (Iris)
uniform float uIrisInner;
uniform float uIrisOuter;
uniform float uIrisTilt;

out float vSide;
out float vAlpha;
out float vU;
out float vCoreBoost;
out float vTubeShade;

vec3 catmullRom(float t) {
  float ft = clamp(t, 0.0, 1.0) * 15.0;
  int idx = int(floor(ft));
  float f = ft - float(idx);
  int i0 = max(0, idx - 1);
  int i1 = min(15, idx);
  int i2 = min(15, idx + 1);
  int i3 = min(15, idx + 2);
  vec3 p0 = uTubePts[i0].xyz;
  vec3 p1 = uTubePts[i1].xyz;
  vec3 p2 = uTubePts[i2].xyz;
  vec3 p3 = uTubePts[i3].xyz;
  float f2 = f * f;
  float f3 = f2 * f;
  return 0.5 * (
    (2.0 * p1) +
    (-p0 + p2) * f +
    (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * f2 +
    (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * f3
  );
}

vec4 camProject(vec3 worldPos) {
  float halfH = 6.0 * tan(radians(15.0));
  float halfW = halfH * uAspect;
  vec3 c = worldPos - vec3(0.0, 0.0, 6.0 - uCamDollyZ);
  float cy = cos(uCamYaw);
  float sy = sin(uCamYaw);
  vec3 rotated = vec3(c.x * cy + c.z * sy, c.y, -c.x * sy + c.z * cy);
  float w = max(0.25, -rotated.z);
  float fovy = 1.0 / tan(radians(15.0));
  vec2 ndc = vec2(rotated.x * fovy / uAspect, rotated.y * fovy) / w;
  return vec4(ndc * w, w, halfW);
}

vec4 evalCurveWorld(float u, out float outWallMask, out float outTipFade, out float outTubeShade) {
  float halfH = 6.0 * tan(radians(15.0));
  float halfW = halfH * uAspect;
  outWallMask = 1.0;
  outTipFade = smoothstep(0.0, 0.03, u) * smoothstep(1.0, 0.94, u);
  outTubeShade = 1.0;

  if (uMode == 3) {
    // Line connecting right edge to wall node
    float sx = mix(uOrigin.x, uWallX, u);
    float wx = (sx - 0.5) * 2.0 * halfW;
    float wy = (0.5 - uOrigin.y) * 2.0 * halfH;
    return vec4(wx, wy, 0.0, 1.0);
  }

  if (uMode == 2) {
    // 720 radial iris fibres on a shallow tilted cone facing camera
    float angle = aSeed0.x * 6.2831853 + aSeed1.w * 0.08;
    float rMul = 0.86 + aSeed0.w * 0.24;
    float r = mix(uIrisInner, uIrisOuter * rMul, u);
    vec3 local = vec3(cos(angle) * r, sin(angle) * r, -0.28 * u);
    float ct = cos(uIrisTilt);
    float st = sin(uIrisTilt);
    vec3 rot = vec3(local.x, local.y * ct - local.z * st, local.y * st + local.z * ct);
    vec2 centerW = vec2((uOrigin.x - 0.5) * 2.0 * halfW, (0.5 - uOrigin.y) * 2.0 * halfH);
    outTipFade = mix(1.1, 0.7, u) * smoothstep(0.0, 0.06, u) * smoothstep(1.0, 0.92, u);
    return vec4(centerW.x + rot.x, centerW.y + rot.y, rot.z, 1.0);
  }

  if (uMode == 1) {
    // Beam -> Horn -> Twisted Hourglass -> Looping Tube fly-past
    float snappedA = floor(aSeed0.x * 72.0 + 0.5) / 72.0;
    float aFrac = mix(aSeed0.x, snappedA, uHgSnap72);
    float theta = aFrac * 6.2831853;

    // Horn & beam along X leftwards from anchor
    float sxAnchor = uOrigin.x;
    float startX = (sxAnchor - 0.5) * 2.0 * halfW;
    float startY = (0.5 - uOrigin.y) * 2.0 * halfH;
    float beamLen = (uPortrait > 0.5 ? 2.1 : 3.2) * halfW;
    float s = u * uReveal;
    float hornR = uHornR * (0.08 + 0.92 * pow(s, 0.72));
    vec3 pHorn = vec3(
      startX - s * beamLen,
      startY + sin(theta) * hornR + sin(s * 3.0 + aSeed1.x - uTime * 1.1) * 0.04 * s,
      cos(theta) * hornR * 0.85
    );

    // Roll beam cleanly around center axis
    float cr = cos(uBeamRoll);
    float sr = sin(uBeamRoll);
    vec2 pivoted = pHorn.xy - vec2(startX * 0.45, startY);
    pHorn.xy = vec2(pivoted.x * cr - pivoted.y * sr, pivoted.x * sr + pivoted.y * cr);

    // Hourglass: ruled lines between front & rear ring offset by twist
    float hgLen = (uPortrait > 0.5 ? 1.45 : 1.75) * halfH;
    float th0 = theta - uHgTwist * 0.5;
    float th1 = theta + uHgTwist * 0.5;
    float ringR = uHgR * (uPortrait > 0.5 ? 0.68 : 0.95);
    vec3 end0 = vec3(cos(th0) * ringR, -hgLen * 0.72, sin(th0) * ringR);
    vec3 end1 = vec3(cos(th1) * ringR,  hgLen * 0.72, sin(th1) * ringR);
    vec3 pHg = mix(end0, end1, u);
    vec3 pHgRot = vec3(
      pHg.x * cr - pHg.y * sr,
      pHg.x * sr + pHg.y * cr + (uPortrait > 0.5 ? 0.28 : 0.22) * halfH,
      pHg.z
    );

    vec3 pBlend = mix(pHorn, pHgRot, uHgMorph);

    // Satin Catmull-Rom looping tube fly-past
    vec3 cPt = catmullRom(u);
    vec3 cNext = catmullRom(min(1.0, u + 0.02));
    vec3 cPrev = catmullRom(max(0.0, u - 0.02));
    vec3 tang = normalize(cNext - cPrev + vec3(1e-4, 0.0, 0.0));
    vec3 upRef = abs(tang.y) < 0.9 ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0);
    vec3 bNorm = normalize(cross(tang, upRef));
    vec3 nNorm = cross(bNorm, tang);
    float braidAng = theta + u * 8.5;
    vec3 pTube = cPt * uTubeScale + (nNorm * cos(braidAng) + bNorm * sin(braidAng)) * uTubeR * (0.4 + 0.6 * aSeed0.y);
    float tx = cos(uTubeTiltX);
    float sx = sin(uTubeTiltX);
    pTube = vec3(pTube.x - uTubeDriftX, pTube.y * tx - pTube.z * sx, pTube.y * sx + pTube.z * tx + uTubePushZ);

    float ph = aSeed0.x * 6.2831853;
    float rim = pow(abs(cos(ph + u * 2.0)), 2.2);
    outTubeShade = mix(1.0, mix(0.08, 1.35, rim), uTubeMorph);

    vec3 finalP = mix(pBlend, pTube, uTubeMorph);
    return vec4(finalP, 1.0);
  }

  // uMode == 0: Fan Mode (Hero fan & Brush integrated in 20 steps of arc length)
  float ox = (uOrigin.x - 0.5) * 2.0 * halfW;
  float oy = (0.5 - uOrigin.y) * 2.0 * halfH;

  // Target angle biased outer/7-layer distribution
  float layerSnap = floor(aSeed0.x * 7.0) / 6.0;
  float aSel = mix(aSeed0.x * 2.0 - 1.0, layerSnap * 2.0 - 1.0, 0.55);
  float baseAngle = 3.14159265 + aSel * uSpread * 0.52;
  float lenFull = uLength * halfW * (0.72 + 0.42 * aSeed0.w);
  float targetS = u * lenFull * uReveal;
  float ds = lenFull / 20.0;

  vec2 pos = vec2(ox, oy);
  float s0 = 0.22 + 0.25 * aSeed0.y;
  float az = (aSeed1.w - 0.5) * 1.4;
  float speed = 0.65 + 0.6 * aSeed1.y;
  float freq = 1.6 + 2.0 * aSeed1.z;
  float waveBase = 0.06 + 0.14 * aSeed0.z;

  float sAccum = 0.0;
  for (int k = 0; k < 20; k++) {
    if (sAccum >= targetS) break;
    float stepLen = min(ds, targetS - sAccum);
    float sNorm = sAccum / max(1e-4, lenFull);
    float bendT = 1.0 - exp(-sNorm / s0);
    float bendL = 1.0 - exp(-pow(sNorm / s0, 2.0));
    float bend = mix(bendT, bendL, 0.42);
    float wave = sin(sNorm * freq * 3.14159 + aSeed1.x - uTime * speed * 1.4) * (uWaveAmp + waveBase * 0.45) * smoothstep(0.0, 0.35, sNorm);
    float droop = -uDroop * pow(sNorm, 1.45);
    float curl = aSeed1.w * (1.0 - aSeed1.z) * (baseAngle - 3.14159265) * (0.55 + uCurl) * sNorm;
    float heading = mix(3.14159265, baseAngle + curl, bend) + wave;
    // Cap droop at straight down (-pi/2 ≈ -1.62 rad mirrored rightwards/downwards)
    float dyHeading = clamp(sin(heading) + droop * 0.38, -0.995, 0.995);
    float dxHeading = cos(heading) * sqrt(max(0.02, 1.0 - dyHeading * dyHeading * 0.55));
    pos += vec2(dxHeading, dyHeading) * stepLen;
    sAccum += stepLen;
  }

  float closeZ = (aSeed0.y > 0.965) ? 2.4 * smoothstep(0.15, 0.9, u) : az * u * 1.15;
  float sxScreen = 0.5 + pos.x / (2.0 * halfW);
  float ragged = uWallX + (aSeed0.z - 0.5) * 0.035;
  if (uWallDim > 0.001) {
    float cut = smoothstep(ragged - mix(0.075, 0.012, uWallSharp), ragged + 0.006, sxScreen);
    outWallMask = mix(1.0, mix(0.28, 1.0, cut), uWallDim);
  }
  return vec4(pos.x, pos.y, closeZ, 1.0);
}

void main() {
  // Decouple density culling from angle seed aSeed0.x so fanning stays balanced top+bottom
  if (fract(aSeed0.y * 19.73 + aSeed1.z * 7.13) > uDensity) {
    gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
    vAlpha = 0.0;
    return;
  }

  float wallM, tipFade, tubeSh;
  vec4 wCur = evalCurveWorld(aU, wallM, tipFade, tubeSh);
  float d1, t1, s1, d2, t2, s2;
  vec4 wPrev = evalCurveWorld(max(0.0, aU - 0.012), d1, t1, s1);
  vec4 wNext = evalCurveWorld(min(1.0, aU + 0.012), d2, t2, s2);

  vec4 pCur = camProject(wCur.xyz);
  vec4 pPrev = camProject(wPrev.xyz);
  vec4 pNext = camProject(wNext.xyz);

  vec2 ndcCur = pCur.xy / pCur.z;
  vec2 ndcPrev = pPrev.xy / pPrev.z;
  vec2 ndcNext = pNext.xy / pNext.z;

  vec2 dirScreen = (ndcNext - ndcPrev) * uRes * 0.5;
  float lenDir = length(dirScreen);
  vec2 tang = lenDir > 1e-4 ? dirScreen / lenDir : vec2(-1.0, 0.0);
  vec2 perp = vec2(-tang.y, tang.x);

  float baseW = uWidth * uDpr * (6.0 / pCur.z) * (0.55 + 0.9 * aSeed0.y);
  float dofW = abs(pCur.z - uFocus) * uDof * uDpr;
  float finalW = baseW + dofW;
  float dofAlpha = clamp(baseW / max(0.25, finalW), 0.06, 1.0);

  vec2 offsetNdc = perp * aSide * (finalW / uRes);
  gl_Position = vec4(ndcCur + offsetNdc, 0.0, 1.0);

  vSide = aSide;
  vU = aU;
  vCoreBoost = 0.7 + 0.7 * aSeed0.z;
  vTubeShade = tubeSh;
  vAlpha = uAlpha * tipFade * wallM * dofAlpha * (0.24 + 0.42 * aSeed0.z);
}
`;

const STRAND_FS = `#version 300 es
precision highp float;

in float vSide;
in float vAlpha;
in float vU;
in float vCoreBoost;
in float vTubeShade;

uniform vec3 uColHighlight; // linear
uniform vec3 uColGold;      // linear
uniform vec3 uColDeep;      // linear

out vec4 fragColor;

void main() {
  if (vAlpha <= 0.002) discard;
  float x = vSide;
  float body = exp(-x * x * 2.4);
  float core = exp(-x * x * 14.0);
  vec3 outerCol = mix(uColGold, uColDeep, smoothstep(0.18, 0.95, vU));
  vec3 col = outerCol * body + uColHighlight * core * 0.95 * vCoreBoost;
  float a = vAlpha * (body * 0.78 + core * 0.65) * vTubeShade;
  fragColor = vec4(col * a, a);
}
`;

const PARTICLE_VS = `#version 300 es
precision highp float;

layout(location = 0) in vec4 aSeed0;
layout(location = 1) in vec4 aSeed1;

uniform float uTime;
uniform vec2 uRes;
uniform float uDpr;
uniform float uAspect;
uniform float uCamDollyZ;
uniform float uCamYaw;
uniform int uKind; // 0 = Bokeh (30), 1 = Wall Beads

uniform vec2 uOrigin;
uniform float uSpread;
uniform float uLength;
uniform float uDroop;
uniform float uWaveAmp;
uniform float uCurl;
uniform float uWallX;
uniform float uWallAlpha;
uniform float uScrollParallax;
uniform float uPortrait;

out float vAlpha;
out float vSoft;

vec4 camProject(vec3 worldPos) {
  vec3 c = worldPos - vec3(0.0, 0.0, 6.0 - uCamDollyZ);
  float cy = cos(uCamYaw);
  float sy = sin(uCamYaw);
  vec3 rotated = vec3(c.x * cy + c.z * sy, c.y, -c.x * sy + c.z * cy);
  float w = max(0.25, -rotated.z);
  float fovy = 1.0 / tan(radians(15.0));
  vec2 ndc = vec2(rotated.x * fovy / uAspect, rotated.y * fovy) / w;
  return vec4(ndc, w, 1.0);
}

vec2 walkStrandToWall(float targetX, out float outAz) {
  float halfH = 6.0 * tan(radians(15.0));
  float halfW = halfH * uAspect;
  float ox = (uOrigin.x - 0.5) * 2.0 * halfW;
  float oy = (0.5 - uOrigin.y) * 2.0 * halfH;

  float layerSnap = floor(aSeed0.x * 7.0) / 6.0;
  float aSel = mix(aSeed0.x * 2.0 - 1.0, layerSnap * 2.0 - 1.0, 0.55);
  float baseAngle = 3.14159265 + aSel * uSpread * 0.52;
  float lenTotal = uLength * halfW * (0.72 + 0.42 * aSeed0.w);
  float ds = lenTotal / 28.0;

  vec2 pos = vec2(ox, oy);
  float s0 = 0.22 + 0.25 * aSeed0.y;
  float speed = 0.65 + 0.6 * aSeed1.y;
  float freq = 1.6 + 2.0 * aSeed1.z;
  float waveBase = 0.06 + 0.14 * aSeed0.z;
  outAz = (aSeed1.w - 0.5) * 1.4;

  for (int k = 0; k < 28; k++) {
    float sNorm = float(k) / 28.0;
    float bendT = 1.0 - exp(-sNorm / s0);
    float bendL = 1.0 - exp(-pow(sNorm / s0, 2.0));
    float bend = mix(bendT, bendL, 0.42);
    float wave = sin(sNorm * freq * 3.14159 + aSeed1.x - uTime * speed * 1.4) * (uWaveAmp + waveBase * 0.45) * smoothstep(0.0, 0.35, sNorm);
    float droop = -uDroop * pow(sNorm, 1.45);
    float curl = aSeed1.w * (1.0 - aSeed1.z) * (baseAngle - 3.14159265) * (0.55 + uCurl) * sNorm;
    float heading = mix(3.14159265, baseAngle + curl, bend) + wave;
    float dyH = clamp(sin(heading) + droop * 0.38, -0.995, 0.995);
    float dxH = cos(heading) * sqrt(max(0.02, 1.0 - dyH * dyH * 0.55));
    vec2 nextPos = pos + vec2(dxH, dyH) * ds;
    float sxNext = 0.5 + nextPos.x / (2.0 * halfW);
    if (sxNext <= targetX) {
      float sxCur = 0.5 + pos.x / (2.0 * halfW);
      float f = clamp((sxCur - targetX) / max(1e-4, sxCur - sxNext), 0.0, 1.0);
      return mix(pos, nextPos, f);
    }
    pos = nextPos;
  }
  return pos;
}

void main() {
  if (uWallAlpha <= 0.002) {
    gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
    vAlpha = 0.0;
    return;
  }

  float halfH = 6.0 * tan(radians(15.0));
  float halfW = halfH * uAspect;

  if (uKind == 0) {
    // Bokeh: 30 drifting large soft discs (10..160 px)
    float drift = fract(aSeed0.x - uTime * (0.009 + 0.012 * aSeed1.y) - uScrollParallax * 0.14);
    float px = (drift - 0.5) * 2.25 * halfW;
    float py = (aSeed0.y - 0.5) * 1.85 * halfH + sin(uTime * 0.45 + aSeed1.x) * 0.18;
    float pz = (aSeed0.z - 0.5) * 2.6;
    vec4 cp = camProject(vec3(px, py, pz));
    gl_Position = vec4(cp.xy, 0.0, 1.0);
    float sz = (10.0 + aSeed0.w * aSeed0.w * 150.0) * (6.0 / cp.z) * uDpr * (uPortrait > 0.5 ? 0.65 : 1.0);
    gl_PointSize = clamp(sz, 8.0, 165.0 * uDpr);
    vAlpha = uWallAlpha * 0.42 * (0.55 + 0.45 * sin(uTime * 0.6 + aSeed1.z * 6.28));
    vSoft = 1.0;
    return;
  }

  // Wall Beads (uKind == 1)
  float isWallBead = aSeed0.y < 0.62 ? 1.0 : 0.0;
  float targetX = uWallX + (aSeed0.z - 0.5) * 0.035 - 0.008;
  float az;
  vec2 strandXY = walkStrandToWall(isWallBead > 0.5 ? targetX : (targetX + 0.05 + 0.18 * aSeed1.z), az);
  float zOff = isWallBead > 0.5 ? az * 0.42 : az * 0.55;
  float xJit = (aSeed1.y - 0.5) * 0.025;
  vec4 cp = camProject(vec3(strandXY.x + xJit, strandXY.y, zOff));
  gl_Position = vec4(cp.xy, 0.0, 1.0);

  float isBigSoft = (isWallBead > 0.5 && aSeed1.w > 0.93) ? 1.0 : 0.0;
  float baseDot = (3.0 + aSeed0.w * aSeed0.w * 10.0) * (6.0 / cp.z);
  baseDot = min(baseDot, 13.0) * (uPortrait > 0.5 ? 0.72 : 1.0);
  float dotSz = isBigSoft > 0.5 ? min(baseDot * 7.0, 110.0) : baseDot;
  gl_PointSize = dotSz * uDpr;

  float bright = 0.7 + 1.2 * aSeed1.x;
  float twinkle = isWallBead > 0.5 ? 1.0 : (0.5 + 0.5 * sin(uTime * 2.2 + aSeed1.x * 6.28));
  vAlpha = uWallAlpha * bright * twinkle * (isBigSoft > 0.5 ? 0.16 : 0.85);
  vSoft = isBigSoft > 0.5 ? 1.0 : 0.2;
}
`;

const PARTICLE_FS = `#version 300 es
precision highp float;

in float vAlpha;
in float vSoft;

uniform vec3 uColHighlight;
uniform vec3 uColGold;

out vec4 fragColor;

void main() {
  if (vAlpha <= 0.002) discard;
  vec2 uv = gl_PointCoord - vec2(0.5);
  float r2 = dot(uv, uv);
  if (r2 > 0.25) discard;
  float expScale = mix(16.0, 6.2, vSoft);
  float mask = exp(-r2 * expScale);
  vec3 col = mix(uColGold, uColHighlight, exp(-r2 * 36.0) * (1.0 - 0.5 * vSoft));
  float a = vAlpha * mask;
  fragColor = vec4(col * a, a);
}
`;

const QUAD_VS = `#version 300 es
precision highp float;
layout(location = 0) in vec2 aPos;
out vec2 vUv;
void main() {
  vUv = aPos * 0.5 + 0.5;
  gl_Position = vec4(aPos, 0.0, 1.0);
}
`;

// Separable 9-tap Gaussian blur shader
const BLUR_FS = `#version 300 es
precision highp float;
in vec2 vUv;
uniform sampler2D uTex;
uniform vec2 uStep;
out vec4 fragColor;

void main() {
  vec3 acc = texture(uTex, vUv).rgb * 0.227027;
  acc += (texture(uTex, vUv + uStep * 1.0).rgb + texture(uTex, vUv - uStep * 1.0).rgb) * 0.1945946;
  acc += (texture(uTex, vUv + uStep * 2.0).rgb + texture(uTex, vUv - uStep * 2.0).rgb) * 0.1216216;
  acc += (texture(uTex, vUv + uStep * 3.0).rgb + texture(uTex, vUv - uStep * 3.0).rgb) * 0.054054;
  acc += (texture(uTex, vUv + uStep * 4.0).rgb + texture(uTex, vUv - uStep * 4.0).rgb) * 0.016216;
  fragColor = vec4(acc, 1.0);
}
`;

// Downsample pass
const COPY_FS = `#version 300 es
precision highp float;
in vec2 vUv;
uniform sampler2D uTex;
out vec4 fragColor;
void main() {
  fragColor = texture(uTex, vUv);
}
`;

// Composite bloom + tone curve `1 - exp(-c * 0.95)` over linear stage colour
const COMPOSITE_FS = `#version 300 es
precision highp float;
in vec2 vUv;
uniform sampler2D uSharp;
uniform sampler2D uBlurQ;
uniform sampler2D uBlurE;
uniform vec3 uStageLin;
out vec4 fragColor;

void main() {
  vec3 sharp = texture(uSharp, vUv).rgb;
  vec3 bq = texture(uBlurQ, vUv).rgb;
  vec3 be = texture(uBlurE, vUv).rgb;
  vec3 col = sharp + bq * 0.26 + be * 0.34;
  vec3 mapped = 1.0 - exp(-col * 0.95);
  vec3 outLin = clamp(uStageLin + mapped, 0.0, 1.0);
  fragColor = vec4(sqrt(outLin), 1.0);
}
`;

function hexLinear(hex) {
  const n = parseInt(hex.replace('#', ''), 16);
  const r = ((n >> 16) & 255) / 255;
  const g = ((n >> 8) & 255) / 255;
  const b = (n & 255) / 255;
  return [r * r, g * g, b * b];
}

function compileShader(gl, type, src) {
  const s = gl.createShader(type);
  gl.shaderSource(s, src);
  gl.compileShader(s);
  if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) {
    throw new Error(gl.getShaderInfoLog(s) || 'Shader compile error');
  }
  return s;
}

function linkProgram(gl, vsSrc, fsSrc) {
  const p = gl.createProgram();
  gl.attachShader(p, compileShader(gl, gl.VERTEX_SHADER, vsSrc));
  gl.attachShader(p, compileShader(gl, gl.FRAGMENT_SHADER, fsSrc));
  gl.linkProgram(p);
  if (!gl.getProgramParameter(p, gl.LINK_STATUS)) {
    throw new Error(gl.getProgramInfoLog(p) || 'Program link error');
  }
  return p;
}

function makeSeedBuffers(count) {
  const s0 = new Float32Array(count * 4);
  const s1 = new Float32Array(count * 4);
  for (let i = 0; i < count; i++) {
    // Deterministic quasi-random LCG for clean reproducible choreography
    const x1 = Math.abs(Math.sin(i * 12.9898 + 1.23) * 43758.5453) % 1;
    const x2 = Math.abs(Math.sin(i * 78.233 + 4.56) * 19341.123) % 1;
    const x3 = Math.abs(Math.sin(i * 39.425 + 7.89) * 28472.771) % 1;
    const x4 = Math.abs(Math.sin(i * 93.989 + 2.34) * 51293.912) % 1;
    s0[i * 4] = i / Math.max(1, count);
    s0[i * 4 + 1] = x2;
    s0[i * 4 + 2] = x3;
    s0[i * 4 + 3] = x4;

    s1[i * 4] = x1 * Math.PI * 2;
    s1[i * 4 + 1] = x3;
    s1[i * 4 + 2] = x4;
    s1[i * 4 + 3] = x2;
  }
  return { s0, s1 };
}

function createInstancedStrandVAO(gl, seedBuffers, count) {
  const segs = 96;
  const verts = new Float32Array((segs + 1) * 4);
  let p = 0;
  for (let i = 0; i <= segs; i++) {
    const u = i / segs;
    verts[p++] = u; verts[p++] = -1;
    verts[p++] = u; verts[p++] = 1;
  }

  const vao = gl.createVertexArray();
  gl.bindVertexArray(vao);

  const vbo = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, vbo);
  gl.bufferData(gl.ARRAY_BUFFER, verts, gl.STATIC_DRAW);
  gl.enableVertexAttribArray(0);
  gl.vertexAttribPointer(0, 1, gl.FLOAT, false, 8, 0);
  gl.enableVertexAttribArray(1);
  gl.vertexAttribPointer(1, 1, gl.FLOAT, false, 8, 4);

  const b0 = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, b0);
  gl.bufferData(gl.ARRAY_BUFFER, seedBuffers.s0, gl.STATIC_DRAW);
  gl.enableVertexAttribArray(2);
  gl.vertexAttribPointer(2, 4, gl.FLOAT, false, 0, 0);
  gl.vertexAttribDivisor(2, 1);

  const b1 = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, b1);
  gl.bufferData(gl.ARRAY_BUFFER, seedBuffers.s1, gl.STATIC_DRAW);
  gl.enableVertexAttribArray(3);
  gl.vertexAttribPointer(3, 4, gl.FLOAT, false, 0, 0);
  gl.vertexAttribDivisor(3, 1);

  gl.bindVertexArray(null);
  return { vao, vertCount: (segs + 1) * 2, instCount: count };
}

function createParticleVAO(gl, count) {
  const { s0, s1 } = makeSeedBuffers(count);
  const vao = gl.createVertexArray();
  gl.bindVertexArray(vao);

  const b0 = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, b0);
  gl.bufferData(gl.ARRAY_BUFFER, s0, gl.STATIC_DRAW);
  gl.enableVertexAttribArray(0);
  gl.vertexAttribPointer(0, 4, gl.FLOAT, false, 0, 0);

  const b1 = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, b1);
  gl.bufferData(gl.ARRAY_BUFFER, s1, gl.STATIC_DRAW);
  gl.enableVertexAttribArray(1);
  gl.vertexAttribPointer(1, 4, gl.FLOAT, false, 0, 0);

  gl.bindVertexArray(null);
  return { vao, count };
}

function createFbo(gl, w, h, useFloat) {
  const tex = gl.createTexture();
  gl.bindTexture(gl.TEXTURE_2D, tex);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  const internalFmt = useFloat ? gl.RGBA16F : gl.RGBA8;
  const type = useFloat ? gl.HALF_FLOAT : gl.UNSIGNED_BYTE;
  gl.texImage2D(gl.TEXTURE_2D, 0, internalFmt, w, h, 0, gl.RGBA, type, null);

  const fbo = gl.createFramebuffer();
  gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
  gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex, 0);
  gl.bindFramebuffer(gl.FRAMEBUFFER, null);
  return { fbo, tex, w, h };
}

// 16 Catmull-Rom tube trajectory control points (low left -> loop up -> curl down -> exit right)
const TUBE_POINTS = new Float32Array([
  -5.6, -2.9, -1.6, 1.0,
  -4.2, -1.9, -1.1, 1.0,
  -2.9, -0.5, -0.6, 1.0,
  -2.1,  1.0, -0.1, 1.0,
  -1.1,  1.95, 0.35, 1.0,
   0.1,  2.15, 0.65, 1.0,
   1.2,  1.45, 0.70, 1.0,
   1.65, 0.35, 0.45, 1.0,
   1.1, -0.85, 0.10, 1.0,
  -0.1, -1.35,-0.25, 1.0,
  -1.0, -0.85,-0.35, 1.0,
  -0.7,  0.15, 0.05, 1.0,
   0.6,  0.45, 0.55, 1.0,
   2.4, -0.10, 0.85, 1.0,
   4.2, -0.85, 1.05, 1.0,
   6.0, -1.60, 1.20, 1.0,
]);

// Scramble helper per spec (left-to-right 0.028s/glyph, line 2 starts +0.27s later, 45% opacity ghosts)
class ScrambleController {
  constructor(el, delayOffsetSec = 0) {
    this.el = el;
    this.target = el ? el.dataset.text || el.textContent.trim() : '';
    this.delay = delayOffsetSec;
    this.startedAt = null;
    this.done = false;
    this.chars = 'ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789+#';
  }
  start(nowSec) {
    if (this.startedAt === null) this.startedAt = nowSec;
  }
  reset() {
    this.startedAt = null;
    this.done = false;
  }
  finishNow() {
    if (!this.el) return;
    this.done = true;
    this.el.textContent = this.target;
  }
  tick(nowSec) {
    if (!this.el || this.done || this.startedAt === null) return;
    const elapsed = nowSec - this.startedAt - this.delay;
    const perGlyph = 0.028;
    const resolved = elapsed < 0 ? 0 : Math.floor(elapsed / perGlyph);
    if (resolved >= this.target.length) {
      this.finishNow();
      return;
    }
    const tickSeed = Math.max(0, nowSec - this.startedAt);
    let out = '';
    for (let i = 0; i < this.target.length; i++) {
      const ch = this.target[i];
      if (ch === ' ') {
        out += ' ';
      } else if (i < resolved) {
        out += ch;
      } else {
        const g = this.chars[Math.floor((tickSeed * 24 + i * 7) % this.chars.length)];
        out += `<span class="scramble-glyph is-ghost">${g}</span>`;
      }
    }
    this.el.innerHTML = out;
  }
}

export function initEnergyFibresExperience() {
  const canvas = document.getElementById('fibresCanvas');
  const stage = document.getElementById('stage');
  const dashWrap = document.getElementById('dashboardWrap');
  const heroBlock = document.getElementById('heroBlock');
  const secB = document.getElementById('sectionB');
  const secC = document.getElementById('sectionC');

  const reducedMotion = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;

  // Initialize scramble instances
  const scrHeroEye = new ScrambleController(document.getElementById('heroEye'), 0);
  const scrHeroL1 = new ScrambleController(document.getElementById('heroL1'), 0.05);
  const scrHeroL2 = new ScrambleController(document.getElementById('heroL2'), 0.32);
  const scrBEye = new ScrambleController(document.getElementById('secBEye'), 0);
  const scrBL1 = new ScrambleController(document.getElementById('secBL1'), 0.04);
  const scrBL2 = new ScrambleController(document.getElementById('secBL2'), 0.31);
  const scrCEye = new ScrambleController(document.getElementById('secCEye'), 0);
  const scrCL1 = new ScrambleController(document.getElementById('secCL1'), 0.04);
  const scrCL2 = new ScrambleController(document.getElementById('secCL2'), 0.31);

  if (reducedMotion) {
    stage.style.setProperty('--nav-op', '1');
    stage.style.setProperty('--wipe', '100%');
    stage.style.setProperty('--hero-para-op', '1');
    stage.style.setProperty('--demo-op', '1');
    stage.style.setProperty('--secb-para-op', '1');
    [scrHeroEye, scrHeroL1, scrHeroL2, scrBEye, scrBL1, scrBL2, scrCEye, scrCL1, scrCL2].forEach((s) => s.finishNow());
  }

  // Guarantee scrollToStoryUnit is always defined even before/without WebGL2
  let sSm = 0;
  const startMs = performance.now();
  let lastMs = startMs;
  let secBTriggered = false;
  let secCTriggered = false;

  window.scrollToStoryUnit = (sTarget, instant = false) => {
    const K = Math.max(1, 0.22 * window.innerHeight);
    if (sTarget >= 14.5 && dashWrap) {
      dashWrap.classList.add('is-interactive');
    }
    if (instant) {
      window.scrollTo({ top: sTarget * K, behavior: 'auto' });
      sSm = clamp(sTarget, 0, 18);
      if (sTarget >= 2.5) secBTriggered = true;
      if (sTarget >= 10.0) secCTriggered = true;
      return;
    }
    window.scrollTo({
      top: sTarget * K,
      behavior: reducedMotion ? 'auto' : 'smooth',
    });
  };

  let gl = null;
  if (canvas) {
    gl = canvas.getContext('webgl2', { alpha: false, antialias: false, depth: false, stencil: false });
  }

  let glCtx = null;
  if (gl) {
    try {
      const floatExt = gl.getExtension('EXT_color_buffer_float') || gl.getExtension('EXT_color_buffer_half_float');
      const useFloat = Boolean(floatExt);
      const strandProg = linkProgram(gl, STRAND_VS, STRAND_FS);
      const partProg = linkProgram(gl, PARTICLE_VS, PARTICLE_FS);
      const blurProg = linkProgram(gl, QUAD_VS, BLUR_FS);
      const copyProg = linkProgram(gl, QUAD_VS, COPY_FS);
      const compProg = linkProgram(gl, QUAD_VS, COMPOSITE_FS);

      const quadVao = gl.createVertexArray();
      gl.bindVertexArray(quadVao);
      const qb = gl.createBuffer();
      gl.bindBuffer(gl.ARRAY_BUFFER, qb);
      gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]), gl.STATIC_DRAW);
      gl.enableVertexAttribArray(0);
      gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
      gl.bindVertexArray(null);

      glCtx = {
        useFloat,
        strandProg,
        partProg,
        blurProg,
        copyProg,
        compProg,
        quadVao,
        heroVao: createInstancedStrandVAO(gl, makeSeedBuffers(300), 300),
        brushVao: createInstancedStrandVAO(gl, makeSeedBuffers(460), 460),
        beamVao: createInstancedStrandVAO(gl, makeSeedBuffers(250), 250),
        irisVao: createInstancedStrandVAO(gl, makeSeedBuffers(720), 720),
        lineVao: createInstancedStrandVAO(gl, makeSeedBuffers(1), 1),
        wall1Parts: createParticleVAO(gl, 300),
        wall2Parts: createParticleVAO(gl, 240),
        bokehParts: createParticleVAO(gl, 30),
        fbos: null,
      };
    } catch {
      glCtx = null;
    }
  }

  const colHighlight = hexLinear('#f7e6c4');
  const colGold = hexLinear('#e7bd64');
  const colDeep = hexLinear('#a56e36');
  const stageLin = hexLinear('#0e0904');

  function rebuildFbos() {
    if (!gl || !glCtx) return;
    try {
      const dpr = Math.min(window.devicePixelRatio || 1, 1.6);
      const w = Math.max(16, Math.round(window.innerWidth * dpr));
      const h = Math.max(16, Math.round(window.innerHeight * dpr));
      canvas.width = w;
      canvas.height = h;
      const qw = Math.max(8, Math.floor(w / 4));
      const qh = Math.max(8, Math.floor(h / 4));
      const ew = Math.max(4, Math.floor(w / 8));
      const eh = Math.max(4, Math.floor(h / 8));
      glCtx.fbos = {
        w, h, dpr,
        sharp: createFbo(gl, w, h, glCtx.useFloat),
        qA: createFbo(gl, qw, qh, glCtx.useFloat),
        qB: createFbo(gl, qw, qh, glCtx.useFloat),
        eA: createFbo(gl, ew, eh, glCtx.useFloat),
        eB: createFbo(gl, ew, eh, glCtx.useFloat),
      };
    } catch {
      glCtx = null;
    }
  }
  rebuildFbos();
  window.addEventListener('resize', rebuildFbos, { passive: true });

  function applyDomChoreography(tau, introSec) {
    const vh = window.innerHeight || 900;

    // Load intro timings
    if (!reducedMotion) {
      const navOp = clamp((introSec - 0.067) / (0.13 - 0.067), 0, 1);
      stage.style.setProperty('--nav-op', navOp.toFixed(3));
      if (introSec >= 0.13) {
        scrHeroEye.start(introSec);
        scrHeroL1.start(introSec);
        scrHeroL2.start(introSec);
      }
      scrHeroEye.tick(introSec);
      scrHeroL1.tick(introSec);
      scrHeroL2.tick(introSec);

      const wipePct = smoothstep(0.83, 1.13, introSec) * 100;
      stage.style.setProperty('--wipe', `${wipePct.toFixed(1)}%`);
      stage.style.setProperty('--hero-para-op', smoothstep(0.97, 1.30, introSec).toFixed(3));
      stage.style.setProperty('--demo-op', smoothstep(1.17, 1.30, introSec).toFixed(3));
    }

    // Moment 1: Hero slide & fade (tau 3.6 -> 3.95)
    const heroFade = 1.0 - smoothstep(3.6, 3.95, tau);
    stage.style.setProperty('--hero-op', heroFade.toFixed(3));
    stage.style.setProperty('--hero-slide', `${(-0.75 * vh * smoothstep(3.6, 4.05, tau)).toFixed(1)}px`);
    if (heroBlock) heroBlock.classList.toggle('is-interactive', heroFade > 0.25);

    // Moment 2: Section B (starts tau 4.8, exits tau 7.0 -> 7.9)
    if (tau >= 4.8 && !secBTriggered) {
      secBTriggered = true;
      scrBEye.start(introSec);
      scrBL1.start(introSec);
      scrBL2.start(introSec);
    }
    if (!reducedMotion) {
      scrBEye.tick(introSec);
      scrBL1.tick(introSec);
      scrBL2.tick(introSec);
    }
    const secBIn = smoothstep(4.75, 4.95, tau);
    const secBOut = 1.0 - smoothstep(7.0, 7.9, tau);
    const secBOp = secBIn * secBOut;
    stage.style.setProperty('--secb-op', secBOp.toFixed(3));
    if (!reducedMotion) {
      stage.style.setProperty('--secb-para-op', (smoothstep(4.95, 5.30, tau) * secBOut).toFixed(3));
    }
    stage.style.setProperty('--secb-slide', `${(-0.55 * vh * smoothstep(7.0, 7.9, tau)).toFixed(1)}px`);
    if (secB) secB.classList.toggle('is-interactive', secBOp > 0.2);

    // Moment 3: Section C (starts tau 14.0, exits tau 15.75 -> 16.45)
    if (tau >= 14.0 && !secCTriggered) {
      secCTriggered = true;
      scrCEye.start(introSec);
      scrCL1.start(introSec);
      scrCL2.start(introSec);
    }
    if (!reducedMotion) {
      scrCEye.tick(introSec);
      scrCL1.tick(introSec);
      scrCL2.tick(introSec);
    }
    const secCIn = smoothstep(13.95, 14.2, tau);
    const secCOut = 1.0 - smoothstep(15.75, 16.45, tau);
    const secCOp = secCIn * secCOut;
    stage.style.setProperty('--secc-op', secCOp.toFixed(3));
    stage.style.setProperty('--secc-slide', `${(-0.5 * vh * smoothstep(15.75, 16.45, tau)).toFixed(1)}px`);
    if (secC) secC.classList.toggle('is-interactive', secCOp > 0.2);

    // Moment 4: Dashboard (rises 62vh -> 0vh, tilts 48deg -> 0deg over tau 19.3 -> 22.6)
    const dp = TRACKS.dashProgress(tau);
    const dashOp = smoothstep(19.2, 19.7, tau);
    const dashY = (1.0 - dp) * 62;
    const dashRx = (1.0 - dp) * 48;
    stage.style.setProperty('--dash-op', dashOp.toFixed(3));
    stage.style.setProperty('--dash-y', `${dashY.toFixed(2)}vh`);
    stage.style.setProperty('--dash-rx', `${dashRx.toFixed(2)}deg`);
    if (dashWrap) dashWrap.classList.toggle('is-interactive', dashOp > 0.08);
  }

  function renderWebGL(tau, tSec, introSec) {
    if (!gl || !glCtx || !glCtx.fbos) return;
    const fbos = glCtx.fbos;
    const portrait = window.innerWidth <= 820 || window.innerWidth < window.innerHeight ? 1.0 : 0.0;
    const aspect = fbos.w / Math.max(1, fbos.h);

    const camDollyZ = TRACKS.camDollyZ(tau);
    const camYaw = TRACKS.camYaw(tau);

    const introLen = reducedMotion ? 1.0 : INTRO_LEN(introSec);
    const introDens = reducedMotion ? 1.0 : INTRO_DENS(introSec);
    const introSettle = reducedMotion ? 1.0 : INTRO_SETTLE(introSec);
    const introBokeh = reducedMotion ? 1.0 : INTRO_BOKEH(introSec);

    // 1. Render additive fibres & particles into sharp offscreen HDR FBO
    gl.bindFramebuffer(gl.FRAMEBUFFER, fbos.sharp.fbo);
    gl.viewport(0, 0, fbos.w, fbos.h);
    gl.clearColor(0, 0, 0, 0);
    gl.clear(gl.COLOR_BUFFER_BIT);
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.ONE, gl.ONE);

    const sp = glCtx.strandProg;
    gl.useProgram(sp);
    const U = (name) => gl.getUniformLocation(sp, name);
    gl.uniform1f(U('uTime'), reducedMotion ? 0.0 : tSec);
    gl.uniform2f(U('uRes'), fbos.w, fbos.h);
    gl.uniform1f(U('uDpr'), fbos.dpr);
    gl.uniform1f(U('uAspect'), aspect);
    gl.uniform1f(U('uCamDollyZ'), camDollyZ);
    gl.uniform1f(U('uCamYaw'), camYaw);
    gl.uniform1f(U('uDof'), 0.28);
    gl.uniform1f(U('uPortrait'), portrait);
    gl.uniform3fv(U('uColHighlight'), colHighlight);
    gl.uniform3fv(U('uColGold'), colGold);
    gl.uniform3fv(U('uColDeep'), colDeep);
    gl.uniform4fv(U('uTubePts'), TUBE_POINTS);

    const drawStrands = (vaoObj) => {
      gl.bindVertexArray(vaoObj.vao);
      gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, vaoObj.vertCount, vaoObj.instCount);
    };

    // Hero Fan (mode 0)
    const heroAlpha = TRACKS.heroAlpha(tau);
    const heroOrigY = (portrait > 0.5 ? 0.36 : 0.55) + TRACKS.heroOriginDrop(tau);
    const heroSpread = 2.05 * TRACKS.heroSpreadMul(tau) * (portrait > 0.5 ? 0.85 : 1.0);
    const heroLen = 2.1 * (portrait > 0.5 ? 1.5 : 1.0);
    const heroWave = TRACKS.heroWaveAmp(tau);
    const heroCurl = TRACKS.heroCurl(tau);
    const wall1X = TRACKS.wall1X(tau) + TRACKS.heroShiftX(tau);
    if (heroAlpha > 0.004) {
      gl.uniform1i(U('uMode'), 0);
      gl.uniform2f(U('uOrigin'), 1.0 + TRACKS.heroShiftX(tau), heroOrigY);
      gl.uniform1f(U('uReveal'), introLen);
      gl.uniform1f(U('uDensity'), introDens * TRACKS.heroDensity(tau));
      gl.uniform1f(U('uSpread'), heroSpread);
      gl.uniform1f(U('uLength'), heroLen);
      gl.uniform1f(U('uDroop'), 0.25);
      gl.uniform1f(U('uWaveAmp'), heroWave);
      gl.uniform1f(U('uCurl'), heroCurl);
      gl.uniform1f(U('uWallX'), wall1X);
      gl.uniform1f(U('uWallSharp'), 1.0);
      gl.uniform1f(U('uWallDim'), introSettle);
      gl.uniform1f(U('uWidth'), 1.75);
      gl.uniform1f(U('uFocus'), 6.0 - camDollyZ * 0.9);
      gl.uniform1f(U('uAlpha'), heroAlpha);
      drawStrands(glCtx.heroVao);
    }

    // Beat 2: Connector line (mode 3)
    const lineGrow = TRACKS.lineGrow(tau);
    if (lineGrow > 0.004) {
      gl.uniform1i(U('uMode'), 3);
      gl.uniform2f(U('uOrigin'), 1.02, 0.5);
      gl.uniform1f(U('uWallX'), lerp(1.02, 0.545, lineGrow));
      gl.uniform1f(U('uWidth'), 2.6);
      gl.uniform1f(U('uFocus'), 6.0 - camDollyZ * 0.9);
      gl.uniform1f(U('uAlpha'), lineGrow * (1.0 - smoothstep(7.0, 8.2, tau)));
      drawStrands(glCtx.lineVao);
    }

    // Beat 3 + 5: Node Brush (mode 0)
    const brushAlpha = TRACKS.brushAlpha(tau);
    const wall2X = TRACKS.wall2X(tau);
    if (brushAlpha > 0.004) {
      gl.uniform1i(U('uMode'), 0);
      gl.uniform2f(U('uOrigin'), TRACKS.brushNodeX(tau), TRACKS.brushNodeY(tau));
      gl.uniform1f(U('uReveal'), TRACKS.brushReveal(tau));
      gl.uniform1f(U('uDensity'), 1.0);
      gl.uniform1f(U('uSpread'), 1.0 * TRACKS.brushSpread(tau) * (portrait > 0.5 ? 0.85 : 1.0));
      gl.uniform1f(U('uLength'), 1.3 * (portrait > 0.5 ? 1.5 : 1.0));
      gl.uniform1f(U('uDroop'), TRACKS.brushDroop(tau));
      gl.uniform1f(U('uWaveAmp'), 0.08);
      gl.uniform1f(U('uCurl'), 0.14);
      gl.uniform1f(U('uWallX'), wall2X);
      gl.uniform1f(U('uWallSharp'), TRACKS.wall2Sharp(tau));
      gl.uniform1f(U('uWallDim'), smoothstep(8.45, 9.0, tau));
      gl.uniform1f(U('uWidth'), TRACKS.brushWidth(tau));
      gl.uniform1f(U('uFocus'), lerp(6.0 + 2.8, 6.0, smoothstep(7.0, 8.0, tau)));
      gl.uniform1f(U('uAlpha'), brushAlpha * 0.58);
      drawStrands(glCtx.brushVao);
    }

    // Beat 6-10: Beam -> Horn -> Hourglass -> Looping Tube (mode 1)
    const tubeAlpha = TRACKS.tubeAlpha(tau);
    if (tubeAlpha > 0.004) {
      gl.uniform1i(U('uMode'), 1);
      gl.uniform2f(U('uOrigin'), TRACKS.beamAnchorX(tau), 0.5);
      gl.uniform1f(U('uReveal'), TRACKS.beamReveal(tau));
      gl.uniform1f(U('uDensity'), 1.0);
      gl.uniform1f(U('uBeamRoll'), TRACKS.beamRoll(tau));
      gl.uniform1f(U('uHornR'), TRACKS.hornRadius(tau));
      gl.uniform1f(U('uHgMorph'), TRACKS.hgMorph(tau));
      gl.uniform1f(U('uHgTwist'), TRACKS.hgTwist(tau));
      gl.uniform1f(U('uHgR'), TRACKS.hgRadius(tau));
      gl.uniform1f(U('uHgSnap72'), TRACKS.hgSnap72(tau));
      gl.uniform1f(U('uTubeMorph'), TRACKS.tubeMorph(tau));
      gl.uniform1f(U('uTubeR'), TRACKS.tubeRadius(tau));
      gl.uniform1f(U('uTubeScale'), TRACKS.tubeScale(tau) * (portrait > 0.5 ? 0.68 : 1.0));
      gl.uniform1f(U('uTubePushZ'), TRACKS.tubePushZ(tau));
      gl.uniform1f(U('uTubeDriftX'), TRACKS.tubeDriftX(tau));
      gl.uniform1f(U('uTubeTiltX'), TRACKS.tubeTiltX(tau));
      gl.uniform1f(U('uWidth'), TRACKS.beamWidth(tau) * lerp(1.0, 0.8, TRACKS.hgMorph(tau)));
      gl.uniform1f(U('uFocus'), 6.0 + TRACKS.beamDofBoost(tau));
      gl.uniform1f(U('uAlpha'), tubeAlpha);
      drawStrands(glCtx.beamVao);
    }

    // Beat 11: Radial Iris (mode 2)
    const irisAlpha = TRACKS.irisAlpha(tau);
    if (irisAlpha > 0.004) {
      const irisScale = portrait > 0.5 ? 0.68 : 1.0;
      gl.uniform1i(U('uMode'), 2);
      gl.uniform2f(U('uOrigin'), 0.5, TRACKS.irisY(tau));
      gl.uniform1f(U('uDensity'), 1.0);
      gl.uniform1f(U('uIrisInner'), TRACKS.irisInner(tau) * irisScale);
      gl.uniform1f(U('uIrisOuter'), TRACKS.irisOuter(tau) * irisScale);
      gl.uniform1f(U('uIrisTilt'), TRACKS.irisTilt(tau));
      gl.uniform1f(U('uWidth'), 1.85);
      gl.uniform1f(U('uFocus'), 6.0);
      gl.uniform1f(U('uAlpha'), irisAlpha);
      drawStrands(glCtx.irisVao);
    }

    // Draw Wall Beads (W1, W2) + Floating Bokeh
    const pp = glCtx.partProg;
    gl.useProgram(pp);
    const PU = (name) => gl.getUniformLocation(pp, name);
    gl.uniform1f(PU('uTime'), reducedMotion ? 0.0 : tSec);
    gl.uniform2f(PU('uRes'), fbos.w, fbos.h);
    gl.uniform1f(PU('uDpr'), fbos.dpr);
    gl.uniform1f(PU('uAspect'), aspect);
    gl.uniform1f(PU('uCamDollyZ'), camDollyZ);
    gl.uniform1f(PU('uCamYaw'), camYaw);
    gl.uniform1f(PU('uPortrait'), portrait);
    gl.uniform1f(PU('uScrollParallax'), sSm);
    gl.uniform3fv(PU('uColHighlight'), colHighlight);
    gl.uniform3fv(PU('uColGold'), colGold);

    const bokehA = introBokeh * TRACKS.bokehScrollAlpha(tau);
    if (bokehA > 0.004) {
      gl.uniform1i(PU('uKind'), 0);
      gl.uniform1f(PU('uWallAlpha'), bokehA);
      gl.bindVertexArray(glCtx.bokehParts.vao);
      gl.drawArrays(gl.POINTS, 0, glCtx.bokehParts.count);
    }

    const w1A = introSettle * TRACKS.wall1Glow(tau);
    if (w1A > 0.004) {
      gl.uniform1i(PU('uKind'), 1);
      gl.uniform2f(PU('uOrigin'), 1.0 + TRACKS.heroShiftX(tau), heroOrigY);
      gl.uniform1f(PU('uSpread'), heroSpread);
      gl.uniform1f(PU('uLength'), heroLen);
      gl.uniform1f(PU('uDroop'), 0.25);
      gl.uniform1f(PU('uWaveAmp'), heroWave);
      gl.uniform1f(PU('uCurl'), heroCurl);
      gl.uniform1f(PU('uWallX'), wall1X);
      gl.uniform1f(PU('uWallAlpha'), w1A);
      gl.bindVertexArray(glCtx.wall1Parts.vao);
      gl.drawArrays(gl.POINTS, 0, glCtx.wall1Parts.count);
    }

    const w2A = TRACKS.wall2Glow(tau);
    if (w2A > 0.004) {
      gl.uniform1i(PU('uKind'), 1);
      gl.uniform2f(PU('uOrigin'), TRACKS.brushNodeX(tau), TRACKS.brushNodeY(tau));
      gl.uniform1f(PU('uSpread'), 1.0 * TRACKS.brushSpread(tau) * (portrait > 0.5 ? 0.85 : 1.0));
      gl.uniform1f(PU('uLength'), 1.3 * (portrait > 0.5 ? 1.5 : 1.0));
      gl.uniform1f(PU('uDroop'), TRACKS.brushDroop(tau));
      gl.uniform1f(PU('uWaveAmp'), 0.08);
      gl.uniform1f(PU('uCurl'), 0.14);
      gl.uniform1f(PU('uWallX'), wall2X);
      gl.uniform1f(PU('uWallAlpha'), w2A);
      gl.bindVertexArray(glCtx.wall2Parts.vao);
      gl.drawArrays(gl.POINTS, 0, glCtx.wall2Parts.count);
    }

    gl.disable(gl.BLEND);

    // 2. Separable 9-tap Gaussian bloom at 1/4 and 1/8 resolution (two passes each: H -> V)
    gl.bindVertexArray(glCtx.quadVao);
    gl.useProgram(glCtx.copyProg);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, fbos.sharp.tex);
    gl.uniform1i(gl.getUniformLocation(glCtx.copyProg, 'uTex'), 0);

    // Seed 1/4
    gl.bindFramebuffer(gl.FRAMEBUFFER, fbos.qA.fbo);
    gl.viewport(0, 0, fbos.qA.w, fbos.qA.h);
    gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);

    // Blur 1/4 (Pass 1 H + Pass 2 V)
    gl.useProgram(glCtx.blurProg);
    const buTex = gl.getUniformLocation(glCtx.blurProg, 'uTex');
    const buStep = gl.getUniformLocation(glCtx.blurProg, 'uStep');
    gl.uniform1i(buTex, 0);

    gl.bindFramebuffer(gl.FRAMEBUFFER, fbos.qB.fbo);
    gl.bindTexture(gl.TEXTURE_2D, fbos.qA.tex);
    gl.uniform2f(buStep, 1.0 / fbos.qA.w, 0.0);
    gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);

    gl.bindFramebuffer(gl.FRAMEBUFFER, fbos.qA.fbo);
    gl.bindTexture(gl.TEXTURE_2D, fbos.qB.tex);
    gl.uniform2f(buStep, 0.0, 1.0 / fbos.qA.h);
    gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);

    // Seed 1/8 from 1/4
    gl.useProgram(glCtx.copyProg);
    gl.bindFramebuffer(gl.FRAMEBUFFER, fbos.eA.fbo);
    gl.viewport(0, 0, fbos.eA.w, fbos.eA.h);
    gl.bindTexture(gl.TEXTURE_2D, fbos.qA.tex);
    gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);

    // Blur 1/8 (Pass 1 H + Pass 2 V)
    gl.useProgram(glCtx.blurProg);
    gl.uniform1i(buTex, 0);

    gl.bindFramebuffer(gl.FRAMEBUFFER, fbos.eB.fbo);
    gl.bindTexture(gl.TEXTURE_2D, fbos.eA.tex);
    gl.uniform2f(buStep, 1.0 / fbos.eA.w, 0.0);
    gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);

    gl.bindFramebuffer(gl.FRAMEBUFFER, fbos.eA.fbo);
    gl.bindTexture(gl.TEXTURE_2D, fbos.eB.tex);
    gl.uniform2f(buStep, 0.0, 1.0 / fbos.eA.h);
    gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);

    // 3. Composite over #0e0904 stage color with tone curve `1 - exp(-c * 0.95)`
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.viewport(0, 0, fbos.w, fbos.h);
    gl.useProgram(glCtx.compProg);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, fbos.sharp.tex);
    gl.uniform1i(gl.getUniformLocation(glCtx.compProg, 'uSharp'), 0);
    gl.activeTexture(gl.TEXTURE1);
    gl.bindTexture(gl.TEXTURE_2D, fbos.qA.tex);
    gl.uniform1i(gl.getUniformLocation(glCtx.compProg, 'uBlurQ'), 1);
    gl.activeTexture(gl.TEXTURE2);
    gl.bindTexture(gl.TEXTURE_2D, fbos.eA.tex);
    gl.uniform1i(gl.getUniformLocation(glCtx.compProg, 'uBlurE'), 2);
    gl.uniform3fv(gl.getUniformLocation(glCtx.compProg, 'uStageLin'), stageLin);
    gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
    gl.bindVertexArray(null);
  }

  let rafId = null;
  function frame(now) {
    if (document.hidden) {
      rafId = null;
      return;
    }
    const scrollDt = Math.min(0.25, Math.max(0.001, (now - lastMs) / 1000));
    lastMs = now;
    const tSec = (now - startMs) / 1000;
    const introSec = tSec;

    const K = Math.max(1, 0.22 * window.innerHeight);
    const sTarget = clamp(window.scrollY / K, 0, 18);
    if (reducedMotion) {
      sSm = sTarget;
    } else {
      sSm = sTarget + (sSm - sTarget) * Math.exp(-scrollDt / 0.15);
    }

    const tau = mapScrollToTau(sSm);
    applyDomChoreography(tau, introSec);
    renderWebGL(tau, tSec, introSec);

    rafId = requestAnimationFrame(frame);
  }

  document.addEventListener('visibilitychange', () => {
    if (!document.hidden && rafId === null) {
      lastMs = performance.now();
      rafId = requestAnimationFrame(frame);
    }
  });

  // Expose debug helper cleanly for verification at any story beat
  window.__energyFibresState = () => ({ sSm, tau: mapScrollToTau(sSm), hasWebGL2: Boolean(glCtx) });
  rafId = requestAnimationFrame(frame);
}
