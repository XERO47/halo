// Encodes pen strokes exactly as the Ink2TeX generator (pilot.py: encode, simplify) does: the whole expression is
// scaled into a 64x64 grid keeping its aspect ratio, centred, rounded half up, de-duplicated and simplified.
// Input: strokes as arrays of [x, y] in any units with y growing downwards. Output: "x,y x,y / x,y ...".

function simplify(points) {
  if (points.length <= 2) return points;
  const [x, y] = points[0];
  const dx = points[points.length - 1][0] - x;
  const dy = points[points.length - 1][1] - y;
  const denom = dx * dx + dy * dy || 1;
  let best = 0.65;
  let pivot = null;
  for (let i = 1; i < points.length - 1; i++) {
    const [u, v] = points[i];
    const pos = Math.min(1, Math.max(0, ((u - x) * dx + (v - y) * dy) / denom));
    // Python's math.hypot is correctly rounded and Math.hypot is not: 799 of 800 test inputs encode byte-identical,
    // and the other keeps one point that sits on the 0.65 threshold.
    const dist = Math.hypot(u - x - pos * dx, v - y - pos * dy);
    if (dist > best) {
      best = dist;
      pivot = i;
    }
  }
  if (pivot === null) return [points[0], points[points.length - 1]];
  return simplify(points.slice(0, pivot + 1)).slice(0, -1).concat(simplify(points.slice(pivot)));
}

function encodeStrokes(strokes) {
  const all = strokes.flat();
  if (!all.length) return "";
  const xs = all.map((p) => p[0]);
  const ys = all.map((p) => p[1]);
  const left = Math.min(...xs), right = Math.max(...xs), top = Math.min(...ys), bottom = Math.max(...ys);
  const scale = 63 / Math.max(right - left, bottom - top, 1);
  const parts = [];
  for (const stroke of strokes) {
    const points = [];
    for (const [x, y] of stroke) {
      const u = Math.floor(31.5 + (x - (right + left) / 2) * scale + 0.5);
      const v = Math.floor(31.5 + (y - (bottom + top) / 2) * scale + 0.5);
      const last = points[points.length - 1];
      if (!last || last[0] !== u || last[1] !== v) points.push([u, v]);
    }
    if (points.length) parts.push(simplify(points).map((p) => p.join(",")).join(" "));
  }
  return parts.join(" / ");
}

function decodeStrokes(text) {
  return text
    .split(" / ")
    .filter((s) => s.trim())
    .map((s) => s.trim().split(/\s+/).map((p) => p.split(",").map(Number)));
}

if (typeof module !== "undefined") module.exports = { encodeStrokes, decodeStrokes, simplify };
