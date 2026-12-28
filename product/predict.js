// MAT_05 offline inference. Mirrors portable.record and model.features.
(function (root) {
  "use strict";

  const elements = ["Yb", "Nd", "Er"];
  const levels = [2, 24, 34];
  const sum = xs => xs.reduce((a, b) => a + b, 0);

  function shells(layers) {
    if (!Array.isArray(layers) || layers.length < 1 || layers.length > 5) {
      throw new RangeError("Expected 1 to 5 layers");
    }
    let previous = 0;
    return layers.map(layer => {
      const r = Number(layer.radius);
      const inner = previous;
      if (!Number.isFinite(r) || r <= inner) {
        throw new RangeError("Expected strictly increasing, positive radii");
      }
      previous = r;
      const v = (4 * Math.PI / 3) * (r ** 3 - inner ** 3);
      const c = elements.map(e => Number(layer[e] ?? 0));
      if (!c.every(x => x >= 0 && x <= 1)) {
        throw new RangeError("Expected a dopant fraction in [0, 1]");
      }
      return {r, inner, v, c};
    });
  }

  function candidates(rows) {
    const outer = rows[rows.length - 1].r;
    const mid = rows.map(s => (s.r + s.inner) / (2 * outer));
    const totals = [], maxima = [], center = [], spread = [];
    for (let i = 0; i < elements.length; i++) {
      const amount = rows.map(s => s.c[i] * s.v);
      const total = sum(amount);
      totals.push(total);
      maxima.push(Math.max(...amount));
      const fraction = amount.map(a => a / Math.max(total, 1e-12));
      const mean = sum(mid.map((m, k) => m * fraction[k]));
      center.push(mean);
      spread.push(sum(mid.map((m, k) => (m - mean) ** 2 * fraction[k])));
    }

    const overlap = [], boundaries = [];
    for (const [i, j] of [[0, 1], [0, 2], [1, 2]]) {
      const same = rows.map(s => s.c[i] * s.c[j] * s.v);
      const cross = rows.slice(0, -1).map((s, k) => {
        const next = rows[k + 1].c;
        return (s.c[i] * next[j] + s.c[j] * next[i]) * s.r ** 2;
      });
      overlap.push(sum(same), Math.max(...same));
      boundaries.push(sum(cross), Math.max(0, ...cross));
    }
    return {loading: totals.concat(maxima), overlap, interface: boundaries,
            radial: center.concat(spread)};
  }

  function features(layers, policy) {
    const rows = shells(layers);
    const total = sum(rows.map(s => s.v));
    const f = [], concentrations = [0, 0, 0];
    rows.forEach(({r, inner, v, c}, i) => {
      const share = total > 0 ? v / total : 0;
      f.push(1, r / 100, (r - inner) / 100, v / 1e6, share);
      c.forEach((x, j) => {
        // record() uses the same fraction in both concentration fields.
        f.push(x, x, share * x);
        concentrations[j] += share * x;
      });
      f.push((levels[i] ?? 0) / 10);
    });
    while (f.length < 5 * 15) f.push(0);
    f.push(rows.length / 5, Math.log1p(rows[rows.length - 1].r),
           total / 1e6, Math.sqrt(total / Math.PI), ...concentrations);
    if (policy.length) {
      const blocks = candidates(rows);
      for (const key of policy) f.push(...blocks[key]);
    }
    return f.map(x => Number.isFinite(x) ? x : 0);
  }

  function predictVector(data, x) {
    if (x.length !== data.nfeat) throw new RangeError("Feature width mismatch");
    // Ordinary GBR casts inputs to float32. Histogram trees compare doubles.
    const single = Float32Array.from(x);
    let result = 0;
    for (const model of data.models) {
      const values = model.kind === "gbr" ? single : x;
      let score = model.base;
      for (let node of model.trees) {
        while (Array.isArray(node)) {
          node = values[node[0]] <= node[1] ? node[2] : node[3];
        }
        score += model.rate * node;
      }
      result += model.weight * (model.exp ? Math.exp(score) : score);
    }
    return result;
  }

  root.predictVector = predictVector;
  root.makePredictor = data => layers => predictVector(data, features(layers, data.policy));
})(typeof window === "undefined" ? globalThis : window);
