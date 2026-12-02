// Shared utilities for the PCA/LDA teaching site
// Uses Plotly from CDN

const DATA_URL = "data/synthetic_intellect_10k.csv";

const FEATURES = [
  "iq",
  "years_education",
  "log_income",
  "working_memory",
  "processing_speed",
  "vocabulary",
  "spatial_reasoning",
  "academic_achievement",
  "openness_score"
];

const FEATURE_LABELS = {
  iq: "IQ",
  years_education: "Years of education",
  log_income: "Log income",
  working_memory: "Working memory",
  processing_speed: "Processing speed",
  vocabulary: "Vocabulary",
  spatial_reasoning: "Spatial reasoning",
  academic_achievement: "Academic achievement",
  openness_score: "Openness score"
};

// Simple CSV parser (handles quoted fields lightly)
function parseCSV(text) {
  const lines = text.trim().split(/\r?\n/);
  const headers = lines[0].split(",");
  const rows = [];
  for (let i = 1; i < lines.length; i++) {
    const cols = lines[i].split(",");
    if (cols.length < headers.length) continue;
    const obj = {};
    headers.forEach((h, j) => {
      let v = cols[j];
      if (v === "" || v === "nan" || v === "NaN") obj[h] = null;
      else if (!isNaN(v) && v.trim() !== "") obj[h] = +v;
      else obj[h] = v;
    });
    rows.push(obj);
  }
  return rows;
}

async function loadData() {
  const resp = await fetch(DATA_URL);
  if (!resp.ok) throw new Error("Could not load data CSV. Serve the docs folder via a local server or GitHub Pages.");
  const text = await resp.text();
  return parseCSV(text);
}

// Basic stats
function mean(arr) {
  const a = arr.filter(x => x != null && !isNaN(x));
  return a.length ? a.reduce((s, x) => s + x, 0) / a.length : NaN;
}
function std(arr) {
  const a = arr.filter(x => x != null && !isNaN(x));
  if (a.length < 2) return NaN;
  const m = mean(a);
  return Math.sqrt(a.reduce((s, x) => s + (x - m) ** 2, 0) / (a.length - 1));
}
function median(arr) {
  const a = arr.filter(x => x != null && !isNaN(x)).sort((x, y) => x - y);
  if (!a.length) return NaN;
  const mid = Math.floor(a.length / 2);
  return a.length % 2 ? a[mid] : (a[mid - 1] + a[mid]) / 2;
}

// Matrix helpers (small dimensions only – 9 features)
function transpose(A) {
  return A[0].map((_, j) => A.map(row => row[j]));
}
function matMul(A, B) {
  const m = A.length, n = B[0].length, p = B.length;
  const C = Array.from({ length: m }, () => Array(n).fill(0));
  for (let i = 0; i < m; i++)
    for (let j = 0; j < n; j++)
      for (let k = 0; k < p; k++)
        C[i][j] += A[i][k] * B[k][j];
  return C;
}
function covMatrix(X) {
  // X: n x p, already centered
  const n = X.length, p = X[0].length;
  const C = Array.from({ length: p }, () => Array(p).fill(0));
  for (let i = 0; i < p; i++) {
    for (let j = i; j < p; j++) {
      let s = 0;
      for (let k = 0; k < n; k++) s += X[k][i] * X[k][j];
      C[i][j] = C[j][i] = s / (n - 1);
    }
  }
  return C;
}

// Power iteration for top eigenvector (good enough for teaching demos)
function powerIteration(A, iters = 80) {
  const p = A.length;
  let v = Array.from({ length: p }, () => Math.random() - 0.5);
  let norm = Math.hypot(...v);
  v = v.map(x => x / norm);
  for (let t = 0; t < iters; t++) {
    const Av = A.map(row => row.reduce((s, aij, j) => s + aij * v[j], 0));
    norm = Math.hypot(...Av);
    v = Av.map(x => x / norm);
  }
  const Av = A.map(row => row.reduce((s, aij, j) => s + aij * v[j], 0));
  const lambda = v.reduce((s, vi, i) => s + vi * Av[i], 0);
  return { eigenvalue: lambda, eigenvector: v };
}

// Deflation to get successive components
function pcaComponents(X, k = 3) {
  // X centered n x p
  let A = covMatrix(X);
  const comps = [];
  for (let c = 0; c < k; c++) {
    const { eigenvalue, eigenvector } = powerIteration(A);
    comps.push({ eigenvalue, eigenvector });
    // Deflate
    for (let i = 0; i < A.length; i++)
      for (let j = 0; j < A.length; j++)
        A[i][j] -= eigenvalue * eigenvector[i] * eigenvector[j];
  }
  return comps;
}

// Standardise columns (z-score), ignore nulls by imputing mean first
function prepareMatrix(rows, featureList, { impute = "mean", scale = true } = {}) {
  const n = rows.length;
  const p = featureList.length;
  // Collect columns
  const cols = featureList.map(f => rows.map(r => r[f]));
  // Impute
  const means = cols.map(c => mean(c));
  const medians = cols.map(c => median(c));
  for (let j = 0; j < p; j++) {
    for (let i = 0; i < n; i++) {
      if (cols[j][i] == null || isNaN(cols[j][i])) {
        cols[j][i] = impute === "median" ? medians[j] : means[j];
      }
    }
  }
  // Optional scale
  if (scale) {
    const sds = cols.map(c => std(c) || 1);
    for (let j = 0; j < p; j++) {
      for (let i = 0; i < n; i++) {
        cols[j][i] = (cols[j][i] - means[j]) / sds[j];
      }
    }
  } else {
    // still center for PCA
    for (let j = 0; j < p; j++) {
      for (let i = 0; i < n; i++) {
        cols[j][i] = cols[j][i] - means[j];
      }
    }
  }
  // Return n x p
  const X = Array.from({ length: n }, (_, i) => cols.map(c => c[i]));
  return { X, means, featureList };
}

// Project onto first two components
function project(X, components) {
  return X.map(row => {
    return components.map(comp =>
      row.reduce((s, xj, j) => s + xj * comp.eigenvector[j], 0)
    );
  });
}

// Simple colour palette by region
const REGION_COLORS = {
  "East Asia": "#5b9cf5",
  "Europe": "#7c5cff",
  "North America": "#3ecf8e",
  "Oceania": "#f5a623",
  "Latin America": "#f56565",
  "South Asia": "#ed64a6",
  "Middle East": "#48bb78",
  "Middle East/North Africa": "#38b2ac",
  "Sub-Saharan Africa": "#ed8936",
  "Europe/Asia": "#9f7aea"
};

function regionColor(r) {
  return REGION_COLORS[r] || "#a0aec0";
}

// Convenience: sample for lighter plots
function sampleRows(rows, n = 1500) {
  if (rows.length <= n) return rows;
  const idx = new Set();
  while (idx.size < n) idx.add(Math.floor(Math.random() * rows.length));
  return [...idx].map(i => rows[i]);
}

console.log("utils.js loaded");
