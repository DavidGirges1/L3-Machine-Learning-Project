const SIZE = 128;
const CELL_SIZE = 16;
const CELLS = SIZE / CELL_SIZE;
const ORIENTATIONS = 9;
const HISTOGRAM_BINS = 16;

function sinc(value) {
  if (value === 0) return 1;
  const angle = Math.PI * value;
  return Math.sin(angle) / angle;
}

function lanczosWeights(length) {
  const scale = length / SIZE;
  const filterScale = Math.max(1, scale);
  const support = 3 * filterScale;
  return Array.from({ length: SIZE }, (_, index) => {
    const center = (index + 0.5) * scale;
    const start = Math.max(0, Math.trunc(center - support + 0.5));
    const end = Math.min(length, Math.trunc(center + support + 0.5));
    let sum = 0;
    const weights = Array.from({ length: end - start }, (_, offset) => {
      const distance = (start + offset + 0.5 - center) / filterScale;
      const weight = Math.abs(distance) < 3 ? sinc(distance) * sinc(distance / 3) : 0;
      sum += weight;
      return weight;
    });
    return { start, weights: weights.map(weight => Math.round(weight / sum * 2 ** 22)) };
  });
}

function quantize(value) {
  return Math.max(0, Math.min(255, Math.floor(value / 2 ** 22 + 0.5)));
}

// Lanczos with an 8-bit intermediate, matching the predictor's two-pass resize.
export function resizeRgb(rgba, width, height) {
  const horizontal = lanczosWeights(width);
  const vertical = lanczosWeights(height);
  const intermediate = new Uint8Array(height * SIZE * 3);
  const resized = new Uint8Array(SIZE * SIZE * 3);
  for (let row = 0; row < height; row++) {
    for (let column = 0; column < SIZE; column++) {
      const { start, weights } = horizontal[column];
      for (let channel = 0; channel < 3; channel++) {
        let sum = 0;
        for (let i = 0; i < weights.length; i++) {
          sum += rgba[(row * width + start + i) * 4 + channel] * weights[i];
        }
        intermediate[(row * SIZE + column) * 3 + channel] = quantize(sum);
      }
    }
  }
  for (let row = 0; row < SIZE; row++) {
    const { start, weights } = vertical[row];
    for (let column = 0; column < SIZE; column++) {
      for (let channel = 0; channel < 3; channel++) {
        let sum = 0;
        for (let i = 0; i < weights.length; i++) {
          sum += intermediate[((start + i) * SIZE + column) * 3 + channel] * weights[i];
        }
        resized[(row * SIZE + column) * 3 + channel] = quantize(sum);
      }
    }
  }
  return resized;
}

function l2Norm(values) {
  return Math.sqrt(values.reduce((sum, value) => sum + value * value, 1e-10));
}

export function extractFeatures(rgb) {
  const grayscale = new Float32Array(SIZE * SIZE);
  const histogram = new Float32Array(3 * HISTOGRAM_BINS);
  for (let index = 0; index < grayscale.length; index++) {
    const offset = index * 3;
    grayscale[index] = (0.2125 * rgb[offset] + 0.7154 * rgb[offset + 1] + 0.0721 * rgb[offset + 2]) / 255;
    for (let channel = 0; channel < 3; channel++) {
      const bin = Math.floor(rgb[offset + channel] / 16);
      histogram[channel * HISTOGRAM_BINS + bin]++;
    }
  }

  const cells = new Float32Array(CELLS * CELLS * ORIENTATIONS);
  for (let row = 0; row < SIZE; row++) {
    for (let column = 0; column < SIZE; column++) {
      const index = row * SIZE + column;
      const dy = row === 0 || row === SIZE - 1 ? 0 : Math.fround(grayscale[index + SIZE] - grayscale[index - SIZE]);
      const dx = column === 0 || column === SIZE - 1 ? 0 : Math.fround(grayscale[index + 1] - grayscale[index - 1]);
      const degrees = (Math.atan2(dy, dx) * 180 / Math.PI + 180) % 180;
      const bin = Math.min(ORIENTATIONS - 1, Math.floor(degrees / 20));
      const cell = Math.floor(row / CELL_SIZE) * CELLS + Math.floor(column / CELL_SIZE);
      cells[cell * ORIENTATIONS + bin] += Math.hypot(dy, dx);
    }
  }

  const features = [];
  for (let row = 0; row < CELLS - 1; row++) {
    for (let column = 0; column < CELLS - 1; column++) {
      const block = [];
      for (let dy = 0; dy < 2; dy++) {
        for (let dx = 0; dx < 2; dx++) {
          const offset = ((row + dy) * CELLS + column + dx) * ORIENTATIONS;
          for (let bin = 0; bin < ORIENTATIONS; bin++) {
            block.push(cells[offset + bin] / (CELL_SIZE * CELL_SIZE));
          }
        }
      }
      const firstNorm = l2Norm(block);
      const clipped = block.map(value => Math.min(value / firstNorm, 0.2));
      const secondNorm = l2Norm(clipped);
      features.push(...clipped.map(value => value / secondNorm));
    }
  }
  for (const count of histogram) features.push(count / (SIZE * SIZE));
  return Float32Array.from(features);
}

export function classifyPixels(rgb, model) {
  const features = extractFeatures(rgb);
  let bestScore = -Infinity;
  let bestClass;
  for (const [index, coefficients] of model.coefficients.entries()) {
    if (coefficients.length !== features.length) throw new Error("Unexpected model feature count.");
    let score = model.intercepts[index];
    for (let feature = 0; feature < features.length; feature++) {
      score += coefficients[feature] * features[feature];
    }
    if (score > bestScore) {
      bestScore = score;
      bestClass = model.classes[index];
    }
  }
  if (!bestClass) throw new Error("The model has no readable classes.");
  return bestClass;
}
