import { VIRIDIS } from './viridis.js';

const status = document.querySelector('#status');
const stepControl = document.querySelector('#step');
const colormap = document.querySelector('#colormap');
const layerControl = document.querySelector('#layer');
const tokenControl = document.querySelector('#token');
const scalarCanvas = document.createElement('canvas');
const scalarContext = scalarCanvas.getContext('2d', { willReadFrequently: true });
const base = new URL('../export/', import.meta.url);
const images = new Map();
let scene;

async function loadImage(file) {
  const image = new Image();
  image.src = new URL(file, base);
  await image.decode();
  images.set(file, image);
}

function tileRect(atlas, index) {
  return [(index % atlas.columns) * atlas.tile_width,
    Math.floor(index / atlas.columns) * atlas.tile_height, atlas.tile_width, atlas.tile_height];
}

function drawTile(canvas, atlas, index, scalar) {
  const [x, y, width, height] = tileRect(atlas, index);
  canvas.width = width;
  canvas.height = height;
  const context = canvas.getContext('2d');
  context.imageSmoothingEnabled = false;
  if (!scalar) {
    context.drawImage(images.get(atlas.file), x, y, width, height, 0, 0, width, height);
    return;
  }
  scalarCanvas.width = width;
  scalarCanvas.height = height;
  scalarContext.drawImage(images.get(atlas.file), x, y, width, height, 0, 0, width, height);
  const pixels = scalarContext.getImageData(0, 0, width, height);
  if (colormap.value === 'viridis') {
    for (let index = 0; index < pixels.data.length; index += 4) {
      const color = VIRIDIS[pixels.data[index]];
      pixels.data[index] = color[0];
      pixels.data[index + 1] = color[1];
      pixels.data[index + 2] = color[2];
    }
  }
  context.putImageData(pixels, 0, 0);
}

function draw() {
  const step = Number(stepControl.value);
  const record = scene.metadata.steps?.[step];
  let label = `${step + 1} / ${scene.frame_count}`;
  if (record && typeof record === 'object') {
    label = `Step ${record.inference_step} · evaluation ${record.evaluation} / ${scene.frame_count}`;
    if (record.timestep !== undefined) label += ` · t = ${record.timestep}`;
    if (record.startup_correction) label += ' · startup correction';
  }
  document.querySelector('#step-label').textContent = label;
  drawTile(document.querySelector('#x0'), scene.x0.atlas, step, false);
  for (const slab of scene.slabs) {
    drawTile(document.querySelector(`[data-slab="${slab.id}"]`), slab.atlas, step, true);
  }
  const attention = scene.attention[Number(layerControl.value)];
  if (attention) {
    const index = step * attention.token_count + Number(tokenControl.value);
    drawTile(document.querySelector('#attention'), attention.atlas, index, true);
  }
}

try {
  const response = await fetch(new URL('scene.json', base));
  if (!response.ok) throw new Error('The export bundle is unavailable.');
  scene = await response.json();
  document.querySelector('#prompt').textContent = scene.metadata.prompt || '';
  for (const slab of scene.slabs) {
    const figure = document.createElement('figure');
    const canvas = document.createElement('canvas');
    canvas.dataset.slab = slab.id;
    const caption = document.createElement('figcaption');
    caption.textContent = slab.name;
    const details = document.createElement('small');
    details.textContent = `${slab.resolution} × ${slab.resolution} · ${slab.channels} channels · ${slab.value_range.map(v => v.toPrecision(3)).join(' to ')}`;
    caption.append(details);
    figure.append(canvas, caption);
    document.querySelector('#slabs').append(figure);
  }
  const files = [...scene.slabs.map(slab => slab.atlas.file), scene.x0.atlas.file,
    ...scene.attention.map(layer => layer.atlas.file)];
  await Promise.all([...new Set(files)].map(loadImage));
  for (const [index, layer] of scene.attention.entries()) {
    layerControl.add(new Option(layer.module, String(index)));
  }
  for (const [index, token] of (scene.metadata.tokens || []).entries()) {
    const text = typeof token === 'string' ? token : token.text || token.token || String(token.id || index);
    tokenControl.add(new Option(`${index}: ${text}`, String(index)));
  }
  stepControl.max = scene.frame_count - 1;
  stepControl.addEventListener('input', draw);
  colormap.addEventListener('change', draw);
  layerControl.addEventListener('change', draw);
  tokenControl.addEventListener('change', draw);
  const inferenceSteps = scene.metadata.requested_steps;
  const frameLabel = inferenceSteps ? `${inferenceSteps} inference steps · ${scene.frame_count} evaluations` : `${scene.frame_count} evaluations`;
  status.textContent = `${frameLabel} · ${scene.slabs.length} slabs · ${scene.cross_attention_transformer_count} cross-attention transformers`;
  draw();
} catch (error) {
  status.textContent = error.message;
}
