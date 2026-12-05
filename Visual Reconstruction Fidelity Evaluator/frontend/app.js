const form = document.querySelector('#form');
const fileOriginal = document.querySelector('#original');
const fileRecon = document.querySelector('#reconstructions');
const previews = document.querySelector('#previews');
const progress = document.querySelector('#progress');
const bar = document.querySelector('#bar');
const stage = document.querySelector('#stage');
const status = document.querySelector('#status');
const results = document.querySelector('#results');
const imageExportStatus = document.querySelector('#image-export-status');

fileRecon.addEventListener('change', () => {
  previews.replaceChildren();
  for (const file of fileRecon.files) {
    const card = document.createElement('div'); card.className = 'preview';
    const img = document.createElement('img'); img.src = URL.createObjectURL(file);
    const label = document.createElement('small'); label.textContent = file.name;
    card.append(img, label); previews.append(card);
  }
});

const esc = value => String(value ?? '').replace(/[&<>"']/g, char =>
  ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[char]));
const fmt = value => value == null ? 'Unavailable' : `${Number(value).toFixed(2)}%`;

function stageView(title, leftLabel, leftImage, rightLabel, rightImage) {
  return `<div class="stage-card"><b>${title}</b><div class="pair">
    <div><div class="caption">${leftLabel}</div>${leftImage ? `<img src="${leftImage}">` : ''}</div>
    <div><div class="caption">${rightLabel}</div>${rightImage ? `<img src="${rightImage}">` : ''}</div>
  </div></div>`;
}

function singleView(title, image) {
  return `<div class="stage-card"><b>${title}</b>${image ? `<img style="width:100%;max-height:210px;object-fit:contain" src="${image}">` : ''}</div>`;
}

function diagnostics(row) {
  const semantic = row.semantic || {}, rgb = row.rgb || {}, structural = row.structural || {};
  return `<div class="stage-card diagnostics"><b>Diagnostics</b>
    <div>RGB mean distance: ${Number(rgb.mean_rgb_distance ?? 0).toFixed(3)} / ${Number(rgb.maximum_rgb_distance ?? 0).toFixed(3)} maximum</div>
    <div>RGB score: ${fmt(rgb.score)} · ${esc(rgb.evaluation_resolution)} canvas · ${esc(rgb.grid)}×${esc(rgb.grid)} groups</div>
    <div>Strict structural IoU: ${fmt(structural.strict_iou)}</div>
    <div>Tolerant structural similarity: ${fmt(structural.tolerant_similarity)} · radius ${esc(structural.tolerance_radius_pixels)} px</div>
    <div>Semantic detections: ${semantic.original_detections?.length ?? 0} original, ${semantic.reconstruction_detections?.length ?? 0} reconstruction.</div>
    <div>Matched objects: ${semantic.matches?.length ?? 0}</div>
    <div>Overall status: ${esc(row.overall?.status)}</div>
    ${semantic.error ? `<div>${esc(semantic.error)}</div>` : ''}
    ${row.error ? `<div>Error: ${esc(row.error)}</div>` : ''}</div>`;
}

function render(data) {
  const rows = data.rows;
  document.querySelector('#table-wrap').innerHTML = `<div class="table-scroll"><table>
    <thead><tr><th>Image / generation</th><th>RGB</th><th>Structural (tolerant)</th><th>Semantic</th><th>Overall</th><th>Status</th><th>Time</th></tr></thead>
    <tbody>${rows.map(row => `<tr><td>${esc(row.image_id)} / ${esc(row.generation)}</td><td class="score">${fmt(row.rgb?.score)}</td>
      <td>${fmt(row.structural?.score)}<br><small>Strict IoU ${fmt(row.structural?.strict_iou)}</small></td><td>${fmt(row.semantic?.score)}</td>
      <td><b>${fmt(row.overall?.score)}</b></td><td>${esc(row.overall?.status)}${row.semantic?.error ? `<br><small>${esc(row.semantic.error)}</small>` : ''}</td>
      <td>${Number(row.seconds || 0).toFixed(2)} s</td></tr>`).join('')}</tbody></table></div>`;

  document.querySelector('#details').innerHTML = rows.map(row => {
    const vis = row.visualizations || {};
    return `<article class="result-card"><h3>${esc(row.filename)} · generation ${esc(row.generation)}</h3><div class="stages">
      ${stageView('Input images', 'Original', vis.original, 'Reconstruction', vis.reconstruction)}
      ${stageView(`RGB pixel groups (${row.rgb?.grid || ''}×${row.rgb?.grid || ''})`, 'Original', vis.rgb_original, 'Reconstruction', vis.rgb_reconstruction)}
      ${singleView('RGB absolute channel difference', vis.rgb_comparison)}
      ${stageView('Structural normalized grayscale', 'Original', vis.gray_original, 'Reconstruction', vis.gray_reconstruction)}
      ${stageView('Structural binary edge maps', 'Original', vis.binary_original, 'Reconstruction', vis.binary_reconstruction)}
      ${stageView(`Distance to opposite edge map (r=${row.structural?.tolerance_radius_pixels ?? ''} px)`, 'Original → reconstruction', vis.distance_original_to_reconstruction, 'Reconstruction → original', vis.distance_reconstruction_to_original)}
      ${stageView('Canny edge detail', 'Original', vis.edges_original, 'Reconstruction', vis.edges_reconstruction)}
      ${stageView('YOLO detections', 'Original', vis.semantic_original, 'Reconstruction', vis.semantic_reconstruction)}
      ${diagnostics(row)}</div></article>`;
  }).join('');
  results.hidden = false;
}

document.querySelector('#export-images').addEventListener('click', async () => {
  const download = document.querySelector('#export');
  const match = download.href.match(/\/api\/evaluations\/([^/]+)\/export$/);
  if (!match) return;
  const button = document.querySelector('#export-images');
  button.disabled = true; imageExportStatus.hidden = false; imageExportStatus.textContent = 'Saving PNG files…';
  try {
    const response = await fetch(`/api/evaluations/${match[1]}/export-images`, {method:'POST'});
    const data = await response.json();
    if (!response.ok) throw new Error(data.detail || 'Image export failed');
    imageExportStatus.textContent = `Saved ${data.count} PNG files to ${data.directory}`;
  } catch (error) {
    imageExportStatus.textContent = `Image export failed: ${error.message}`;
  } finally { button.disabled = false; }
});

form.addEventListener('submit', async event => {
  event.preventDefault();
  if (!fileOriginal.files[0] || !fileRecon.files.length) return;
  const button = document.querySelector('#start'); button.disabled = true;
  results.hidden = true; progress.hidden = false; bar.value = 0;
  stage.textContent = 'Uploading images'; status.textContent = 'Preparing evaluation…';
  const metadata = {};
  for (const key of ['image_id', 'category', 'descriptive_model', 'generative_model']) metadata[key] = form.elements[key].value.trim();
  const body = new FormData(); body.append('original', fileOriginal.files[0]);
  for (const file of fileRecon.files) body.append('reconstructions', file);
  body.append('metadata', JSON.stringify(metadata)); body.append('rgb_grid', form.elements.rgb_grid.value);
  body.append('structural_tolerance_radius', form.elements.structural_radius.value);
  try {
    const started = await fetch('/api/evaluations', {method:'POST', body});
    if (!started.ok) throw new Error(await started.text());
    const {job_id} = await started.json();
    document.querySelector('#export').href = `/api/evaluations/${job_id}/export`;
    while (true) {
      await new Promise(resolve => setTimeout(resolve, 700));
      const response = await fetch(`/api/evaluations/${job_id}`); const job = await response.json();
      bar.value = job.progress || 0; stage.textContent = job.stage || '';
      status.textContent = `${job.status}${job.current ? ` · ${job.current}` : ''}${job.total ? ` · ${job.completed || 0}/${job.total}` : ''}`;
      if (job.status === 'complete') { render(job.result); break; }
      if (job.status === 'error') throw new Error(job.error || 'Evaluation failed');
    }
  } catch (error) { status.textContent = `Error: ${error.message}`; }
  finally { button.disabled = false; }
});
