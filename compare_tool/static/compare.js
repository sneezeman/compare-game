// Compare Game — Frontend Logic

// The server's error text when it sent one, else the HTTP status.
async function serverError(resp) {
    try {
        const data = await resp.json();
        if (data && data.error) return data.error;
    } catch (e) { /* body is not JSON */ }
    return `Server error: ${resp.status}`;
}

// Safe in element text and in quoted attributes.
function escapeHtml(str) {
    return String(str ?? '').replace(/[&<>"']/g, c => ({
        '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;',
    })[c]);
}

const state = {
    // Multi-select: [{expId, filename, numEpochs, width, height}, ...]
    selected: [],
    roi: null,  // single ROI string "x,y,w,h" applied to all GIFs
    rO: 0.5,
    // Tournament
    sessionId: null,
    currentPair: null,
    showingSide: 'left',
    metricsA: null,
    metricsB: null,
    spaceCount: 0,
    spaceTimer: null,
    submitting: false,
    // Cross-view background computation job id
    crossViewJobId: null,
    // Top-right label corner (server-supplied) {x, y, w, h} to mask out of ROI
    roiExclusion: null,
    // Internal
    _roiMouseDown: null,
    _roiMouseMove: null,
    _roiMouseUp: null,
};

// =========================================================================
// Utilities
// =========================================================================

function formatDirName(dirPath) {
    // Parse naming convention:
    // Training tile: YY031A_HT_100nm_T000_0001_rec_
    // Finetuning:    YY031A_HT_100nm_T001_0001_rec__from_YY031A_HT_100nm_T000_0001_rec__140
    const name = dirPath.split('/').pop() || dirPath;

    const ftMatch = name.match(/(.+?)_(T\d+)(?:_\d+)?_rec__from_(.+?)_(T\d+)(?:_\d+)?_rec__(\d+)/);
    if (ftMatch) {
        const [, sample, tomo, , srcTomo, srcEpoch] = ftMatch;
        return `<span class="dir-tomo">${escapeHtml(tomo)}</span> <span class="dir-arrow">\u2190</span> <span class="dir-src">${escapeHtml(srcTomo)}@${escapeHtml(srcEpoch)}</span> <span class="dir-sample">${escapeHtml(sample)}</span>`;
    }

    const trainMatch = name.match(/(.+?)_(T\d+)(?:_\d+)?_rec_?$/);
    if (trainMatch) {
        const [, sample, tomo] = trainMatch;
        return `<span class="dir-tomo">${escapeHtml(tomo)}</span> <span class="dir-type">training</span> <span class="dir-sample">${escapeHtml(sample)}</span>`;
    }

    return escapeHtml(dirPath);
}

function shortExpLabel(filename) {
    // Extract a readable tile label from a full path like
    // 'ls3639/NM0029/finetune/NM0029_HT_100nm_T008_0001_rec__from_..._T000_0001_rec__140/all_epochs_view1_141-150.gif'
    // -> 'T008←T000@140 view1'
    const parts = filename.replace(/\\/g, '/').split('/');
    const gifName = parts[parts.length - 1] || filename;
    const dirName = parts.length >= 2 ? parts[parts.length - 2] : '';

    const vm = gifName.match(/view(\d+)/);
    const view = vm ? ` view${vm[1]}` : '';

    const ft = dirName.match(/_?(T\d+)(?:_\d+)?_rec__from_.+?_(T\d+)(?:_\d+)?_rec__(\d+)/);
    if (ft) return `${ft[1]}←${ft[2]}@${ft[3]}${view}`;

    const tr = dirName.match(/_?(T\d+)(?:_\d+)?_rec_?$/);
    if (tr) return `${tr[1]}${view}`;

    return gifName;
}

function formatIsoDate(iso) {
    // Turn '2026-04-14T18:58:41.123' into '2026/04/14 18:58'
    if (!iso) return '';
    const d = new Date(iso);
    if (isNaN(d)) return iso;
    const pad = n => String(n).padStart(2, '0');
    return `${d.getFullYear()}/${pad(d.getMonth() + 1)}/${pad(d.getDate())} ${pad(d.getHours())}:${pad(d.getMinutes())}`;
}

function metricColor(t) {
    // t in [0, 1]: 0 = worst (red), 1 = best (green)
    t = Math.max(0, Math.min(1, t));
    let r, g, b;
    if (t < 0.5) {
        const s = t * 2;
        r = 255;
        g = Math.round(100 + 155 * s);
        b = 68;
    } else {
        const s = (t - 0.5) * 2;
        r = Math.round(255 - 187 * s);
        g = Math.round(255 - 34 * s);
        b = 68;
    }
    return `rgb(${r},${g},${b})`;
}

// =========================================================================
// Phase management
// =========================================================================

function showPhase(phase) {
    document.querySelectorAll('.phase').forEach(el => el.classList.remove('active'));
    document.getElementById(`phase-${phase}`).classList.add('active');
}

// =========================================================================
// Phase 1: Upload & Selection
// =========================================================================

function initUpload() {
    loadPreloaded();
    loadPastResults();
}

async function loadPreloaded() {
    try {
        const resp = await fetch('/api/experiments');
        if (!resp.ok) return;
        const data = await resp.json();
        const section = document.getElementById('preloaded-section');
        const list = document.getElementById('preloaded-list');

        if (data.experiments.length === 0) {
            section.style.display = 'none';
            return;
        }

        section.style.display = 'block';
        list.innerHTML = '';

        // Build a 2-level folder tree: level 1 = first path segment (proposal,
        // e.g. ls3639), level 2 = second segment (sub-dataset, e.g. NM0024).
        // Below the two folder levels, each experiment directory holds its
        // view GIFs. Only the first two path levels become nested folders.
        const tree = {};
        data.experiments.forEach(exp => {
            const parts = exp.filename.split('/');
            const viewFile = parts.pop();
            const expDir = parts.join('/') || '.';
            const l1 = parts[0] || '.';
            const l2 = parts.length > 1 ? parts[1] : '';
            (tree[l1] ??= {});
            (tree[l1][l2] ??= {});
            (tree[l1][l2][expDir] ??= []).push({ ...exp, viewFile });
        });

        list.innerHTML = '';
        _folderSeq = 0;

        Object.keys(tree).sort().forEach(l1 => {
            const l1Folder = makeFolder(escapeHtml(l1), '');
            Object.keys(tree[l1]).sort().forEach(l2 => {
                // Shallow paths (no second segment) hang experiments off level 1.
                const l2Folder = l2 ? makeFolder(escapeHtml(l2), '') : null;
                const expParent = l2Folder ? l2Folder.contents : l1Folder.contents;
                const expDirs = Object.keys(tree[l1][l2]).sort();
                const byTarget = groupFinetunesByTarget(expDirs);
                expDirs.forEach(expDir => {
                    // A tile finetuned from several sources is shown once, at its first source.
                    const ft = parseFinetuneDir(expDir);
                    const siblings = ft ? byTarget[ft.target] : null;
                    if (siblings && siblings.length > 1) {
                        if (siblings[0] === expDir) {
                            expParent.appendChild(makeTargetGroup(ft, siblings, tree[l1][l2]));
                        }
                        return;
                    }
                    const exps = tree[l1][l2][expDir]
                        .sort((a, b) => a.viewFile.localeCompare(b.viewFile));
                    const expFolder = makeFolder(formatDirName(expDir), expDir);
                    exps.forEach(exp => expFolder.contents.appendChild(makeExpItem(exp)));
                    // Auto-collapse experiments that already have results.
                    if (exps.some(e => e.has_results)) collapseFolder(expFolder);
                    expParent.appendChild(expFolder.group);
                });
                if (l2Folder) l1Folder.contents.appendChild(l2Folder.group);
            });
            list.appendChild(l1Folder.group);
        });

        refreshAllFolders();

        updateStartButton();
        list.addEventListener('change', (e) => {
            if (e.target.classList.contains('exp-checkbox')) {
                refreshAllFolders();
            }
            updateStartButton();
        });
    } catch (e) {
        // ignore
    }
}

let _folderSeq = 0;

const _TILE_RE = /(?:^|_)(T\d+)(?:_|$)/;

// '<target>_from_<source>_<epoch>' (as submit_train.sh names it) -> parts, or null.
function parseFinetuneDir(expDir) {
    const name = expDir.split('/').pop() || expDir;
    const m = name.match(/^(.+?)_from_(.+)_(\d+)$/);
    if (!m) return null;
    const tile = meta => (meta.match(_TILE_RE) || [, meta])[1];
    return { target: m[1], targetTile: tile(m[1]), sourceTile: tile(m[2]), epoch: m[3] };
}

// target metadata -> finetune dirs that train it, in the given order.
function groupFinetunesByTarget(expDirs) {
    const groups = {};
    expDirs.forEach(d => {
        const ft = parseFinetuneDir(d);
        if (ft) (groups[ft.target] ??= []).push(d);
    });
    return groups;
}

// One target tile finetuned from several sources: tile -> view -> one GIF per source.
function makeTargetGroup(ft, dirs, expsByDir) {
    const sources = dirs.map(d => {
        const p = parseFinetuneDir(d);
        return `${p.sourceTile}@${p.epoch}`;
    });
    const folder = makeFolder(
        `<span class="dir-tomo">${escapeHtml(ft.targetTile)}</span> `
        + `<span class="dir-type">finetuned from ${escapeHtml(sources.join(', '))}</span>`,
        ft.target);

    const byView = {};
    dirs.forEach(d => expsByDir[d].forEach(exp => {
        const view = (exp.viewFile.match(/view\d+/) || [exp.viewFile])[0];
        (byView[view] ??= []).push(exp);
    }));
    Object.keys(byView).sort().forEach(view => {
        const viewFolder = makeFolder(escapeHtml(view), '', { clickSelects: true });
        byView[view].forEach(exp =>
            viewFolder.contents.appendChild(makeExpItem(exp, shortExpLabel(exp.filename).replace(/ view\d+$/, ''))));
        folder.contents.appendChild(viewFolder.group);
    });

    // One finished view is enough to choose the epoch for this tile.
    if (Object.values(byView).some(exps => exps.every(e => e.has_results))) collapseFolder(folder);
    return folder.group;
}

// Create a collapsible folder; returns {group, contents}. The folder checkbox
// cascades down to every .exp-checkbox nested inside (any depth); ancestor
// folders re-sync via refreshAllFolders() on any change. `label` is raw HTML
// (callers pass escapeHtml(...) for plain text, or formatDirName(...) markup).
// With clickSelects, clicking the name checks every GIF inside instead of collapsing.
function makeFolder(label, rawPath, { clickSelects = false } = {}) {
    const id = 'dir-' + (_folderSeq++);
    const group = document.createElement('div');
    group.className = 'dir-group';
    const header = document.createElement('div');
    header.className = 'dir-header';
    header.innerHTML = `
        <span class="dir-toggle" onclick="toggleDir('${id}')">&#9660;</span>
        <label class="checkbox-label">
            <input type="checkbox" class="dir-checkbox"
                   onchange="toggleDirCheckboxes('${id}', this.checked)">
        </label>
        <span class="dir-name" onclick="${clickSelects ? 'selectDir' : 'toggleDir'}('${id}')"
              ${clickSelects ? 'title="Select all GIFs of this view"' : ''}>${label}</span>
        ${rawPath ? `<span class="dir-raw-path">${escapeHtml(rawPath)}</span>` : ''}
    `;
    const contents = document.createElement('div');
    contents.className = 'dir-contents';
    contents.id = id;
    group.appendChild(header);
    group.appendChild(contents);
    return { group, contents };
}

// One selectable view-GIF row; `label` replaces the file name when given.
function makeExpItem(exp, label = null) {
    const doneBadge = exp.has_results
        ? `<span class="done-badge">${exp.done_by ? 'done by ' + escapeHtml(exp.done_by) : 'done'}</span>`
        : '';
    const div = document.createElement('div');
    div.className = 'upload-item' + (exp.has_results ? ' upload-item-done' : '');
    div.innerHTML = `
        <label class="checkbox-label">
            <input type="checkbox" class="exp-checkbox" data-exp-id="${escapeHtml(exp.exp_id)}"
                   data-num-epochs="${exp.num_epochs}" data-width="${exp.width}"
                   data-height="${exp.height}" data-filename="${escapeHtml(exp.filename)}">
        </label>
        <div class="exp-info-text">
            <span class="filename" title="${escapeHtml(exp.filename)}">${escapeHtml(label || exp.viewFile)} ${doneBadge}</span>
            <span class="info">${exp.num_epochs} epochs, ${exp.width}x${exp.height}</span>
        </div>
    `;
    return div;
}

function collapseFolder(folder) {
    folder.contents.classList.add('collapsed');
    folder.group.querySelector('.dir-toggle').innerHTML = '&#9654;';
}

// Recompute one folder's checkbox (checked / indeterminate) from the
// .exp-checkboxes nested anywhere inside it.
function refreshFolderCheckbox(group) {
    const contents = group.querySelector(':scope > .dir-contents');
    const dirCb = group.querySelector(':scope > .dir-header .dir-checkbox');
    if (!contents || !dirCb) return;
    const total = contents.querySelectorAll('.exp-checkbox').length;
    const checked = contents.querySelectorAll('.exp-checkbox:checked').length;
    dirCb.checked = total > 0 && checked === total;
    dirCb.indeterminate = checked > 0 && checked < total;
}

function refreshAllFolders() {
    document.querySelectorAll('#preloaded-list .dir-group').forEach(refreshFolderCheckbox);
}

// Export eval sheet (CSV) or sbatch script (.sh) for the checked experiments,
// or for all processed finetuning results when nothing is checked.
async function exportEval(kind) {
    const expIds = Array.from(document.querySelectorAll('.exp-checkbox:checked'))
        .map(cb => cb.dataset.expId);
    const endpoint = kind === 'sheet' ? 'eval-sheet' : 'eval-script';
    const fname = kind === 'sheet' ? 'eval_selection.csv' : 'eval_selection.sh';
    try {
        const resp = await fetch(`/api/export/${endpoint}`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ exp_ids: expIds }),
        });
        if (!resp.ok) {
            alert(`Export failed: ${await serverError(resp)}`);
            return;
        }
        const blob = await resp.blob();
        const url = URL.createObjectURL(blob);
        const a = document.createElement('a');
        a.href = url;
        a.download = fname;
        document.body.appendChild(a);
        a.click();
        a.remove();
        URL.revokeObjectURL(url);
    } catch (e) {
        alert('Export error: ' + e.message);
    }
}

function togglePastResults() {
    const list = document.getElementById('past-results-list');
    const toggle = document.getElementById('past-results-toggle');
    if (list.style.display === 'none') {
        list.style.display = 'block';
        toggle.innerHTML = '&#9660;';
        // Refresh on expand — results may have changed since page load
        loadPastResults();
    } else {
        list.style.display = 'none';
        toggle.innerHTML = '&#9654;';
    }
}

function toggleDir(dirId) {
    const contents = document.getElementById(dirId);
    const toggle = contents.parentElement.querySelector('.dir-toggle');
    if (contents.classList.contains('collapsed')) {
        contents.classList.remove('collapsed');
        toggle.innerHTML = '&#9660;';
    } else {
        contents.classList.add('collapsed');
        toggle.innerHTML = '&#9654;';
    }
}

// Check every GIF in a folder, or uncheck them all when all are already checked.
function selectDir(dirId) {
    const boxes = [...document.getElementById(dirId).querySelectorAll('.exp-checkbox')];
    toggleDirCheckboxes(dirId, !boxes.every(cb => cb.checked));
}

// A folder checkbox cascades to every nested .exp-checkbox, then all folder
// checkboxes (this one, its descendants, and its ancestors) re-sync.
function toggleDirCheckboxes(dirId, checked) {
    const contents = document.getElementById(dirId);
    contents.querySelectorAll('.exp-checkbox').forEach(cb => { cb.checked = checked; });
    refreshAllFolders();
    updateStartButton();
}

async function loadPastResults() {
    try {
        const resp = await fetch('/api/past-results');
        if (!resp.ok) return;
        const data = await resp.json();
        const section = document.getElementById('past-results-section');
        const list = document.getElementById('past-results-list');

        if (!data.results || data.results.length === 0) {
            section.style.display = 'none';
            return;
        }

        section.style.display = 'block';
        list.innerHTML = '';
        data.results.forEach(r => {
            const div = document.createElement('div');
            div.className = 'past-result-item';
            const dateStr = r.date ? formatIsoDate(r.date) : r.filename;
            // Pull tile info (e.g. T008←T000@140) from each GIF path
            const gifsStr = r.gifs.map(g => shortExpLabel(g)).filter((v, i, a) => a.indexOf(v) === i).join(', ');
            div.innerHTML = `
                <div class="past-result-info">
                    <span class="past-result-date">${escapeHtml(dateStr)}</span>
                    ${r.finished_early ? `<span class="early-badge" title="Finished early, ${escapeHtml(r.finished_early)}">early</span>` : ''}
                    <span class="past-result-gifs">${escapeHtml(gifsStr)}</span>
                    <span class="past-result-top3">${escapeHtml(r.top3 || '')}</span>
                </div>
                <button class="btn btn-secondary past-result-view" style="padding: 4px 12px; font-size: 0.8em;">View</button>
                <a href="/api/past-results/${escapeHtml(r.filename)}" class="btn btn-secondary" style="padding: 4px 12px; font-size: 0.8em;">Download</a>
            `;
            div.querySelector('.past-result-view').addEventListener('click', () => viewPastResult(r.filename));
            list.appendChild(div);
        });
    } catch (e) {
        // ignore
    }
}

// Reopen the results screen of a saved tournament.
async function viewPastResult(filename) {
    const url = '/api/past-results/view/' + filename.split('/').map(encodeURIComponent).join('/');
    let data;
    try {
        const resp = await fetch(url);
        if (!resp.ok) throw new Error(await serverError(resp));
        data = await resp.json();
    } catch (e) {
        alert(`Could not open this result: ${e.message}`);
        return;
    }
    state.roi = data.roi || null;
    state.crossViewJobId = null;
    showResults(data.ranking, data.top3, data.all_metrics, null, data.eval_command,
                { skipped: data.eval_skipped, winnerIsRaw: data.eval_winner_is_raw,
                          finishedEarly: data.finished_early },
                { date: data.date, user: data.user, filename: data.filename });
}

function updateStartButton() {
    const checked = document.querySelectorAll('.exp-checkbox:checked');
    const btn = document.getElementById('start-selected-btn');
    btn.disabled = checked.length === 0;
    btn.textContent = checked.length === 0
        ? 'Select GIFs to compare'
        : `Continue with ${checked.length} GIF${checked.length > 1 ? 's' : ''}`;
}

async function startWithSelected() {
    const checked = document.querySelectorAll('.exp-checkbox:checked');
    if (checked.length === 0) return;

    // When authenticated the server attributes results to the login, and the
    // name field isn't rendered at all — only ask when running without auth.
    const nameInput = document.getElementById('user-name');
    const userName = nameInput ? nameInput.value.trim()
                               : (document.body.dataset.username || '').trim();
    if (!userName) {
        alert('Please enter your name before starting.');
        if (nameInput) nameInput.focus();
        return;
    }
    state.userName = userName;

    const selected = [];
    checked.forEach(cb => {
        selected.push({
            expId: cb.dataset.expId,
            filename: cb.dataset.filename,
            numEpochs: parseInt(cb.dataset.numEpochs),
            width: parseInt(cb.dataset.width),
            height: parseInt(cb.dataset.height),
        });
    });

    state.selected = selected;
    state.roi = null;

    // Pre-load all selected GIFs (triggers lazy loading on server)
    const btn = document.getElementById('start-selected-btn');
    btn.disabled = true;
    btn.textContent = 'Loading GIFs...';

    try {
        const responses = await Promise.all(selected.map(s =>
            fetch(`/api/first_frame/${s.expId}`)
        ));
        for (const r of responses) {
            if (!r.ok) {
                alert(`Error loading GIF: ${await serverError(r)}`);
                btn.disabled = false;
                updateStartButton();
                return;
            }
        }
    } catch (e) {
        alert('Error loading GIFs: ' + e.message);
        btn.disabled = false;
        updateStartButton();
        return;
    }

    btn.disabled = false;
    updateStartButton();
    showEpochConfig();
}

// =========================================================================
// Phase 1.5: Epoch Configuration
// =========================================================================

function generateLabels(numEpochs, start, end, step, rawFirst) {
    if (start === null || isNaN(start)) {
        return Array.from({length: numEpochs}, (_, i) => `Ep.${i + 1}`);
    }

    const effectiveEpochs = numEpochs - (rawFirst ? 1 : 0);
    if ((step === null || isNaN(step) || step < 1) && end !== null && !isNaN(end) && effectiveEpochs > 1) {
        step = Math.floor((end - start) / (effectiveEpochs - 1));
    }
    if (step === null || isNaN(step) || step < 1) step = 1;

    const labels = [];
    for (let i = 0; i < numEpochs; i++) {
        if (rawFirst && i === 0) {
            labels.push('RAW');
        } else {
            const epochIdx = i - (rawFirst ? 1 : 0);
            labels.push(`Ep.${start + epochIdx * step}`);
        }
    }
    return labels;
}

async function showEpochConfig() {
    showPhase('epoch-config');

    const resp = await fetch('/api/epoch-config');
    const data = await resp.json();

    const form = document.getElementById('epoch-config-form');

    // Build per-GIF config rows
    let html = '';
    const anyDetected = state.selected.some(s => {
        const c = data.experiments[s.expId]?.epoch_config || {};
        return c.source === 'cli' || c.source === 'filename';
    });
    if (anyDetected) {
        html += '<p class="center-row" style="color: #4ecdc4; margin-bottom: 12px;">Pre-filled from detected values</p>';
    }

    state.selected.forEach((s, i) => {
        const expConfig = data.experiments[s.expId]?.epoch_config || {};
        const gifName = s.filename.split('/').pop();
        const sourceText = expConfig.source || '';
        html += `
            <div class="epoch-config-card">
                <div class="epoch-config-gif-name">${escapeHtml(gifName)}</div>
                <div class="epoch-config-row">
                    <label>Start: <input type="number" class="ec-start" data-idx="${i}" value="${escapeHtml(expConfig.start)}" placeholder="e.g. 100"></label>
                    <label>End: <input type="number" class="ec-end" data-idx="${i}" value="${escapeHtml(expConfig.end)}" placeholder="optional"></label>
                    <label>Step: <input type="number" class="ec-step" data-idx="${i}" value="${escapeHtml(expConfig.step)}" placeholder="1" min="1"></label>
                    <label class="checkbox-label" style="gap: 6px;">
                        <input type="checkbox" class="ec-raw" data-idx="${i}" ${expConfig.raw_first ? 'checked' : ''}>
                        RAW
                    </label>
                </div>
                <div class="preview-row ec-preview" data-idx="${i}"></div>
            </div>
        `;
    });
    html += '<div id="epoch-preview"></div>';
    form.innerHTML = html;

    const updatePreview = () => {
        state.selected.forEach((s, i) => {
            const start = getVal(`.ec-start[data-idx="${i}"]`);
            const end = getVal(`.ec-end[data-idx="${i}"]`);
            const step = getVal(`.ec-step[data-idx="${i}"]`);
            const rawFirst = document.querySelector(`.ec-raw[data-idx="${i}"]`).checked;
            const labels = generateLabels(s.numEpochs, start, end, step, rawFirst);
            const display = labels.length > 10
                ? labels.slice(0, 4).join(', ') + ', \u2026, ' + labels.slice(-2).join(', ')
                : labels.join(', ');
            document.querySelector(`.ec-preview[data-idx="${i}"]`).textContent = display;
        });
    };

    function getVal(selector) {
        const el = document.querySelector(selector);
        return el && el.value ? parseInt(el.value) : null;
    }

    form.addEventListener('input', updatePreview);
    form.addEventListener('change', updatePreview);
    updatePreview();
}

async function submitEpochConfig() {
    const config = {};
    let anyConfig = false;
    state.selected.forEach((s, i) => {
        const start = getVal(`.ec-start[data-idx="${i}"]`);
        const end = getVal(`.ec-end[data-idx="${i}"]`);
        const step = getVal(`.ec-step[data-idx="${i}"]`);
        const rawFirst = document.querySelector(`.ec-raw[data-idx="${i}"]`).checked;
        if (start !== null) {
            config[s.expId] = { start, end, step, raw_first: rawFirst };
            anyConfig = true;
        }
    });

    function getVal(selector) {
        const el = document.querySelector(selector);
        return el && el.value ? parseInt(el.value) : null;
    }

    if (anyConfig) {
        const resp = await fetch('/api/epoch-config', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ experiments: config }),
        });
        if (!resp.ok) { alert(await serverError(resp)); return; }
    }

    showPhase('roi');
    initROISelection();
}

function skipEpochConfig() {
    showPhase('roi');
    initROISelection();
}

// =========================================================================
// Phase 2: ROI Selection (cycles through each selected GIF)
// =========================================================================

function initROISelection() {
    const container = document.getElementById('roi-container');
    const baseImg = document.getElementById('roi-base-img');
    const overlayImg = document.getElementById('roi-overlay-img');
    const canvas = document.getElementById('roi-canvas');
    const ctx = canvas.getContext('2d');

    // Use first selected GIF for ROI drawing (same ROI applies to all)
    const current = state.selected[0];

    document.getElementById('roi-title').textContent = 'Select region of interest';
    document.getElementById('roi-info').textContent = '';
    document.getElementById('start-tournament-btn').disabled = true;
    ctx.clearRect(0, 0, canvas.width, canvas.height);

    // Clean up old resize listener
    if (state._resizeHandler) {
        window.removeEventListener('resize', state._resizeHandler);
    }

    // Load ROI suggestions
    loadROISuggestions(current.expId);

    // Restore previous ROI if re-entering
    if (state.roi) {
        document.getElementById('start-tournament-btn').disabled = false;
        const [x, y, w, h] = state.roi.split(',').map(Number);
        document.getElementById('roi-info').textContent = `ROI: ${w}x${h} at (${x}, ${y})`;
    }

    function syncCanvasSize() {
        canvas.width = baseImg.naturalWidth;
        canvas.height = baseImg.naturalHeight;
        canvas.style.width = baseImg.offsetWidth + 'px';
        canvas.style.height = baseImg.offsetHeight + 'px';
    }

    function onImageReady() {
        requestAnimationFrame(() => {
            syncCanvasSize();
            overlayImg.src = `/api/variability/${current.expId}`;
            drawROIExclusionOverlay();
            if (state.roi) {
                const [x, y, w, h] = state.roi.split(',').map(Number);
                ctx.strokeStyle = '#4ecdc4';
                ctx.lineWidth = 3;
                ctx.setLineDash([8, 4]);
                ctx.strokeRect(x, y, w, h);
                ctx.fillStyle = 'rgba(78, 205, 196, 0.15)';
                ctx.fillRect(x, y, w, h);
            }
        });
    }

    // Load image — use a new Image() to guarantee onload fires
    const loader = new Image();
    loader.onload = () => {
        baseImg.src = loader.src;
        onImageReady();
    };
    loader.src = `/api/first_frame/${current.expId}`;

    state._resizeHandler = syncCanvasSize;
    window.addEventListener('resize', syncCanvasSize);

    const toggle = document.getElementById('heatmap-toggle');
    toggle.checked = true;
    toggle.onchange = () => {
        overlayImg.style.display = toggle.checked ? 'block' : 'none';
    };

    const roInput = document.getElementById('ro-input');
    roInput.value = state.rO;
    roInput.onchange = () => { state.rO = parseFloat(roInput.value) || 0.5; };

    // ROI drawing
    let drawing = false;
    let startX, startY;

    function imgCoords(e) {
        const rect = baseImg.getBoundingClientRect();
        const scaleX = baseImg.naturalWidth / rect.width;
        const scaleY = baseImg.naturalHeight / rect.height;
        const x = Math.max(0, Math.min(baseImg.naturalWidth, (e.clientX - rect.left) * scaleX));
        const y = Math.max(0, Math.min(baseImg.naturalHeight, (e.clientY - rect.top) * scaleY));
        return { x, y };
    }

    if (state._roiMouseDown) {
        container.removeEventListener('mousedown', state._roiMouseDown);
        document.removeEventListener('mousemove', state._roiMouseMove);
        document.removeEventListener('mouseup', state._roiMouseUp);
    }

    state._roiMouseDown = e => {
        if (!container.contains(e.target)) return;
        e.preventDefault();
        const pos = imgCoords(e);
        startX = pos.x;
        startY = pos.y;
        drawing = true;
    };

    state._roiMouseMove = e => {
        if (!drawing) return;
        e.preventDefault();
        const pos = imgCoords(e);
        const r = clampRectAgainstExclusion(
            Math.min(startX, pos.x), Math.min(startY, pos.y),
            Math.abs(pos.x - startX), Math.abs(pos.y - startY),
        );

        ctx.clearRect(0, 0, canvas.width, canvas.height);
        drawROIExclusionOverlay();
        ctx.strokeStyle = '#4ecdc4';
        ctx.lineWidth = 3;
        ctx.setLineDash([8, 4]);
        ctx.strokeRect(r.x, r.y, r.w, r.h);
        ctx.fillStyle = 'rgba(78, 205, 196, 0.15)';
        ctx.fillRect(r.x, r.y, r.w, r.h);
    };

    state._roiMouseUp = e => {
        if (!drawing) return;
        drawing = false;
        const pos = imgCoords(e);
        const r = clampRectAgainstExclusion(
            Math.round(Math.min(startX, pos.x)),
            Math.round(Math.min(startY, pos.y)),
            Math.round(Math.abs(pos.x - startX)),
            Math.round(Math.abs(pos.y - startY)),
        );

        if (r.w > 10 && r.h > 10) {
            state.roi = `${r.x},${r.y},${r.w},${r.h}`;
            document.getElementById('roi-info').textContent =
                `ROI: ${r.w}x${r.h} at (${r.x}, ${r.y})`;
            document.getElementById('start-tournament-btn').disabled = false;
        }
    };

    container.addEventListener('mousedown', state._roiMouseDown);
    document.addEventListener('mousemove', state._roiMouseMove);
    document.addEventListener('mouseup', state._roiMouseUp);
}

async function loadROISuggestions(expId) {
    const container = document.getElementById('roi-suggestions');
    try {
        const resp = await fetch(`/api/roi-suggestions/${expId}`);
        const data = await resp.json();
        // The label box geometry is always supplied; whether it's *applied*
        // depends on detection (data.exclusion is null when no label was found).
        state.labelBox = data.label_box || data.exclusion || null;
        state.roiExclusion = data.exclusion || null;
        // Default the manual toggle to the detection verdict; the user can flip
        // it to override a wrong detection (toggleLabelExclusion re-applies it).
        const toggle = document.getElementById('label-exclude-toggle');
        if (toggle) {
            toggle.checked = !!data.label_detected;
            toggle.disabled = !state.labelBox;
        }
        // Re-render the exclusion overlay now that we have the box
        drawROIExclusionOverlay();
        if (!data.suggestions || data.suggestions.length === 0) {
            container.innerHTML = '';
            return;
        }
        let html = '<span style="color: #888; font-size: 0.9em;">Suggested ROIs: </span>';
        data.suggestions.forEach((roi, i) => {
            html += `<button class="btn btn-secondary" style="padding: 4px 10px; font-size: 0.8em; margin: 2px;"
                onclick="applyROISuggestion(${roi.x},${roi.y},${roi.w},${roi.h})">
                ${roi.w}x${roi.h} (score: ${roi.score.toFixed(2)})
            </button>`;
        });
        container.innerHTML = html;
    } catch (e) {
        container.innerHTML = '';
    }
}

// Manual override for the corner-label exclusion. Detection sets the initial
// state; flipping this re-imposes (checked) or lifts (unchecked) the restriction.
function toggleLabelExclusion() {
    const toggle = document.getElementById('label-exclude-toggle');
    state.roiExclusion = (toggle && toggle.checked) ? state.labelBox : null;
    drawROIExclusionOverlay();
    // If a selection is active and now overlaps the re-imposed box, re-clamp it.
    if (state.roiExclusion && state.roi) {
        const [x, y, w, h] = state.roi.split(',').map(Number);
        const c = clampRectAgainstExclusion(x, y, w, h);
        if ((c.x !== x || c.y !== y || c.w !== w || c.h !== h)
            && c.w > 0 && c.h > 0) {
            applyROISuggestion(c.x, c.y, c.w, c.h);
        }
    }
}

// The label corner is masked invisibly: the variability heatmap doesn't
// show it (server-side mask) and ROI drag rectangles get clamped against
// it, but we don't paint anything on top of the image.
function drawROIExclusionOverlay() {
    // intentional no-op — kept as a hook in case we want to re-enable a
    // visible indicator later
}

// Clamp a rectangle so it never extends into the exclusion box. We pick
// whichever single edge cut keeps the largest remaining area: trim to the
// left of the box, or trim below the box.
function clampRectAgainstExclusion(x, y, w, h) {
    const ex = state.roiExclusion;
    if (!ex || w <= 0 || h <= 0) return { x, y, w, h };
    const ix1 = Math.max(x, ex.x);
    const iy1 = Math.max(y, ex.y);
    const ix2 = Math.min(x + w, ex.x + ex.w);
    const iy2 = Math.min(y + h, ex.y + ex.h);
    if (ix1 >= ix2 || iy1 >= iy2) return { x, y, w, h };  // no overlap
    // Option A: trim right edge to ex.x (keep left strip)
    const aW = Math.max(0, ex.x - x);
    const aArea = aW * h;
    // Option B: trim top edge to ex.y + ex.h (keep bottom strip)
    const bY = ex.y + ex.h;
    const bH = Math.max(0, (y + h) - bY);
    const bArea = w * bH;
    if (aArea >= bArea) {
        return { x, y, w: aW, h };
    }
    return { x, y: bY, w, h: bH };
}

function applyROISuggestion(x, y, w, h) {
    state.roi = `${x},${y},${w},${h}`;
    document.getElementById('roi-info').textContent = `ROI: ${w}x${h} at (${x}, ${y})`;
    document.getElementById('start-tournament-btn').disabled = false;

    // Draw the ROI on canvas
    const canvas = document.getElementById('roi-canvas');
    const ctx = canvas.getContext('2d');
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    drawROIExclusionOverlay();
    ctx.strokeStyle = '#4ecdc4';
    ctx.lineWidth = 3;
    ctx.setLineDash([8, 4]);
    ctx.strokeRect(x, y, w, h);
    ctx.fillStyle = 'rgba(78, 205, 196, 0.15)';
    ctx.fillRect(x, y, w, h);
}

// =========================================================================
// Phase 2.5: Pre-filter
// =========================================================================

let prefilterCandidates = [];  // sorted by current mode (best first)
let pfIdxLeft = 0;   // index into full list (left viewer)
let pfIdxRight = 0;  // index into full list (right viewer)
let pfImgSize = 500;
let pfSortMode = 'full';  // 'roi' or 'full' (full = whole image, more consistent)
let pfHasRoi = false;
// Metric sets used to rank candidates on this screen, and the raw per-candidate
// values. Values are kept so switching the set re-ranks instantly — the server
// returns every metric any set needs, so no recomputation is required.
let pfElimSets = {};
let pfElimSetName = '';
let pfCandidatesRaw = null;
let pfMetricsRoi = null;
let pfMetricsFull = null;
const ELIM_SET_KEY = 'compareGame.elimSet';

function savedElimSet(fallback) {
    try {
        const v = localStorage.getItem(ELIM_SET_KEY);
        if (v && pfElimSets[v]) return v;
    } catch (e) { /* storage disabled */ }
    return (fallback && pfElimSets[fallback]) ? fallback
                                              : Object.keys(pfElimSets)[0] || '';
}

// The RAW frame fools most metrics into ranking it first, so it always sorts
// last and stays out of the z-score mean and spread.
const isRawCandidate = c => /\sRAW\s*$/.test(c.label || '');

function sortPrefilterCandidates(key) {
    prefilterCandidates.sort((a, b) =>
        (isRawCandidate(a) - isRawCandidate(b)) || (b[key] - a[key]));
}

// Rank candidates by the weighted mean of per-metric z-scores for the active
// set. Exclusions survive a re-rank so switching sets never loses your marks.
function applyElimRanking() {
    if (!pfCandidatesRaw) return;
    const weights = pfElimSets[pfElimSetName] || {};
    const names = Object.keys(weights);
    const isRaw = pfCandidatesRaw.map(isRawCandidate);
    const consensus = (valuesArr) => {
        const scores = new Array(pfCandidatesRaw.length).fill(0);
        if (!names.length) return scores;
        names.forEach(name => {
            const weight = weights[name];
            const vals = valuesArr.map(v => (v || {})[name] || 0);
            let ref = vals.filter((_, i) => !isRaw[i]);
            if (!ref.length) ref = vals;
            const mean = ref.reduce((a, b) => a + b, 0) / ref.length;
            const variance = ref.reduce((a, b) => a + (b - mean) ** 2, 0) / ref.length;
            const std = Math.sqrt(variance);
            vals.forEach((v, i) => {
                scores[i] += (std > 1e-10 ? (v - mean) / std : 0) * weight;
            });
        });
        return scores.map(s => s / names.length);
    };
    const scoresRoi = consensus(pfMetricsRoi);
    const scoresFull = pfHasRoi ? consensus(pfMetricsFull) : scoresRoi.slice();
    const wasExcluded = new Set((prefilterCandidates || [])
        .filter(c => c._excluded).map(c => `${c.exp_id}|${c.epoch}`));
    prefilterCandidates = pfCandidatesRaw.map((c, i) => ({
        ...c,
        score: scoresRoi[i],
        score_full: scoresFull[i],
        _excluded: wasExcluded.has(`${c.exp_id}|${c.epoch}`),
    }));
    sortPrefilterCandidates(pfSortMode === 'roi' ? 'score' : 'score_full');
    pfIdxLeft = 0;
    pfIdxRight = prefilterCandidates.length - 1;
    renderPrefilterViewer();
}

function onElimSetChange() {
    const sel = document.getElementById('pf-elim-set');
    if (!sel) return;
    pfElimSetName = sel.value;
    try { localStorage.setItem(ELIM_SET_KEY, pfElimSetName); } catch (e) { /* ignore */ }
    applyElimRanking();
}

// Fill the selector with whatever sets the server offers.
function renderElimSetSelector() {
    const sel = document.getElementById('pf-elim-set');
    if (!sel) return;
    const labels = { best: 'Best eliminators', classic: 'Classic' };
    sel.innerHTML = Object.keys(pfElimSets).map(k => {
        const n = Object.keys(pfElimSets[k]).length;
        const label = labels[k] || k;
        return `<option value="${escapeHtml(k)}">${escapeHtml(label)} (${n})</option>`;
    }).join('');
    sel.value = pfElimSetName;
    const hint = document.getElementById('pf-elim-hint');
    if (hint) hint.textContent = Object.keys(pfElimSets[pfElimSetName] || {}).join(', ');
    sel.parentElement.style.display = Object.keys(pfElimSets).length > 1 ? '' : 'none';
}

async function showPrefilter() {
    showPhase('prefilter');
    document.getElementById('pf-img-left').src = '';
    document.getElementById('pf-img-right').src = '';
    document.getElementById('pf-label-left').textContent = '';
    document.getElementById('pf-label-right').textContent = '';

    const progress = document.getElementById('pf-progress');
    const progressText = document.getElementById('pf-progress-text');
    const progressBar = document.getElementById('pf-progress-bar');
    progress.style.display = 'block';
    progressText.textContent = 'Loading candidate list…';
    progressBar.style.width = '0%';

    try {
        const expsConfig = state.selected.map(s => ({ exp_id: s.expId }));

        // Phase 1: fast list (no metric computation)
        const listResp = await fetch('/api/prefilter-list', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ experiments: expsConfig, roi: state.roi }),
        });
        const listData = await listResp.json();
        if (!listResp.ok || listData.error) {
            progress.style.display = 'none';
            document.getElementById('pf-label-left').innerHTML =
                `<span style="color:#e94560">Error: ${escapeHtml(listData.error || listResp.status)}. Use "Skip".</span>`;
            return;
        }

        const candidates = listData.candidates;
        pfHasRoi = !!listData.has_roi;
        // Ranking metric sets offered by the server; remembered choice wins.
        pfElimSets = listData.elimination_sets
            || { default: listData.elimination_metrics || {} };
        pfElimSetName = savedElimSet(listData.default_elimination_set);
        const total = candidates.length * (pfHasRoi ? 2 : 1);

        // Phase 2: fetch metrics per candidate (with ROI + full) in parallel,
        // showing progress as each completes
        let done = 0;
        const updateProgress = () => {
            done++;
            const pct = Math.round(done / total * 100);
            progressText.textContent = `Computing metrics: ${done} / ${total}`;
            progressBar.style.width = pct + '%';
        };

        const metricsRoi = new Array(candidates.length);
        const metricsFull = new Array(candidates.length);
        let pfTimeouts = 0;

        // Resilient: a slow/failed metric request (e.g. 504 timeout on a cold
        // cache) must not crash the whole pre-filter. Return empty values for
        // that candidate and keep going; we surface a count afterwards.
        const fetchOne = async (c, idx, useRoi) => {
            try {
                const resp = await fetch('/api/prefilter-metric', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({
                        exp_id: c.exp_id, epoch: c.epoch,
                        r_o: state.rO, roi: state.roi, use_roi: useRoi,
                    }),
                });
                if (!resp.ok) { pfTimeouts++; updateProgress(); return {}; }
                const d = await resp.json();
                updateProgress();
                return d.values || {};
            } catch (e) {
                pfTimeouts++;
                updateProgress();
                return {};
            }
        };

        const promises = [];
        candidates.forEach((c, i) => {
            promises.push(fetchOne(c, i, true).then(v => { metricsRoi[i] = v; }));
            if (pfHasRoi) {
                promises.push(fetchOne(c, i, false).then(v => { metricsFull[i] = v; }));
            } else {
                metricsFull[i] = null;  // same as roi
            }
        });
        await Promise.all(promises);

        // Phase 3: rank by z-score consensus (client-side, see applyElimRanking).
        // Keeping the raw values lets a metric-set switch re-rank with no refetch.
        pfCandidatesRaw = candidates;
        pfMetricsRoi = metricsRoi;
        pfMetricsFull = metricsFull;
        prefilterCandidates = [];

        // Hide the ROI/full toggle if no ROI is set
        const sortRow = document.getElementById('pf-sort-row');
        if (sortRow) sortRow.style.display = pfHasRoi ? '' : 'none';

        progress.style.display = 'none';
        // Default: full-image score (more consistent than ROI-only).
        pfSortMode = 'full';
        renderElimSetSelector();
        applyElimRanking();

        if (pfTimeouts > 0) {
            const sortRow = document.getElementById('pf-sort-row');
            if (sortRow && sortRow.parentNode) {
                let warn = document.getElementById('pf-timeout-warn');
                if (!warn) {
                    warn = document.createElement('div');
                    warn.id = 'pf-timeout-warn';
                    warn.style.cssText = 'color:#e9a23b;font-size:0.9em;margin:6px 0;text-align:center;';
                    sortRow.parentNode.insertBefore(warn, sortRow);
                }
                warn.textContent = `⚠ ${pfTimeouts} of ${total} metric computations timed out `
                    + `(cold cache on a large dataset). Rankings may be incomplete — `
                    + `you can "Skip" straight to the tournament; metrics warm up in the background.`;
            }
        }

        // Kick off cross-view computation in the background — by the time the
        // user finishes the tournament, the sibling-view metrics should be ready
        startCrossViewBackground(candidates);
    } catch (e) {
        progress.style.display = 'none';
        document.getElementById('pf-label-left').innerHTML =
            `<span style="color:#e94560">Failed: ${e.message}. Use "Skip".</span>`;
    }
}

function pfRenderSide(side, idx) {
    const n = prefilterCandidates.length;
    if (n === 0) return;
    const c = prefilterCandidates[idx];
    const roiParam = state.roi ? `&roi=${state.roi}` : '';

    document.getElementById(`pf-img-${side}`).src =
        `/api/frame/${c.exp_id}/${c.epoch}?w=${pfImgSize}${roiParam}`;

    // Show both scores when ROI is in play; otherwise just one.
    let scoreHtml;
    if (pfHasRoi) {
        const primary = pfSortMode === 'roi' ? c.score : c.score_full;
        const primaryLbl = pfSortMode === 'roi' ? 'ROI' : 'full';
        const secondary = pfSortMode === 'roi' ? c.score_full : c.score;
        const secondaryLbl = pfSortMode === 'roi' ? 'full' : 'ROI';
        scoreHtml = `<strong>${primaryLbl}:</strong> ${primary.toFixed(2)} &nbsp; <span style="opacity:0.6">${secondaryLbl}: ${secondary.toFixed(2)}</span>`;
    } else {
        scoreHtml = `score: ${c.score.toFixed(2)}`;
    }
    document.getElementById(`pf-label-${side}`).innerHTML =
        `<strong>${escapeHtml(c.label)}</strong> <span class="pf-score">#${idx + 1} / ${n} &bull; ${scoreHtml}</span>`;
    document.getElementById(`pf-pos-${side}`).textContent = `${idx + 1} / ${n}`;

    // Highlight border if excluded
    const wrap = document.getElementById(`pf-img-${side}`).parentElement;
    wrap.classList.toggle('pf-excluded-img', !!c._excluded);
}

function pfSetSortMode(mode) {
    pfSortMode = mode;
    sortPrefilterCandidates(mode === 'full' ? 'score_full' : 'score');
    // Reset navigation to boundaries of the new sort
    pfIdxLeft = 0;
    pfIdxRight = prefilterCandidates.length - 1;
    renderPrefilterViewer();
}

// Fire-and-forget: start the cross-view background job
async function startCrossViewBackground(candidates) {
    try {
        const resp = await fetch('/api/cross-view/start', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ candidates, r_o: state.rO }),
        });
        const data = await resp.json();
        if (data.job_id) {
            state.crossViewJobId = data.job_id;
        }
    } catch (e) {
        // non-fatal — cross-view is a bonus feature
        console.warn('cross-view start failed', e);
    }
}

async function pollCrossView(jobId, top3, ranking) {
    const section = document.getElementById('cross-view-section');
    const statusEl = document.getElementById('cross-view-status');
    const content = document.getElementById('cross-view-content');
    section.style.display = 'block';
    content.innerHTML = '';

    const maxTries = 600;  // ~20 min at 2s intervals
    for (let attempt = 0; attempt < maxTries; attempt++) {
        try {
            const resp = await fetch(`/api/cross-view/status/${jobId}`);
            if (!resp.ok) {
                section.style.display = 'none';
                return;
            }
            const data = await resp.json();
            if (data.status === 'missing' || data.status === 'superseded') {
                section.style.display = 'none';  // no sibling views, or a newer job replaced it
                return;
            }
            if (data.status === 'error') {
                statusEl.textContent = `Cross-view failed: ${data.error || 'unknown error'}`;
                return;
            }
            if (data.status === 'done') {
                renderCrossView(data.views, top3, ranking);
                return;
            }
            // still running
            const p = data.progress || {};
            const total = p.total || 0;
            const done = p.done || 0;
            statusEl.textContent = total
                ? `Computing sibling-view metrics: ${done} / ${total}…`
                : 'Queued…';
        } catch (e) {
            // keep trying
        }
        await new Promise(r => setTimeout(r, 2000));
    }
    statusEl.textContent = 'Cross-view check timed out.';
}

function renderCrossView(views, top3, ranking) {
    const statusEl = document.getElementById('cross-view-status');
    const content = document.getElementById('cross-view-content');

    const viewNames = Object.keys(views).sort();
    if (viewNames.length === 0) {
        document.getElementById('cross-view-section').style.display = 'none';
        return;
    }

    // Determine which view the user actually compared — pick the view that
    // appears in the current ranking's experiment filename
    let activeView = null;
    for (const c of ranking) {
        const m = (c.full_label || '').match(/view([012])/);
        if (m) { activeView = `view${m[1]}`; break; }
    }

    // Build a lookup: view -> { "exp_id|epoch" -> rank }
    const lookup = {};
    for (const v of viewNames) {
        lookup[v] = {};
        views[v].forEach((c, idx) => {
            lookup[v][`${c.exp_id}|${c.epoch}`] = idx + 1;
        });
    }

    const top3Keys = top3.map(c => `${c.exp_id}|${c.epoch}`);

    // Build the table
    let html = '<table class="cv-table"><thead><tr><th>Your pick</th>';
    for (const v of viewNames) {
        const lbl = v === activeView ? `${v} (compared)` : v;
        html += `<th class="${v === activeView ? 'cv-active-view' : ''}">${escapeHtml(lbl)} rank</th>`;
    }
    html += '</tr></thead><tbody>';

    top3.forEach((c, i) => {
        const key = `${c.exp_id}|${c.epoch}`;
        html += `<tr><td>${i + 1}. ${escapeHtml(c.label)}</td>`;
        for (const v of viewNames) {
            const rank = lookup[v][key];
            const klass = (rank && rank <= 3) ? 'cv-match' : 'cv-miss';
            const activeClass = v === activeView ? ' cv-active-view' : '';
            html += `<td class="${klass}${activeClass}">${rank != null ? rank : '—'}</td>`;
        }
        html += '</tr>';
    });
    html += '</tbody></table>';

    // Summary: how many of your top-3 fall in the metric top-3 per view
    const summaries = [];
    for (const v of viewNames) {
        const overlap = top3Keys.filter(k => (lookup[v][k] || 99) <= 3).length;
        summaries.push(`<strong>${v}</strong>: ${overlap}/3`);
    }
    html += `<div class="cv-summary">Your top-3 present in each view's metric top-3: ${summaries.join(' &nbsp;&bull;&nbsp; ')}</div>`;

    statusEl.textContent = 'Computed on whole-frame (no ROI) for each sibling view.';
    content.innerHTML = html;
}

function renderPrefilterViewer() {
    // Apply container size (so the slider actually affects display size)
    document.querySelectorAll('.pf-img-wrap').forEach(wrap => {
        wrap.style.width = pfImgSize + 'px';
    });
    pfRenderSide('left', pfIdxLeft);
    pfRenderSide('right', pfIdxRight);

    // Sync checkbox with right side's candidate
    const cb = document.getElementById('pf-exclude-cb');
    cb.checked = prefilterCandidates[pfIdxRight]._excluded;

    updatePrefilterCount();
}

function pfNav(side, delta) {
    const n = prefilterCandidates.length;
    if (side === 'left') {
        pfIdxLeft = Math.max(0, Math.min(n - 1, pfIdxLeft + delta));
    } else {
        pfIdxRight = Math.max(0, Math.min(n - 1, pfIdxRight + delta));
    }
    renderPrefilterViewer();
}

const PF_MIN_KEEP = 3;

function pfExcludeToggle() {
    const cb = document.getElementById('pf-exclude-cb');
    const candidate = prefilterCandidates[pfIdxRight];
    // If removing this would drop us below the minimum, veto the change
    if (cb.checked && !candidate._excluded) {
        const keptAfter = prefilterCandidates.filter(c => !c._excluded).length - 1;
        if (keptAfter < PF_MIN_KEEP) {
            cb.checked = false;
            const warn = document.getElementById('pf-min-warn');
            if (warn) {
                warn.style.display = 'block';
                clearTimeout(warn._hideTimer);
                warn._hideTimer = setTimeout(() => { warn.style.display = 'none'; }, 3000);
            }
            return;
        }
    }
    candidate._excluded = cb.checked;
    renderPrefilterViewer();
}

function resizePrefilter(val) {
    pfImgSize = parseInt(val);
    document.getElementById('pf-size-label').textContent = val + 'px';
    // Resize the on-screen containers so the slider actually changes the displayed size
    document.querySelectorAll('.pf-img-wrap').forEach(wrap => {
        wrap.style.width = pfImgSize + 'px';
    });
    renderPrefilterViewer();
}

// Spacebar swap: while held, visually swap the left/right images so the user
// can spot subtle differences by flicking between them.
let pfSpaceHeld = false;
function pfSwapImages(swap) {
    const left = document.getElementById('pf-img-left');
    const right = document.getElementById('pf-img-right');
    if (!left || !right) return;
    if (swap) {
        const tmp = left.src;
        left.src = right.src;
        right.src = tmp;
    } else {
        // Restore: re-render to pull the correct URLs from state
        renderPrefilterViewer();
    }
}

document.addEventListener('keydown', (e) => {
    if (e.code !== 'Space') return;
    const phase = document.getElementById('phase-prefilter');
    if (!phase || !phase.classList.contains('active')) return;
    // Ignore when focus is in a form field
    const tag = (e.target.tagName || '').toLowerCase();
    if (tag === 'input' || tag === 'textarea') return;
    e.preventDefault();
    if (!pfSpaceHeld) {
        pfSpaceHeld = true;
        pfSwapImages(true);
    }
});

document.addEventListener('keyup', (e) => {
    if (e.code !== 'Space') return;
    if (pfSpaceHeld) {
        pfSpaceHeld = false;
        pfSwapImages(false);
    }
});

// Pre-filter navigation: arrows for right side, up/down for left side,
// X to toggle the "Remove this candidate" checkbox.
document.addEventListener('keydown', (e) => {
    const phase = document.getElementById('phase-prefilter');
    if (!phase || !phase.classList.contains('active')) return;
    const tag = (e.target.tagName || '').toLowerCase();
    if (tag === 'input' || tag === 'textarea') return;
    if (!prefilterCandidates || prefilterCandidates.length === 0) return;
    if (e.code === 'ArrowLeft') {
        e.preventDefault();
        pfNav('right', -1);
    } else if (e.code === 'ArrowRight') {
        e.preventDefault();
        pfNav('right', 1);
    } else if (e.code === 'ArrowUp') {
        e.preventDefault();
        pfNav('left', -1);
    } else if (e.code === 'ArrowDown') {
        e.preventDefault();
        pfNav('left', 1);
    } else if (e.code === 'KeyX') {
        e.preventDefault();
        const cb = document.getElementById('pf-exclude-cb');
        if (cb) {
            cb.checked = !cb.checked;
            pfExcludeToggle();
        }
    }
});

function updatePrefilterCount() {
    const cut = prefilterCandidates.filter(c => c._excluded).length;
    const kept = prefilterCandidates.length - cut;
    document.getElementById('prefilter-keep-count').textContent = kept;
    document.getElementById('pf-cut-n').textContent = cut;
    document.getElementById('pf-total-n').textContent = prefilterCandidates.length;
    // Disable start if we'd drop below the minimum (belt and suspenders —
    // the checkbox guard already prevents this, but just in case)
    const startBtn = document.getElementById('pf-start-btn');
    if (startBtn) startBtn.disabled = kept < PF_MIN_KEEP;
}

function skipPrefilter() {
    // Clear exclusions and start tournament
    prefilterCandidates.forEach(c => { c._excluded = false; });
    startTournament();
}

function applyPrefilter() {
    startTournament();
}

async function startTournament() {
    if (state.submitting) return;
    state.submitting = true;
    try {
        const expsConfig = state.selected.map(s => ({ exp_id: s.expId }));

        // Build exclusion list from pre-filter
        const exclude = prefilterCandidates
            .filter(c => c._excluded)
            .map(c => ({ exp_id: c.exp_id, epoch: c.epoch }));

        const resp = await fetch('/api/tournament/start', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ experiments: expsConfig, roi: state.roi, r_o: state.rO, user_name: state.userName, exclude }),
        });
        if (!resp.ok) { alert(await serverError(resp)); return; }
        const data = await resp.json();

        if (data.error) { alert(data.error); return; }

        state.sessionId = data.session_id;
        state.currentPair = data.pair;
        rememberSession(data.session_id);

        // Handle immediate completion (e.g., 1 candidate after RAW exclusion)
        if (data.done) {
            showResults(data.ranking, data.top3, data.all_metrics, data.save_path, data.eval_command,
                        { skipped: data.eval_skipped, winnerIsRaw: data.eval_winner_is_raw,
                          finishedEarly: data.finished_early });
            return;
        }

        showPhase('tournament');
        updateProgress(data.progress);
        buildComparisonImages();
        initTournamentUI();
        loadComparison();
    } catch (e) {
        alert('Network error: ' + e.message);
    } finally {
        state.submitting = false;
    }
}

// =========================================================================
// Phase 3: Tournament
// =========================================================================

function buildComparisonImages() {
    const container = document.getElementById('comparison-display');
    container.innerHTML = `
        <div id="epoch-label"></div>
        <div id="comparison-images">
            <div class="comp-view">
                <img id="comp-img" class="comparison-img" alt="Loading..." onclick="toggleZoom(this)">
            </div>
        </div>`;
    applyImgSize();
}

function applyImgSize() {
    const slider = document.getElementById('img-size-slider');
    if (!slider) return;
    const px = slider.value;
    document.querySelectorAll('.comparison-img').forEach(img => {
        img.style.width = px + 'px';
        img.style.maxWidth = px + 'px';
    });
}

function toggleZoom(img) {
    img.classList.toggle('zoomed');
}

function initTournamentUI() {
    state.showingSide = 'left';
    state.spaceCount = 0;
    document.removeEventListener('keydown', handleTournamentKey);
    document.addEventListener('keydown', handleTournamentKey);

    const slider = document.getElementById('img-size-slider');
    const sizeLabel = document.getElementById('img-size-label');
    slider.oninput = () => {
        const px = slider.value;
        sizeLabel.textContent = px + 'px';
        applyImgSize();
    };
}

function handleTournamentKey(e) {
    if (!document.getElementById('phase-tournament').classList.contains('active')) return;
    if (document.getElementById('finish-early-dialog').open) return;

    // A held key repeats, and a held Space would pick winners on its own.
    if (e.repeat) { e.preventDefault(); return; }
    if (state.submitting) return;

    if (e.key === 'ArrowLeft') {
        e.preventDefault();
        switchTo('left');
    } else if (e.key === 'ArrowRight') {
        e.preventDefault();
        switchTo('right');
    } else if (e.key === ' ') {
        e.preventDefault();
        state.spaceCount++;
        if (state.spaceTimer) clearTimeout(state.spaceTimer);
        if (state.spaceCount >= 2) {
            state.spaceCount = 0;
            submitChoice(state.showingSide);
        } else {
            state.spaceTimer = setTimeout(() => { state.spaceCount = 0; }, 400);
        }
    } else if (e.key === 'Enter') {
        e.preventDefault();
        submitChoice('tie');
    } else if ((e.ctrlKey || e.metaKey) && e.key === 'z') {
        e.preventDefault();
        undoChoice();
    } else if (e.key === 'Escape') {
        e.preventDefault();
        if (state.progress && state.progress.current === 0) cancelTournament();
        else finishEarly();
    }
}

function switchTo(side) {
    state.showingSide = side;
    if (!state.currentPair) return;

    const candidate = state.currentPair[side];
    if (!candidate) { console.error('No candidate for side', side, state.currentPair); return; }
    const img = document.getElementById('comp-img');
    const roiParam = state.roi ? `?roi=${state.roi}` : '';
    img.src = `/api/frame/${candidate.exp_id}/${candidate.epoch}${roiParam}`;
    img.className = 'comparison-img ' + (side === 'left' ? 'active-left' : 'active-right');
    applyImgSize();

    const label = document.getElementById('epoch-label');
    const ll = escapeHtml(state.currentPair.left.label);
    const rl = escapeHtml(state.currentPair.right.label);
    if (side === 'left') {
        label.innerHTML = `<span class="label-left">${ll}</span> <span style="color:#666">vs</span> <span style="color:#666">${rl}</span>`;
    } else {
        label.innerHTML = `<span style="color:#666">${ll}</span> <span style="color:#666">vs</span> <span class="label-right">${rl}</span>`;
    }

    highlightMetrics(side);
}

async function loadComparison() {
    if (!state.currentPair) return;
    const left = state.currentPair.left;
    const right = state.currentPair.right;
    if (!left || !right) { console.error('Invalid pair', state.currentPair); return; }

    // Show left image immediately (don't wait for metrics)
    switchTo('left');

    const roiParam = state.roi ? `&roi=${state.roi}` : '';
    try {
        const [respA, respB] = await Promise.all([
            fetch(`/api/metrics/${left.exp_id}/${left.epoch}?r_o=${state.rO}${roiParam}`).then(r => r.json()),
            fetch(`/api/metrics/${right.exp_id}/${right.epoch}?r_o=${state.rO}${roiParam}`).then(r => r.json()),
        ]);

        state.metricsA = respA.metrics;
        state.metricsB = respB.metrics;

        renderMetricsTable();
    } catch (e) {
        console.error('Error loading metrics', e);
    }
}

function metricRow(a, b) {
    const hib = a.higher_is_better;
    const aWins = hib ? a.value > b.value : a.value < b.value;
    const bWins = hib ? b.value > a.value : b.value < a.value;
    const maxVal = Math.max(Math.abs(a.value), Math.abs(b.value), 1e-10);
    const relDiff = Math.abs(a.value - b.value) / maxVal;
    const intensity = Math.min(1, Math.sqrt(relDiff * 5));
    const winColor = `rgba(78, 255, 78, ${0.15 + intensity * 0.85})`;
    const loseColor = `rgba(136, 136, 136, ${0.4 + (1 - intensity) * 0.6})`;
    const aStyle = aWins ? `color:${winColor};font-weight:700` : (bWins ? `color:${loseColor}` : '');
    const bStyle = bWins ? `color:${winColor};font-weight:700` : (aWins ? `color:${loseColor}` : '');
    return { aStyle, bStyle, aWins, bWins };
}

function renderMetricsTable() {
    const table = document.getElementById('metrics-table');
    const ll = escapeHtml(state.currentPair.left.label);
    const rl = escapeHtml(state.currentPair.right.label);
    const thead = `<tr><th>Metric</th><th class="label-left">${ll}</th><th class="label-right">${rl}</th></tr>`;

    // Group metrics by cluster
    const grouped = {};   // group name -> [{a, b, index}]
    const standalone = []; // [{a, b, index}]
    for (let i = 0; i < state.metricsA.length; i++) {
        const a = state.metricsA[i];
        const b = state.metricsB[i];
        if (a.group) {
            if (!grouped[a.group]) grouped[a.group] = [];
            grouped[a.group].push({ a, b, i });
        } else {
            standalone.push({ a, b, i });
        }
    }

    let rows = '';

    // Render grouped metrics
    for (const [groupName, members] of Object.entries(grouped)) {
        const rep = members.find(m => m.a.representative) || members[0];
        const others = members.filter(m => m !== rep);
        const groupId = 'mg-' + groupName.replace(/[^a-zA-Z0-9]/g, '_');

        // Count how many metrics agree on which side wins
        let leftWins = 0, rightWins = 0;
        members.forEach(m => {
            const { aWins, bWins } = metricRow(m.a, m.b);
            if (aWins) leftWins++;
            if (bWins) rightWins++;
        });
        const consensus = leftWins > rightWins ? 'left' : (rightWins > leftWins ? 'right' : 'tie');
        const consensusLabel = consensus === 'tie' ? 'tie' : `${Math.max(leftWins, rightWins)}/${members.length}`;

        // Group header (clickable to expand/collapse)
        rows += `<tr class="metric-group-header" onclick="toggleMetricGroup('${groupId}')">
            <td><span class="mg-toggle" id="${groupId}-toggle">&#9654;</span> ${escapeHtml(groupName)}</td>
            <td colspan="2" style="text-align:center;color:#666;font-size:0.85em">${consensusLabel} agree</td>
        </tr>`;

        // Representative metric (always visible)
        const r = metricRow(rep.a, rep.b);
        rows += `<tr>
            <td>${escapeHtml(rep.a.name)}</td>
            <td style="${r.aStyle}">${rep.a.value.toFixed(4)}</td>
            <td style="${r.bStyle}">${rep.b.value.toFixed(4)}</td>
        </tr>`;

        // Other members (hidden by default)
        others.forEach(m => {
            const r2 = metricRow(m.a, m.b);
            rows += `<tr class="metric-group-member" data-group="${groupId}">
                <td>${escapeHtml(m.a.name)}</td>
                <td style="${r2.aStyle}">${m.a.value.toFixed(4)}</td>
                <td style="${r2.bStyle}">${m.b.value.toFixed(4)}</td>
            </tr>`;
        });
    }

    // Render standalone metrics
    standalone.forEach(({ a, b }) => {
        const r = metricRow(a, b);
        rows += `<tr>
            <td>${escapeHtml(a.name)}</td>
            <td style="${r.aStyle}">${a.value.toFixed(4)}</td>
            <td style="${r.bStyle}">${b.value.toFixed(4)}</td>
        </tr>`;
    });

    table.innerHTML = thead + rows;
}

function toggleMetricGroup(groupId) {
    const members = document.querySelectorAll(`[data-group="${groupId}"]`);
    const toggle = document.getElementById(groupId + '-toggle');
    const expanded = members[0] && members[0].classList.contains('expanded');
    members.forEach(m => m.classList.toggle('expanded'));
    toggle.innerHTML = expanded ? '&#9654;' : '&#9660;';
}

function highlightMetrics(side) {
    const table = document.getElementById('metrics-table');
    table.classList.remove('highlight-left', 'highlight-right');
    if (side) table.classList.add('highlight-' + side);
}

async function submitChoice(winner) {
    if (state.submitting) return;
    state.submitting = true;
    try {
        const resp = await fetch(`/api/tournament/${state.sessionId}/choice`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ winner }),
        });
        if (!resp.ok) { alert(await serverError(resp)); return; }
        const data = await resp.json();
        updateProgress(data.progress);

        // Show tie explanation if present
        const tieEl = document.getElementById('tie-explanation');
        if (data.tie_explanation) {
            tieEl.textContent = data.tie_explanation;
            tieEl.style.display = 'block';
            setTimeout(() => { tieEl.style.display = 'none'; }, 3000);
        } else {
            tieEl.style.display = 'none';
        }

        if (data.done) {
            showResults(data.ranking, data.top3, data.all_metrics, data.save_path, data.eval_command,
                        { skipped: data.eval_skipped, winnerIsRaw: data.eval_winner_is_raw,
                          finishedEarly: data.finished_early });
            return;
        }

        state.currentPair = data.pair;
        state.spaceCount = 0;
        loadComparison();
    } catch (e) {
        alert('Network error: ' + e.message);
    } finally {
        state.submitting = false;
    }
}

// Esc before the first pick: drop the tournament and go back to the GIF list.
async function cancelTournament() {
    if (state.submitting || !state.sessionId) return;
    state.submitting = true;
    try {
        const resp = await fetch(`/api/tournament/${state.sessionId}/cancel`, { method: 'POST' });
        if (!resp.ok) { alert(await serverError(resp)); return; }
    } catch (e) {
        alert('Network error: ' + e.message);
        return;
    } finally {
        state.submitting = false;
    }
    rememberSession(null);
    showPhase('upload');  // leave the tournament phase so reload doesn't ask to confirm
    location.reload();
}

// Resolves true only on a click of "Finish early". Enter, Space and Esc keep comparing.
function confirmFinishEarly() {
    const dlg = document.getElementById('finish-early-dialog');
    const keep = document.getElementById('finish-early-keep');
    const go = document.getElementById('finish-early-go');
    const p = state.progress || { current: 0, total: 0 };
    document.getElementById('finish-early-text').textContent =
        `Only ${p.current} of ~${p.total} comparisons are done. ` +
        'If you finish now, the top 3 is not a real ranking, and the result is saved marked "early".';
    return new Promise(resolve => {
        keep.onclick = () => dlg.close('keep');
        go.onclick = () => dlg.close('finish');
        dlg.onclose = () => resolve(dlg.returnValue === 'finish');
        dlg.returnValue = '';
        dlg.showModal();
        keep.focus();
    });
}

async function finishEarly() {
    if (state.submitting) return;
    if (!state.sessionId) return;
    if (!(await confirmFinishEarly())) return;

    state.submitting = true;
    try {
        const resp = await fetch(`/api/tournament/${state.sessionId}/finish`, { method: 'POST' });
        if (!resp.ok) { alert(await serverError(resp)); return; }
        const data = await resp.json();
        if (data.done) {
            showResults(data.ranking, data.top3, data.all_metrics, data.save_path, data.eval_command,
                        { skipped: data.eval_skipped, winnerIsRaw: data.eval_winner_is_raw,
                          finishedEarly: data.finished_early });
        }
    } catch (e) {
        alert('Network error: ' + e.message);
    } finally {
        state.submitting = false;
    }
}

async function undoChoice() {
    if (state.submitting) return;
    state.submitting = true;
    try {
        const resp = await fetch(`/api/tournament/${state.sessionId}/undo`, { method: 'POST' });
        if (!resp.ok) { alert(await serverError(resp)); return; }
        const data = await resp.json();
        if (!data.undone) return;

        updateProgress(data.progress);
        state.currentPair = data.pair;
        state.spaceCount = 0;
        loadComparison();
    } catch (e) {
        alert('Network error: ' + e.message);
    } finally {
        state.submitting = false;
    }
}

function updateProgress(progress) {
    state.progress = progress;
    const bar = document.getElementById('progress-bar');
    const text = document.getElementById('progress-text');
    const pct = Math.min(100, (progress.current / progress.total) * 100);
    bar.style.width = pct + '%';
    text.textContent = `Comparison ${progress.current + 1} of ~${progress.total}`;
}

// =========================================================================
// Phase 4: Results
// =========================================================================

// Top-3 final-look viewer state
let t3Items = [];
let t3Idx = 0;
let t3ImgSize = 700;

function showTop3Viewer(top3) {
    t3Items = (top3 || []).slice(0, 3);
    t3Idx = 0;
    const section = document.getElementById('top3-viewer-section');
    if (!t3Items.length) {
        if (section) section.style.display = 'none';
        return;
    }
    if (section) section.style.display = 'block';

    const slider = document.getElementById('t3-size-slider');
    const sizeLabel = document.getElementById('t3-size-label');
    if (slider) {
        slider.value = t3ImgSize;
        if (sizeLabel) sizeLabel.textContent = t3ImgSize + 'px';
        slider.oninput = () => {
            t3ImgSize = parseInt(slider.value);
            if (sizeLabel) sizeLabel.textContent = t3ImgSize + 'px';
            renderTop3();
        };
    }
    renderTop3();
}

function renderTop3() {
    if (!t3Items.length) return;
    const c = t3Items[t3Idx];
    const wrap = document.querySelector('.t3-img-wrap');
    if (wrap) wrap.style.width = t3ImgSize + 'px';
    const roiParam = state.roi ? `&roi=${state.roi}` : '';
    document.getElementById('t3-img').src =
        `/api/frame/${c.exp_id}/${c.epoch}?w=${t3ImgSize}${roiParam}`;
    const medals = ['1st', '2nd', '3rd'];
    document.getElementById('t3-label').textContent =
        `${medals[c.rank ?? t3Idx] || ((c.rank ?? t3Idx) + 1)} — ${c.label}`;
    document.getElementById('t3-pos').textContent = `${t3Idx + 1} / ${t3Items.length}`;
}

function t3Nav(delta) {
    const n = t3Items.length;
    if (n === 0) return;
    t3Idx = (t3Idx + delta + n) % n;
    renderTop3();
}

// Results-phase keyboard nav for the top-3 viewer
document.addEventListener('keydown', (e) => {
    const phase = document.getElementById('phase-results');
    if (!phase || !phase.classList.contains('active')) return;
    const tag = (e.target.tagName || '').toLowerCase();
    if (tag === 'input' || tag === 'textarea') return;
    if (!t3Items.length) return;
    if (e.code === 'ArrowLeft') { e.preventDefault(); t3Nav(-1); }
    else if (e.code === 'ArrowRight') { e.preventDefault(); t3Nav(1); }
});

// The server emits the command with a <DENOISING_DIR> token, because the
// cluster path to the dataset's denoising/ dir can't be derived from a GIF path
// (the beamtime date isn't in it). The user's dir is kept in this browser and
// substituted here.
const EVAL_DIR_KEY = 'compareGame.evalDenoisingDir';
const OLD_EVAL_DIR_KEY = 'compareGame.evalMetadataDir';
const EVAL_DIR_TOKEN = '<DENOISING_DIR>';
let evalCommandTemplate = null;

// Drops trailing slashes and a pasted /metadata ending.
function cleanDenoisingDir(dir) {
    return dir.trim().replace(/\/+$/, '').replace(/\/metadata$/, '');
}

function savedEvalDenoisingDir() {
    try {
        const dir = localStorage.getItem(EVAL_DIR_KEY);
        if (dir !== null) return dir.trim();
        // A metadata dir saved by an older page turns into its denoising dir.
        return cleanDenoisingDir(localStorage.getItem(OLD_EVAL_DIR_KEY) || '');
    } catch (e) {
        return '';  // private mode / storage disabled
    }
}

function resolvedEvalCommand() {
    if (!evalCommandTemplate) return '';
    const input = document.getElementById('eval-denoising-dir');
    const dir = cleanDenoisingDir(input ? input.value : savedEvalDenoisingDir());
    return dir ? evalCommandTemplate.split(EVAL_DIR_TOKEN).join(dir)
               : evalCommandTemplate;
}

function onEvalDenoisingDirInput() {
    const input = document.getElementById('eval-denoising-dir');
    if (!input) return;
    try {
        localStorage.setItem(EVAL_DIR_KEY, input.value.trim());
    } catch (e) {
        // storage unavailable — the command still resolves for this session
    }
    const el = document.getElementById('eval-command-text');
    if (el) el.textContent = resolvedEvalCommand();
}

// Show the winner's copy-pastable eval command. Hidden when the server sent
// none — e.g. a path that isn't a recognizable experiment directory.
function renderEvalCommand(cmd, info) {
    const box = document.getElementById('eval-command-box');
    const el = document.getElementById('eval-command-text');
    const note = document.getElementById('eval-command-note');
    if (!box || !el) return;
    info = info || {};

    // Say why, instead of rendering nothing. A RAW frame (the un-denoised
    // input) can win the tournament; it has no epoch or checkpoint, so there is
    // no command for it and we fall through to the best actual epoch.
    if (note) {
        let msg = '';
        if (info.winnerIsRaw && cmd) {
            msg = `⚠ The RAW (un-denoised) frame ranked 1st — no denoised epoch beat it. `
                + `The command below therefore evaluates the checkpoint finetuning `
                + `started from (epoch = finetune epoch), not a finetuned epoch.`;
        } else if (info.winnerIsRaw && !cmd) {
            msg = `⚠ The RAW (un-denoised) frame ranked 1st and no ranked candidate has an `
                + `epoch to evaluate, so there is no eval command for this tournament.`;
        } else if (!cmd && info.skipped) {
            msg = `No eval command: none of the ${info.skipped} ranked candidates is a `
                + `recognisable experiment with an epoch.`;
        } else if (cmd && info.skipped) {
            msg = `⚠ Skipped ${info.skipped} higher-ranked candidate(s) with no epoch to `
                + `evaluate; the command below is for the best actual epoch.`;
        }
        note.textContent = msg;
        note.style.display = msg ? '' : 'none';
    }

    if (!cmd) {
        // Keep the box visible when we have something to explain.
        box.style.display = (note && note.textContent) ? '' : 'none';
        el.style.display = 'none';
        const btn = document.getElementById('eval-copy-btn');
        if (btn) btn.style.display = 'none';
        return;
    }
    el.style.display = '';
    const btn = document.getElementById('eval-copy-btn');
    if (btn) btn.style.display = '';
    evalCommandTemplate = cmd;
    const input = document.getElementById('eval-denoising-dir');
    if (input) input.value = savedEvalDenoisingDir();
    el.textContent = resolvedEvalCommand();
    // Click the command to select it, so manual copy works even if the
    // clipboard API is unavailable.
    el.onclick = () => {
        const r = document.createRange();
        r.selectNodeContents(el);
        const sel = window.getSelection();
        sel.removeAllRanges();
        sel.addRange(r);
    };
    box.style.display = '';
}

async function copyEvalCommand() {
    const el = document.getElementById('eval-command-text');
    const btn = document.getElementById('eval-copy-btn');
    if (!el) return;
    const text = el.textContent;
    let ok = false;
    try {
        // Not available on insecure origins / older browsers — hence the fallback.
        await navigator.clipboard.writeText(text);
        ok = true;
    } catch (e) {
        try {
            const ta = document.createElement('textarea');
            ta.value = text;
            ta.style.position = 'fixed';
            ta.style.opacity = '0';
            document.body.appendChild(ta);
            ta.select();
            ok = document.execCommand('copy');
            ta.remove();
        } catch (e2) {
            ok = false;
        }
    }
    if (btn) {
        const original = 'Copy';
        btn.textContent = ok ? 'Copied!' : 'Press Ctrl+C';
        if (!ok) el.click();  // select it so Ctrl+C works
        setTimeout(() => { btn.textContent = original; }, 1800);
    }
}

// `saved` is set when reopening a saved result: {date, user, filename}.
async function showResults(ranking, top3, serverMetrics, savePath, evalCommand, evalInfo, saved) {
    if (!saved) rememberSession(null);
    showPhase('results');
    document.removeEventListener('keydown', handleTournamentKey);
    window.scrollTo(0, 0);

    // A reopened result has no live session, so it cannot be re-run or
    // re-exported; the saved TSV is offered for download instead.
    document.querySelectorAll('.live-result-only').forEach(el => {
        el.style.display = saved ? 'none' : '';
    });
    const dl = document.getElementById('results-download-btn');
    if (dl) {
        dl.style.display = saved ? '' : 'none';
        if (saved) dl.href = '/api/past-results/' + saved.filename.split('/').map(encodeURIComponent).join('/');
    }
    const crossView = document.getElementById('cross-view-section');
    if (crossView && saved) crossView.style.display = 'none';

    const earlyNote = document.getElementById('early-finish-note');
    const early = evalInfo && evalInfo.finishedEarly;
    earlyNote.style.display = early ? '' : 'none';
    earlyNote.textContent = early
        ? `Finished early, ${early}. Only the pairs actually compared are ordered, `
          + 'so this top 3 may not reflect a choice.'
        : '';

    const podium = document.getElementById('results-podium');
    podium.innerHTML = '';
    const medals = ['1st', '2nd', '3rd'];
    for (let i = 0; i < top3.length; i++) {
        const div = document.createElement('div');
        div.className = 'podium-item';
        div.innerHTML = `<div class="rank">${medals[i]}</div><div class="epoch-num">${escapeHtml(top3[i].label)}</div>`;
        podium.appendChild(div);
    }

    renderEvalCommand(evalCommand, {
        skipped: evalInfo && evalInfo.skipped,
        winnerIsRaw: evalInfo && evalInfo.winnerIsRaw,
    });

    // Top-3 ROI viewer for one last visual sanity check. Candidates of a
    // saved result whose GIF is no longer on the server have no exp_id.
    showTop3Viewer(top3.map((c, i) => ({ ...c, rank: i })).filter(c => c.exp_id));

    // Start polling the cross-view job (if one exists)
    if (state.crossViewJobId) {
        pollCrossView(state.crossViewJobId, top3, ranking);
    }

    // Use server-provided metrics or fetch them
    let allMetrics = serverMetrics;
    if (!allMetrics) {
        allMetrics = [];
        const roiParam = state.roi ? `&roi=${state.roi}` : '';
        for (const c of ranking) {
            const resp = await fetch(`/api/metrics/${c.exp_id}/${c.epoch}?r_o=${state.rO}${roiParam}`);
            const data = await resp.json();
            allMetrics.push(data.metrics);
        }
    }

    const table = document.getElementById('full-ranking-table');

    let headers = '<tr><th>Rank</th><th>Candidate</th>';
    const numMetrics = allMetrics.length > 0 ? allMetrics[0].length : 0;
    if (numMetrics > 0) {
        allMetrics[0].forEach(m => { headers += `<th>${escapeHtml(m.name)}</th>`; });
    }
    headers += '</tr>';

    const metricMins = [];
    const metricMaxs = [];
    for (let mi = 0; mi < numMetrics; mi++) {
        let min = Infinity, max = -Infinity;
        for (const em of allMetrics) {
            const v = (em[mi] || {}).value;
            if (v == null) continue;  // GIF left mid-tournament
            if (v < min) min = v;
            if (v > max) max = v;
        }
        metricMins.push(min);
        metricMaxs.push(max);
    }

    let rows = '';
    for (let i = 0; i < ranking.length; i++) {
        // The tournament orders only the top 3; later rows keep a partial order.
        const rank = i < 3 ? i + 1 : '–';
        rows += `<tr><td>${rank}</td><td>${escapeHtml(ranking[i].label)}</td>`;
        (allMetrics[i] || []).forEach((m, mi) => {
            const range = metricMaxs[mi] - metricMins[mi];
            const t = range > 0 ? (m.value - metricMins[mi]) / range : 0.5;
            const color = metricColor(t);
            rows += m.value == null ? '<td>–</td>'
                : `<td style="color:${color}">${m.value.toFixed(4)}</td>`;
        });
        rows += '</tr>';
    }

    table.innerHTML = headers + rows;

    // Show save notification
    const existingNote = document.querySelector('.save-notification');
    if (existingNote) existingNote.remove();
    if (savePath || saved) {
        const saveNote = document.createElement('p');
        saveNote.className = 'save-notification';
        saveNote.textContent = saved
            ? `Saved result from ${saved.date ? formatIsoDate(saved.date) : saved.filename}`
              + (saved.user ? ` by ${saved.user}` : '') + ` (${saved.filename})`
            : `Results auto-saved to ${savePath}`;
        const resultsSection = document.getElementById('results-section');
        resultsSection.insertBefore(saveNote, resultsSection.children[1]);
    }

    state.lastResults = { ranking, top3, allMetrics, timestamp: new Date().toISOString() };
}

function exportResults() {
    if (!state.lastResults) return;
    const r = state.lastResults;
    const lines = [];
    lines.push(`Compare Game \u2014 Tournament Results`);
    lines.push(`Date: ${r.timestamp}`);
    lines.push(`GIFs: ${state.selected.map(s => s.filename).join(', ')}`);
    lines.push(`OTF radius: ${state.rO}`);
    lines.push(`ROI: ${state.roi || 'none'}`);
    lines.push('');
    lines.push(`Top 3: ${r.top3.map(c => c.full_label || c.label).join(', ')}`);
    lines.push('');

    // TSV table
    const metricNames = r.allMetrics[0].map(m => m.name);
    lines.push(['Rank', 'Candidate', ...metricNames].join('\t'));
    for (let i = 0; i < r.ranking.length; i++) {
        const vals = r.allMetrics[i].map(m => (m.value == null ? 'nan' : m.value.toFixed(6)));
        lines.push([i + 1, r.ranking[i].full_label || r.ranking[i].label, ...vals].join('\t'));
    }

    const blob = new Blob([lines.join('\n')], { type: 'text/plain' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `compare_results_${r.timestamp.slice(0, 10)}.tsv`;
    a.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
}

function rerunWithNewROI() {
    state.roiIndex = 0;
    state.roi = null;
    initROISelection();
    showPhase('roi');
}

function rerunSameROI() {
    startTournament();
}

// =========================================================================
// Init
// =========================================================================

// The server keeps a tournament for 24 h, so a reload can pick it up again.
const SESSION_KEY = 'compareGame.sessionId';

function rememberSession(sessionId) {
    try {
        if (sessionId) localStorage.setItem(SESSION_KEY, sessionId);
        else localStorage.removeItem(SESSION_KEY);
    } catch (e) { /* storage blocked */ }
}

async function resumeTournament() {
    let sessionId = null;
    try { sessionId = localStorage.getItem(SESSION_KEY); } catch (e) { return; }
    if (!sessionId) return;

    let data;
    try {
        const resp = await fetch(`/api/tournament/${encodeURIComponent(sessionId)}`);
        if (!resp.ok) { rememberSession(null); return; }
        data = await resp.json();
    } catch (e) {
        return;
    }
    if (data.done || !data.pair) { rememberSession(null); return; }

    const p = data.progress;
    if (!confirm(`Resume your unfinished comparison (${p.current} of ~${p.total} done)?`)) {
        rememberSession(null);
        return;
    }
    state.sessionId = sessionId;
    state.currentPair = data.pair;
    state.roi = data.roi || null;
    state.rO = data.r_o;
    state.selected = data.selected;
    prefilterCandidates = [];
    showPhase('tournament');
    updateProgress(data.progress);
    buildComparisonImages();
    initTournamentUI();
    loadComparison();
}

window.addEventListener('beforeunload', (e) => {
    if (document.getElementById('phase-tournament').classList.contains('active')) {
        e.preventDefault();
        e.returnValue = '';
    }
});

document.addEventListener('DOMContentLoaded', () => {
    showPhase('upload');
    initUpload();
    resumeTournament();
});
