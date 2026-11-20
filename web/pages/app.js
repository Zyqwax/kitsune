let allTeams = [];
let currentFixtures = [];
let selectedFixture = null;
let manualDraft = null;
let lastPredictionData = null;
let historyItems = [];
let activeHistoryId = null;
let authState = { authenticated: false, username: null, daily_limit: 3, used_today: 0, remaining: 3 };
let authMode = 'login';
let searchTimer = null;
let availableModels = [];
let activeModelId = 'kitsune-rich-v1';

function modelIconSvg(id, accent) {
  if (id === 'kitsune-elo-v1') {
    return `<svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="${esc(accent || '#9fbaf5')}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M3 17l6-6 4 4 8-8"/><path d="M17 7h4v4"/></svg>`;
  }
  if (id === 'kitsune-ou-v1') {
    return `<svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="${esc(accent || '#f4cf79')}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M7 16V4m0 0L3 8m4-4l4 4"/><path d="M17 8v12m0 0l4-4m-4 4l-4-4"/></svg>`;
  }
  if (id === 'kitsune-goal-range-v1') {
    return `<svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="${esc(accent || '#8ddfae')}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect x="3" y="12" width="4" height="8" rx="1"/><rect x="10" y="6" width="4" height="14" rx="1"/><rect x="17" y="9" width="4" height="11" rx="1"/></svg>`;
  }
  if (id === 'kitsune-btts-v1') {
    return `<svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="${esc(accent || '#f49b91')}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M4 8h13m0 0l-3-3m3 3l-3 3"/><path d="M20 16H7m0 0l3-3m-3 3l3 3"/></svg>`;
  }
  return `<svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="${esc(accent || '#c4ef75')}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M4 4l5 4 3-1 3 1 5-4-1 8-7 8-7-8z"/><circle cx="9.5" cy="12" r="1" fill="${esc(accent || '#c4ef75')}"/><circle cx="14.5" cy="12" r="1" fill="${esc(accent || '#c4ef75')}"/></svg>`;
}

function getModelMeta(id) {
  return availableModels.find(m => m.id === id) || null;
}

function renderModelExplainHtml(meta, fallbackId = '') {
  if (!meta) return `<div class="sub">${esc(fallbackId)}</div>`;
  return `
    <div class="model-explain-head">
      <strong>${esc(meta.name || meta.id)}</strong>
      <span class="pill">${esc(meta.badge || meta.version || '')}</span>
    </div>
    <div class="model-explain-target">Neyi tahmin eder? ${esc(meta.predicts || meta.tagline || '')}</div>
    <div class="sub">${esc(meta.description || '')}</div>
  `;
}

function renderModelsShowcase(models) {
  availableModels = models || [];
  const box = document.getElementById('modelCardsGrid');
  if (!box) return;
  box.innerHTML = availableModels.map(m => {
    const caps = (m.capabilities || []).map(c => `<span class="cap-pill">${esc(c)}</span>`).join('');
    const predictsBlock = m.predicts
      ? `<div class="model-predicts"><strong>Neyi Tahmin Eder?</strong><div>${esc(m.predicts)}</div></div>`
      : '';
    return `<div class="model-card">
      <div class="model-head">
        <div class="model-id-row">
          <div class="model-icon">${modelIconSvg(m.id, m.accent)}</div>
          <div>
            <h3 class="model-title">${esc(m.name || m.id)}</h3>
            <div class="model-tag">${esc(m.tagline || '')}</div>
          </div>
        </div>
        <span class="pill">${esc(m.badge || m.version || 'v1')}</span>
      </div>
      ${predictsBlock}
      <p class="model-desc">${esc(m.description || '')}</p>
      <div class="sub">Mimari: ${esc(m.architecture || '-')} · Sürüm: ${esc(m.version || 'v1')}</div>
      <div class="cap-list">${caps}</div>
    </div>`;
  }).join('');
}

function openAppScreen(push = true) {
  document.getElementById('landingPage').classList.add('hidden');
  document.getElementById('appShell').classList.remove('hidden');
  document.title = 'Maç Seçimi · Kitsune';
  if (push && window.location.pathname !== '/app') {
    history.pushState({ view: 'app' }, '', '/app');
  }
}

function openLandingScreen(push = true) {
  document.getElementById('appShell').classList.add('hidden');
  document.getElementById('landingPage').classList.remove('hidden');
  document.title = 'Kitsune — Zaman Kesimli 1X2 Futbol Tahmin Platformu';
  if (push && window.location.pathname !== '/') {
    history.pushState({ view: 'landing' }, '', '/');
  }
}

window.addEventListener('popstate', () => {
  if (window.location.pathname === '/app') openAppScreen(false);
  else openLandingScreen(false);
});

function selectResultModel(modelId) {
  activeModelId = modelId;
  if (lastPredictionData) renderPrediction(lastPredictionData);
}

function getGuestId() {
  let gid = localStorage.getItem('kitsune_guest_id');
  if (!gid) {
    gid = 'g_' + Math.random().toString(36).slice(2, 12) + Date.now().toString(36);
    localStorage.setItem('kitsune_guest_id', gid);
  }
  return gid;
}

function getAuthToken() {
  return localStorage.getItem('kitsune_auth_token') || '';
}

async function apiFetch(url, opts = {}) {
  const headers = new Headers(opts.headers || {});
  headers.set('X-Guest-Id', getGuestId());
  const tok = getAuthToken();
  if (tok) {
    headers.set('Authorization', 'Bearer ' + tok);
    headers.set('X-Session-Token', tok);
  }
  return fetch(url, { ...opts, headers });
}

async function parseJsonSafe(res) {
  const text = await res.text();
  try {
    return JSON.parse(text);
  } catch (e) {
    throw new Error(`Sunucu geçici yanıt veremedi (HTTP ${res.status}). Sayfayı yenileyip tekrar deneyin.`);
  }
}

function esc(s) {
  return String(s ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
}

function crestHtml(url, name, large = false) {
  const cls = large ? 'fx-crest-lg' : 'fx-crest';
  const phCls = large ? 'fx-crest-ph lg' : 'fx-crest-ph';
  const abbr = esc((name || '?').slice(0, 2).toUpperCase());
  if (!url) return `<span class="${phCls}">${abbr}</span>`;
  return `<img class="${cls}" src="${esc(url)}" alt="" loading="lazy" onerror="this.outerHTML='<span class=&quot;${phCls}&quot;>${abbr}</span>'" />`;
}

function pickLabel(code) {
  return { H: 'Ev Sahibi (MS1)', D: 'Beraberlik (MS0)', A: 'Deplasman (MS2)' }[code] || code;
}

function formatKickoffTr(iso) {
  if (!iso) return '-';
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return iso;
  return d.toLocaleDateString('tr-TR', { day: 'numeric', month: 'short' }) + ' · ' +
         d.toLocaleTimeString('tr-TR', { hour: '2-digit', minute: '2-digit' });
}

function toggleSidebar(open) {
  document.getElementById('sidebar').classList.toggle('open', open);
  document.getElementById('sidebarBackdrop').classList.toggle('open', open);
}

function showSelectScreen() {
  activeHistoryId = null;
  document.getElementById('screenSelect').classList.remove('hidden');
  document.getElementById('screenPredict').classList.add('hidden');
  document.getElementById('topbarTitle').textContent = 'Maç Seçimi';
  if (window.location.pathname === '/app') document.title = 'Maç Seçimi · Kitsune';
  renderHistory();
  toggleSidebar(false);
}

function showPredictScreen(title = 'Tahmin Onayı') {
  document.getElementById('screenSelect').classList.add('hidden');
  document.getElementById('screenPredict').classList.remove('hidden');
  document.getElementById('topbarTitle').textContent = title;
  document.title = `${title} · Kitsune`;
  toggleSidebar(false);
}

function updateQuotaUI(q) {
  if (!q) return;
  authState.daily_limit = q.daily_limit ?? authState.daily_limit;
  authState.used_today = q.used_today ?? authState.used_today;
  authState.remaining = q.remaining ?? Math.max(0, authState.daily_limit - authState.used_today);
  const pct = Math.max(0, Math.min(100, (authState.remaining / Math.max(1, authState.daily_limit)) * 100));
  document.getElementById('quotaNum').textContent = `${authState.remaining} / ${authState.daily_limit}`;
  document.getElementById('quotaFill').style.width = pct + '%';
  document.getElementById('quotaSub').textContent = authState.authenticated
    ? (authState.role === 'admin' ? `Admin · Günlük ${authState.daily_limit} hak` : `Üye · Günlük ${authState.daily_limit} hak`)
    : 'Misafir · 3/gün (Üye: 20/gün)';
  document.getElementById('mobileQuotaBadge').textContent = `Kalan Hak: ${authState.remaining}/${authState.daily_limit}`;
  document.getElementById('predictQuotaHint').textContent = `Kalan Hak: ${authState.remaining} / ${authState.daily_limit}`;
  document.getElementById('authUserLabel').textContent = authState.authenticated ? `@${authState.username}` : 'Misafir';
  const authBtn = document.getElementById('authActionBtn');
  if (authState.authenticated) {
    authBtn.textContent = 'Çıkış';
    authBtn.onclick = logoutAuth;
  } else {
    authBtn.textContent = 'Giriş / Kayıt';
    authBtn.onclick = openAuthModal;
  }
}

function renderHistory() {
  const box = document.getElementById('historyList');
  if (!historyItems.length) {
    box.innerHTML = '<div class="hist-empty">Henüz kayıtlı tahmin yok.</div>';
    return;
  }
  box.innerHTML = historyItems.map((h, i) => {
    const cls = activeHistoryId === h.id ? ' active' : '';
    return `<button type="button" class="hist-item${cls}" onclick="openHistoryItem(${i})">
      <div class="hist-title">${esc(h.home_label)} vs ${esc(h.away_label)}</div>
      <div class="hist-sub"><span>${esc(h.league_code)} · ${esc(h.pick_label)}</span><span>%${(Number(h.p_home)*100).toFixed(0)}</span></div>
    </button>`;
  }).join('');
}

function openHistoryItem(idx) {
  const item = historyItems[idx];
  if (!item || !item.payload) return;
  activeHistoryId = item.id;
  selectedFixture = null;
  manualDraft = null;
  const mi = item.payload.match_info || {};
  populateConfirmCard(mi.home_label, mi.away_label, '', '', `${mi.league_code || ''} · ${formatKickoffTr(mi.kickoff_utc)}`);
  document.getElementById('confirmCard').classList.add('hidden');
  const ld = document.getElementById('lineupDetails');
  if (ld) ld.open = false;
  showPredictScreen(`${mi.home_label} vs ${mi.away_label}`);
  renderPrediction(item.payload);
  renderHistory();
}

async function refreshAuthStatus() {
  try {
    const res = await apiFetch('/v1/auth/status');
    const data = await res.json();
    if (res.ok) {
      authState = data;
      historyItems = data.history || [];
      updateQuotaUI(data);
      renderHistory();
    }
  } catch (e) {}
}

function openAuthModal() {
  document.getElementById('authErr').classList.add('hidden');
  document.getElementById('authModal').classList.remove('hidden');
}

function closeAuthModal() {
  document.getElementById('authModal').classList.add('hidden');
}

function setAuthMode(mode) {
  authMode = mode;
  document.getElementById('tabLogin').classList.toggle('active', mode === 'login');
  document.getElementById('tabReg').classList.toggle('active', mode === 'register');
  document.getElementById('authSubmitBtn').textContent = mode === 'login' ? 'Giriş Yap' : 'Kayıt Ol';
}

async function submitAuth() {
  const err = document.getElementById('authErr');
  err.classList.add('hidden');
  const username = document.getElementById('authUser').value.trim();
  const password = document.getElementById('authPass').value;
  const url = authMode === 'login' ? '/v1/auth/login' : '/v1/auth/register';
  try {
    const res = await apiFetch(url, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ username, password }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error?.message || 'İşlem başarısız');
    if (data.token) localStorage.setItem('kitsune_auth_token', data.token);
    authState = data;
    historyItems = data.history || [];
    updateQuotaUI(data);
    renderHistory();
    closeAuthModal();
  } catch (e) {
    err.textContent = e.message;
    err.classList.remove('hidden');
  }
}

async function logoutAuth() {
  await apiFetch('/v1/auth/logout', { method: 'POST', body: '{}' });
  localStorage.removeItem('kitsune_auth_token');
  await refreshAuthStatus();
}

function applyDrawMargin(modelOut, dmRaw) {
  const dm = Math.max(0, Math.min(Number(dmRaw) || 0, 0.50));
  const rawH = modelOut.raw_p_home ?? modelOut.p_home;
  const rawD = modelOut.raw_p_draw ?? modelOut.p_draw;
  const rawA = modelOut.raw_p_away ?? modelOut.p_away;
  const wD = rawD * Math.exp(dm * 3.5);
  const total = Math.max(rawH + wD + rawA, 1e-12);
  const ph = rawH / total, pd = wD / total, pa = rawA / total;
  let balanced = modelOut.argmax_pick;
  if (pd >= Math.max(ph, pa) - dm || (Math.abs(ph - pa) <= dm && pd >= 0.22)) {
    balanced = 'D';
  } else {
    balanced = ph >= pd && ph >= pa ? 'H' : (pa >= pd && pa >= ph ? 'A' : 'D');
  }
  return {
    p_home: ph, p_draw: pd, p_away: pa,
    odds_ms1: 1.0 / Math.max(ph, 1e-6),
    odds_ms0: 1.0 / Math.max(pd, 1e-6),
    odds_ms2: 1.0 / Math.max(pa, 1e-6),
    argmax_label: modelOut.argmax_label,
    balanced_label: pickLabel(balanced),
  };
}

function onDrawMarginChange(val) {
  const num = Number.parseFloat(val) || 0;
  document.getElementById('drawMarginVal').textContent = num.toFixed(2);
  if (lastPredictionData) renderPrediction(lastPredictionData, num);
}

async function initApp() {
  if (window.location.pathname === '/app') openAppScreen(false);
  else openLandingScreen(false);
  const tomorrow = new Date(Date.now() + 24 * 3600 * 1000);
  document.getElementById('kickoffInput').value = tomorrow.toISOString().slice(0, 16);
  try {
    const [hRes, tRes, mRes] = await Promise.all([apiFetch('/health'), apiFetch('/v1/teams'), apiFetch('/v1/models')]);
    const health = await hRes.json();
    const tData = await tRes.json();
    const mData = await mRes.json();
    document.getElementById('statusBadge').textContent = `${health.total_matches.toLocaleString('tr-TR')} maç`;
    document.getElementById('landingStatsBadge').textContent = `${health.total_matches.toLocaleString('tr-TR')} maç · ${health.total_teams} takım`;
    renderModelsShowcase(mData.data || []);

    allTeams = tData.teams || [];
    const sel = document.getElementById('leagueSel');
    const entries = Object.entries(tData.leagues || {});
    sel.add(new Option('UEFA — Avrupa Kupaları', 'UEFA', true, true));
    for (const [code, name] of entries) {
      if (code !== 'UEFA') sel.add(new Option(`${code} — ${name}`, code));
    }
    filterTeams();
  } catch (e) {
    document.getElementById('statusBadge').textContent = 'Bağlantı hatası';
  }
  await Promise.all([refreshAuthStatus(), loadFixtures()]);
}

function onFixtureSearchInput() {
  clearTimeout(searchTimer);
  searchTimer = setTimeout(loadFixtures, 320);
}

async function loadFixtures() {
  const box = document.getElementById('fixtureList');
  const lg = document.getElementById('fixtureLeagueSel').value;
  const q = document.getElementById('fixtureSearch').value.trim();
  box.innerHTML = '<div class="fx-empty">Fikstürler yükleniyor…</div>';
  try {
    const res = await apiFetch(`/v1/fixtures?league=${encodeURIComponent(lg)}&q=${encodeURIComponent(q)}`);
    const data = await parseJsonSafe(res);
    if (!res.ok) throw new Error(data.error?.message || 'Fikstür alınamadı');
    currentFixtures = data.fixtures || [];
    renderFixtures(currentFixtures);
  } catch (e) {
    box.innerHTML = `<div class="fx-empty">${esc(e.message)}</div>`;
  }
}

function renderFixtures(fixtures) {
  const box = document.getElementById('fixtureList');
  if (!fixtures.length) {
    box.innerHTML = '<div class="fx-empty">Gelecek maç bulunamadı.</div>';
    return;
  }
  box.innerHTML = fixtures.map((fx, idx) => {
    const activeCls = selectedFixture && selectedFixture.event_id === fx.event_id ? ' active' : '';
    return `<button type="button" class="fx-row${activeCls}" onclick="selectFixture(${idx})">
      <span class="fx-side home">${crestHtml(fx.home_logo, fx.home_name)}<span class="fx-name">${esc(fx.home_name)}</span></span>
      <span class="fx-dash">-</span>
      <span class="fx-side away"><span class="fx-name">${esc(fx.away_name)}</span>${crestHtml(fx.away_logo, fx.away_name)}</span>
      <span class="fx-time"><span class="fx-lg">${esc(fx.league_code)}</span><span>${esc(formatKickoffTr(fx.kickoff_utc))}</span></span>
    </button>`;
  }).join('');
}

function populateConfirmCard(hName, aName, hLogo, aLogo, metaText) {
  document.getElementById('confHomeName').textContent = hName;
  document.getElementById('confAwayName').textContent = aName;
  document.getElementById('confHomeLogo').innerHTML = crestHtml(hLogo, hName, true);
  document.getElementById('confAwayLogo').innerHTML = crestHtml(aLogo, aName, true);
  document.getElementById('confMeta').textContent = metaText;
}

function selectFixture(idx) {
  const fx = currentFixtures[idx];
  if (!fx) return;
  selectedFixture = fx;
  manualDraft = null;
  activeHistoryId = null;
  lastPredictionData = null;
  document.getElementById('confirmCard').classList.remove('hidden');
  document.getElementById('resultCard').classList.add('hidden');
  document.getElementById('lineupCard').classList.add('hidden');
  const ld = document.getElementById('lineupDetails');
  if (ld) ld.open = false;
  document.getElementById('predictErr').classList.add('hidden');
  populateConfirmCard(
    fx.home_name, fx.away_name, fx.home_logo, fx.away_logo,
    `${fx.league_name} · ${formatKickoffTr(fx.kickoff_utc)}`
  );
  renderFixtures(currentFixtures);
  showPredictScreen(`${fx.home_name} vs ${fx.away_name}`);
}

function selectManualMatch() {
  const errBox = document.getElementById('selectErr');
  errBox.classList.add('hidden');
  const home = teamValue('homeInput'), away = teamValue('awayInput');
  if (!home || !away) {
    errBox.textContent = 'Lütfen iki takımı da girin.';
    errBox.classList.remove('hidden');
    return;
  }
  if (home.toLocaleLowerCase('tr-TR') === away.toLocaleLowerCase('tr-TR')) {
    errBox.textContent = 'Ev sahibi ve deplasman takımları farklı olmalı.';
    errBox.classList.remove('hidden');
    return;
  }
  const koRaw = document.getElementById('kickoffInput').value;
  if (!koRaw) {
    errBox.textContent = 'Lütfen maç saatini girin.';
    errBox.classList.remove('hidden');
    return;
  }
  selectedFixture = null;
  activeHistoryId = null;
  lastPredictionData = null;
  const lg = document.getElementById('leagueSel').value;
  manualDraft = { home, away, league_code: lg, kickoff_utc: koRaw + ':00Z' };
  document.getElementById('confirmCard').classList.remove('hidden');
  document.getElementById('resultCard').classList.add('hidden');
  document.getElementById('lineupCard').classList.add('hidden');
  const ld = document.getElementById('lineupDetails');
  if (ld) ld.open = false;
  document.getElementById('predictErr').classList.add('hidden');
  populateConfirmCard(
    document.getElementById('homeInput').value.trim(),
    document.getElementById('awayInput').value.trim(),
    '', '', `${lg} · ${formatKickoffTr(manualDraft.kickoff_utc)}`
  );
  showPredictScreen('Tahmin Onayı');
}

function filterTeams() {
  const lg = document.getElementById('leagueSel').value;
  const list = (lg === 'UEFA' || lg === 'UCL' || lg === 'UEL' || lg === 'UECL')
    ? allTeams
    : allTeams.filter(t => t.league === lg);
  for (const id of ['homeList', 'awayList']) {
    const datalist = document.getElementById(id);
    datalist.replaceChildren(...list.map(t => new Option(t.label, t.label)));
  }
}

function teamValue(id) {
  const value = document.getElementById(id).value.trim();
  return allTeams.find(t => t.label === value)?.team_id || value;
}

function collectCustomLineup() {
  const selects = document.querySelectorAll('#squadColumns select[data-side][data-pid]');
  if (!selects.length) return null;
  const res = { home_starter_ids: [], home_bench_ids: [], away_starter_ids: [], away_bench_ids: [] };
  selects.forEach(sel => {
    const side = sel.dataset.side, pid = sel.dataset.pid, role = sel.value;
    if (role === 'starter') res[`${side}_starter_ids`].push(pid);
    else if (role === 'bench') res[`${side}_bench_ids`].push(pid);
  });
  return res;
}

async function runPredict(useCustomLineup = false) {
  const btn = document.getElementById('predictBtn');
  const errBox = document.getElementById('predictErr');
  errBox.classList.add('hidden');
  btn.disabled = true;
  try {
    let body;
    if (selectedFixture) {
      body = {
        home: selectedFixture.home_team_id || selectedFixture.home_name,
        away: selectedFixture.away_team_id || selectedFixture.away_name,
        league_code: selectedFixture.league_code,
        kickoff_utc: selectedFixture.kickoff_utc,
        event_id: selectedFixture.event_id,
        espn_league_slug: selectedFixture.espn_league_slug,
        home_espn_id: selectedFixture.home_espn_id,
        away_espn_id: selectedFixture.away_espn_id,
        horizon: document.getElementById('horizonSel').value,
        draw_margin: parseFloat(document.getElementById('drawMargin').value),
        include_lineup: true,
      };
    } else if (manualDraft) {
      body = {
        ...manualDraft,
        horizon: document.getElementById('horizonSel').value,
        draw_margin: parseFloat(document.getElementById('drawMargin').value),
        include_lineup: true,
      };
    } else {
      throw new Error('Önce bir maç seçin.');
    }
    if (useCustomLineup) body.custom_lineup = collectCustomLineup();

    const res = await apiFetch('/v1/predict', {
      method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body),
    });
    const data = await parseJsonSafe(res);
    if (!res.ok) throw new Error(data.error?.message || 'Tahmin hatası');
    if (data.quota) updateQuotaUI(data.quota);
    if (data.history_id) activeHistoryId = data.history_id;
    renderPrediction(data);
    await refreshAuthStatus();
  } catch (e) {
    errBox.textContent = e.message;
    errBox.classList.remove('hidden');
  } finally {
    btn.disabled = false;
  }
}

async function refreshOfficialLineup() {
  const btn = document.getElementById('refreshLineupBtn');
  btn.disabled = true;
  try {
    const params = new URLSearchParams();
    if (selectedFixture) {
      params.set('event_id', selectedFixture.event_id || '');
      params.set('league', selectedFixture.league_code || '');
      params.set('espn_league_slug', selectedFixture.espn_league_slug || '');
      params.set('home_espn_id', selectedFixture.home_espn_id || '');
      params.set('away_espn_id', selectedFixture.away_espn_id || '');
      params.set('home', selectedFixture.home_name || '');
      params.set('away', selectedFixture.away_name || '');
    } else if (manualDraft) {
      params.set('league', manualDraft.league_code);
      params.set('home', manualDraft.home);
      params.set('away', manualDraft.away);
    }
    params.set('force_refresh', 'true');
    const res = await apiFetch('/v1/lineup?' + params.toString());
    const lu = await res.json();
    if (res.ok && lastPredictionData) {
      lastPredictionData.lineup = lu;
      renderLineup(lu, lastPredictionData.models['kitsune-rich-v1'], lastPredictionData.key_features);
    }
  } finally {
    btn.disabled = false;
  }
}

function renderPrediction(data, overrideDm = null) {
  lastPredictionData = data;
  const dm = overrideDm !== null ? overrideDm : (Number.parseFloat(document.getElementById('drawMargin')?.value) || 0);
  const m = data.match_info;
  const modelsMap = data.models || {};
  if (!modelsMap[activeModelId]) {
    activeModelId = modelsMap['kitsune-rich-v1'] ? 'kitsune-rich-v1' : (Object.keys(modelsMap)[0] || 'kitsune-rich-v1');
  }
  const activeId = activeModelId;
  const kf = data.key_features || {};

  document.getElementById('resultCard').classList.remove('hidden');
  document.getElementById('resTitle').textContent = `${m.home_label} vs ${m.away_label}`;
  document.getElementById('resMeta').textContent =
    `${m.league_name} (${m.horizon}) · Kesim: ${m.cutoff_at} · Maç: ${m.home_matches_found} / ${m.away_matches_found}`;

  const badgeSquad = document.getElementById('badgeSquad');
  if (m.lineup_status === 'resmi') {
    badgeSquad.textContent = 'Resmi Kadro';
    badgeSquad.className = 'pill pill-ok';
  } else if (m.lineup_status === 'beklenen') {
    badgeSquad.textContent = 'Tahmini Kadro';
    badgeSquad.className = 'pill pill-warn';
  } else {
    badgeSquad.textContent = 'Kadro Yok';
    badgeSquad.className = 'pill';
  }

  const tabsOrder = availableModels.length
    ? availableModels.map(x => x.id)
    : Object.keys(modelsMap);
  document.getElementById('resultModelTabs').innerHTML = tabsOrder
    .filter(id => modelsMap[id])
    .map(id => {
      const meta = getModelMeta(id);
      const lbl = meta ? meta.name : id;
      return `<button type="button" class="model-tab-btn${id === activeId ? ' active' : ''}" onclick="selectResultModel('${esc(id)}')">${esc(lbl)}</button>`;
    }).join('');

  document.getElementById('resModelInfo').innerHTML = renderModelExplainHtml(getModelMeta(activeId), activeId);

  const view1x2 = document.getElementById('view1x2');
  const viewOu = document.getElementById('viewOverUnder');
  const viewGr = document.getElementById('viewGoalRange');
  const viewBt = document.getElementById('viewBtts');
  view1x2.classList.add('hidden');
  viewOu.classList.add('hidden');
  viewGr.classList.add('hidden');
  viewBt.classList.add('hidden');

  const renderOuCardHtml = (lo, titleText, isPrimary) => {
    const oPct = (lo.p_over * 100).toFixed(1);
    const uPct = (lo.p_under * 100).toFixed(1);
    const overWin = lo.p_over >= lo.p_under;
    return `<div class="ou-card${isPrimary ? ' primary' : ''}">
      <div class="ou-head">
        <span>${esc(titleText)}</span>
        <span class="pill">${esc(lo.pick)} (%${(lo.pick_prob * 100).toFixed(1)})</span>
      </div>
      <div class="prob-bar" style="height:8px;margin:6px 0;">
        <div class="seg-h" style="width:${oPct}%;"></div>
        <div class="seg-a" style="width:${uPct}%;"></div>
      </div>
      <div class="ou-sides">
        <div class="ou-side${overWin ? ' win' : ''}">
          <div class="ou-side-lbl">${esc(lo.over_code)} · Üst</div>
          <div class="ou-side-val">%${oPct}</div>
          <div class="odd-prob">Adil Oran: ${Number(lo.odds_over).toFixed(2)}</div>
        </div>
        <div class="ou-side${!overWin ? ' win' : ''}">
          <div class="ou-side-lbl">${esc(lo.under_code)} · Alt</div>
          <div class="ou-side-val">%${uPct}</div>
          <div class="odd-prob">Adil Oran: ${Number(lo.odds_under).toFixed(2)}</div>
        </div>
      </div>
    </div>`;
  };

  if (activeId === 'kitsune-ou-v1' && modelsMap['kitsune-ou-v1']) {
    viewOu.classList.remove('hidden');
    const ou = modelsMap['kitsune-ou-v1'];
    document.getElementById('badgeArgmax').textContent = `2.5 Ana: ${ou.pick_label} (${ou.pick})`;
    document.getElementById('badgeBalanced').textContent = `En Güçlü: ${ou.balanced_label}`;

    const pOverPct = (ou.p_over * 100).toFixed(1);
    const pUnderPct = (ou.p_under * 100).toFixed(1);
    document.getElementById('barOuOver').style.width = pOverPct + '%';
    document.getElementById('barOuUnder').style.width = pUnderPct + '%';
    const gShift = Number(ou.squad_goal_shift || 0);
    const shiftTxt = gShift ? ` · Kadro Gol Kayması: ${gShift >= 0 ? '+' : ''}${gShift.toFixed(2)}` : '';
    const teamExpTxt = (ou.expected_home_goals !== undefined && ou.expected_away_goals !== undefined)
      ? ` (Ev: ${Number(ou.expected_home_goals).toFixed(2)} · Dep: ${Number(ou.expected_away_goals).toFixed(2)})`
      : '';
    document.getElementById('ouMetaLine').textContent =
      `Beklenen Toplam Gol: ${Number(ou.expected_total_goals).toFixed(2)}${teamExpTxt} · 2.5 Üst %${pOverPct} / 2.5 Alt %${pUnderPct}${shiftTxt}`;

    const lineOrder = ['1.5', '2.5', '3.5', '4.5'];
    document.getElementById('ouLinesGrid').innerHTML = lineOrder
      .filter(ln => ou.lines && ou.lines[ln])
      .map(ln => renderOuCardHtml(ou.lines[ln], `${ln} Alt / Üst`, ln === '2.5'))
      .join('');

    const tl = ou.team_lines || {};
    const teamCards = [];
    for (const [sideKey, sideTitle] of [['home', 'Ev Sahibi'], ['away', 'Deplasman']]) {
      for (const ln of ['0.5', '1.5']) {
        if (tl[sideKey] && tl[sideKey][ln]) {
          teamCards.push(renderOuCardHtml(tl[sideKey][ln], `${sideTitle} ${ln} Alt / Üst`, ln === '0.5'));
        }
      }
    }
    document.getElementById('ouTeamLinesGrid').innerHTML = teamCards.join('');
  } else if (activeId === 'kitsune-btts-v1' && modelsMap['kitsune-btts-v1']) {
    viewBt.classList.remove('hidden');
    const bt = modelsMap['kitsune-btts-v1'];
    document.getElementById('badgeArgmax').textContent = `KG Tahmini: ${bt.pick} (${bt.pick_code})`;
    document.getElementById('badgeBalanced').textContent = `Senaryo: ${bt.balanced_label}`;

    const yesPct = (bt.p_yes * 100).toFixed(1);
    const noPct = (bt.p_no * 100).toFixed(1);
    document.getElementById('barBttsYes').style.width = yesPct + '%';
    document.getElementById('barBttsNo').style.width = noPct + '%';
    document.getElementById('bttsMetaLine').textContent =
      `Beklenen Gol -> Ev: ${Number(bt.expected_home_goals).toFixed(2)} · Dep: ${Number(bt.expected_away_goals).toFixed(2)} · KG Var %${yesPct} / KG Yok %${noPct}`;

    const yesWin = bt.p_yes >= bt.p_no;
    document.getElementById('bttsCardsGrid').innerHTML = `
      <div class="odd-box" style="${yesWin ? 'border-color:rgba(141,223,174,.55);' : ''}">
        <div class="odd-title">KG Var (İki Takım da Gol Atar)</div>
        <div class="odd-val">${Number(bt.odds_yes).toFixed(2)}</div>
        <div class="odd-prob">%${yesPct} Olasılık</div>
      </div>
      <div class="odd-box" style="${!yesWin ? 'border-color:rgba(159,186,245,.55);' : ''}">
        <div class="odd-title">KG Yok (En Az Biri Gol Atamaz)</div>
        <div class="odd-val">${Number(bt.odds_no).toFixed(2)}</div>
        <div class="odd-prob">%${noPct} Olasılık</div>
      </div>
    `;

    document.getElementById('bttsTeamScoreGrid').innerHTML = `
      <div class="gr-chip">
        <div class="gr-chip-title">Ev Sahibi Gol Atar (1+)</div>
        <div class="gr-chip-prob">%${(bt.p_home_scores * 100).toFixed(1)}</div>
        <div class="odd-prob">Adil Oran: ${Number(bt.odds_home_scores).toFixed(2)}</div>
      </div>
      <div class="gr-chip">
        <div class="gr-chip-title">Deplasman Gol Atar (1+)</div>
        <div class="gr-chip-prob">%${(bt.p_away_scores * 100).toFixed(1)}</div>
        <div class="odd-prob">Adil Oran: ${Number(bt.odds_away_scores).toFixed(2)}</div>
      </div>
    `;

    const sc = bt.scenarios || {};
    const scOrder = ['both', 'home_only', 'away_only', 'none'];
    document.getElementById('bttsScenariosGrid').innerHTML = scOrder
      .filter(k => sc[k])
      .map(k => {
        const obj = sc[k];
        const isBest = bt.balanced_pick === k;
        return `<div class="gr-chip${isBest ? ' win' : ''}">
          <div class="gr-chip-title">${esc(obj.label.split(' (')[0])}</div>
          <div class="gr-chip-prob">%${(obj.prob * 100).toFixed(1)}</div>
          <div class="odd-prob">Oran: ${Number(obj.odds).toFixed(2)}</div>
        </div>`;
      }).join('');
  } else if (activeId === 'kitsune-goal-range-v1' && modelsMap['kitsune-goal-range-v1']) {
    viewGr.classList.remove('hidden');
    const gr = modelsMap['kitsune-goal-range-v1'];
    document.getElementById('badgeArgmax').textContent = `Ayrık Tercih: ${gr.pick_label} (%${(gr.pick_prob * 100).toFixed(1)})`;
    document.getElementById('badgeBalanced').textContent = `Esnek: ${gr.balanced_label}`;

    const dj = gr.disjoint_ranges || {};
    document.getElementById('barGr01').style.width = ((dj['0-1']?.prob || 0) * 100).toFixed(1) + '%';
    document.getElementById('barGr23').style.width = ((dj['2-3']?.prob || 0) * 100).toFixed(1) + '%';
    document.getElementById('barGr45').style.width = ((dj['4-5']?.prob || 0) * 100).toFixed(1) + '%';
    document.getElementById('barGr6p').style.width = ((dj['6+']?.prob || 0) * 100).toFixed(1) + '%';
    document.getElementById('grMetaLine').textContent =
      `Beklenen Toplam Gol: ${Number(gr.expected_total_goals).toFixed(2)} · Mavi: 0-1 · Yeşil: 2-3 · Sarı: 4-5 · Açık Yeşil: 6+`;

    const djOrder = ['0-1', '2-3', '4-5', '6+'];
    document.getElementById('grDisjointGrid').innerHTML = djOrder
      .filter(k => dj[k])
      .map(k => {
        const obj = dj[k];
        const isBest = gr.pick === k;
        return `<div class="gr-chip${isBest ? ' win' : ''}">
          <div class="gr-chip-title">${esc(obj.label)}</div>
          <div class="gr-chip-prob">%${(obj.prob * 100).toFixed(1)}</div>
          <div class="odd-prob">Oran: ${Number(obj.odds).toFixed(2)}</div>
        </div>`;
      }).join('');

    const pop = gr.popular_ranges || {};
    const popOrder = ['0-2', '1-2', '1-3', '2-4', '3-4', '3-5', '3-6', '4-5', '4-6'];
    document.getElementById('grPopularGrid').innerHTML = popOrder
      .filter(k => pop[k])
      .map(k => {
        const obj = pop[k];
        const isBest = gr.balanced_pick === k;
        return `<div class="gr-chip${isBest ? ' win' : ''}">
          <div class="gr-chip-title">${esc(obj.label)}</div>
          <div class="gr-chip-prob">%${(obj.prob * 100).toFixed(1)}</div>
          <div class="odd-prob">Oran: ${Number(obj.odds).toFixed(2)}</div>
        </div>`;
      }).join('');

    const ex = gr.exact_goals || {};
    const exOrder = ['0', '1', '2', '3', '4', '5', '6+'];
    document.getElementById('grExactGrid').innerHTML = exOrder
      .filter(k => ex[k] !== undefined)
      .map(k => {
        const p = Number(ex[k]);
        return `<div class="gr-chip">
          <div class="gr-chip-title">${esc(k)} Gol</div>
          <div class="gr-chip-prob">%${(p * 100).toFixed(1)}</div>
          <div class="odd-prob">Oran: ${(1.0 / Math.max(p, 1e-6)).toFixed(2)}</div>
        </div>`;
      }).join('');
  } else {
    view1x2.classList.remove('hidden');
    const main1x2Id = activeId === 'kitsune-elo-v1' ? 'kitsune-elo-v1' : 'kitsune-rich-v1';
    const altId = main1x2Id === 'kitsune-rich-v1' ? 'kitsune-elo-v1' : 'kitsune-rich-v1';
    const richRaw = modelsMap[main1x2Id] || modelsMap['kitsune-rich-v1'];
    const r = applyDrawMargin(richRaw, dm);
    const el = applyDrawMargin(modelsMap[altId] || richRaw, dm);
    const altTag = altId === 'kitsune-elo-v1' ? 'Elo' : 'Rich';

    document.getElementById('badgeArgmax').textContent = `Standart: ${r.argmax_label}`;
    document.getElementById('badgeBalanced').textContent = `Dengeli: ${r.balanced_label}`;

    const ph = (r.p_home * 100).toFixed(1), pd = (r.p_draw * 100).toFixed(1), pa = (r.p_away * 100).toFixed(1);
    document.getElementById('barH').style.width = ph + '%';
    document.getElementById('barD').style.width = pd + '%';
    document.getElementById('barA').style.width = pa + '%';

    document.getElementById('oddH').textContent = r.odds_ms1.toFixed(2);
    document.getElementById('oddD').textContent = r.odds_ms0.toFixed(2);
    document.getElementById('oddA').textContent = r.odds_ms2.toFixed(2);
    document.getElementById('probH').textContent = `%${ph} (${altTag}: ${el.odds_ms1.toFixed(2)})`;
    document.getElementById('probD').textContent = `%${pd} (${altTag}: ${el.odds_ms0.toFixed(2)})`;
    document.getElementById('probA').textContent = `%${pa} (${altTag}: ${el.odds_ms2.toFixed(2)})`;
  }

  const expGoals = kf.expected_total_goals ?? modelsMap['kitsune-ou-v1']?.expected_total_goals;
  const shiftVal = kf.squad_elo_shift ?? 0;
  const shiftStr = (shiftVal >= 0 ? '+' : '') + Number(shiftVal).toFixed(1);
  const stats = [
    ['Ev Elo', kf.elo_home?.toFixed(0) ?? '-'],
    ['Dep Elo', kf.elo_away?.toFixed(0) ?? '-'],
    ['Elo Farkı', (kf.elo_cross_diff >= 0 ? '+' : '') + (kf.elo_cross_diff?.toFixed(1) ?? '-')],
    ['Beklenen Gol', expGoals !== undefined && expGoals !== null ? Number(expGoals).toFixed(2) : '-'],
    ['Kadro Etkisi', shiftStr],
    ['Ev Gol (EWM)', kf.home_goals_for_ewm?.toFixed(2) ?? '-'],
    ['Dep Gol (EWM)', kf.away_goals_for_ewm?.toFixed(2) ?? '-'],
    ['H2H', `${kf.h2h_matches ?? 0} maç (${kf.h2h_home_gd_shrunk ?? 0})`],
  ];
  document.getElementById('statsGrid').innerHTML = stats.map(
    ([k, v]) => `<div class="stat-item"><div class="stat-k">${k}</div><div class="stat-v">${v}</div></div>`
  ).join('');

  const qCards = [];
  if (modelsMap['kitsune-rich-v1']) {
    const rSum = applyDrawMargin(modelsMap['kitsune-rich-v1'], dm);
    qCards.push(`<button type="button" class="quick-card" onclick="selectResultModel('kitsune-rich-v1')">
      <div class="odd-title">1X2 · Kitsune Rich v1</div>
      <div class="stat-v">${esc(rSum.balanced_label)}</div>
      <div class="odd-prob">%${(rSum.p_home*100).toFixed(0)} / %${(rSum.p_draw*100).toFixed(0)} / %${(rSum.p_away*100).toFixed(0)}</div>
    </button>`);
  }
  if (modelsMap['kitsune-ou-v1']) {
    const ouSum = modelsMap['kitsune-ou-v1'];
    qCards.push(`<button type="button" class="quick-card" onclick="selectResultModel('kitsune-ou-v1')">
      <div class="odd-title">Alt/Üst · Kitsune Alt/Üst v1</div>
      <div class="stat-v">${esc(ouSum.pick_label)} (${esc(ouSum.pick)})</div>
      <div class="odd-prob">2.5Ü %${(ouSum.p_over*100).toFixed(1)} · 2.5A %${(ouSum.p_under*100).toFixed(1)}</div>
    </button>`);
  }
  if (modelsMap['kitsune-goal-range-v1']) {
    const grSum = modelsMap['kitsune-goal-range-v1'];
    const p12 = grSum.popular_ranges?.['1-2']?.prob;
    const p02 = grSum.popular_ranges?.['0-2']?.prob;
    qCards.push(`<button type="button" class="quick-card" onclick="selectResultModel('kitsune-goal-range-v1')">
      <div class="odd-title">Gol Aralığı · Kitsune v1</div>
      <div class="stat-v">${esc(grSum.pick_label)} (%${(grSum.pick_prob*100).toFixed(1)})</div>
      <div class="odd-prob">1-2: %${p12 ? (p12*100).toFixed(1) : '-'} · 0-2: %${p02 ? (p02*100).toFixed(1) : '-'}</div>
    </button>`);
  }
  if (modelsMap['kitsune-btts-v1']) {
    const btSum = modelsMap['kitsune-btts-v1'];
    qCards.push(`<button type="button" class="quick-card" onclick="selectResultModel('kitsune-btts-v1')">
      <div class="odd-title">KG Var/Yok · Kitsune v1</div>
      <div class="stat-v">${esc(btSum.pick_label)} (%${(btSum.pick_prob*100).toFixed(1)})</div>
      <div class="odd-prob">Var %${(btSum.p_yes*100).toFixed(1)} · Yok %${(btSum.p_no*100).toFixed(1)}</div>
    </button>`);
  }
  document.getElementById('allModelsOverview').innerHTML = qCards.length
    ? `<div class="quick-summary-grid">${qCards.join('')}</div>`
    : '';

  const lineupBase = modelsMap['kitsune-rich-v1'] || modelsMap[activeId] || {};
  renderLineup(data.lineup, lineupBase, kf);
}

function renderLineup(lineup, richRaw, kf) {
  const card = document.getElementById('lineupCard');
  if (!lineup || lineup.status === 'bilinmiyor') {
    card.classList.add('hidden');
    return;
  }
  card.classList.remove('hidden');
  const statusText = lineup.status === 'resmi' ? 'Resmi Kadro' : 'Tahmini Kadro';
  const customNote = lineup.is_custom ? ' · Düzenlendi' : '';
  const baseNote = (richRaw.base_p_home !== undefined)
    ? ` · Baz: %${(richRaw.base_p_home*100).toFixed(1)} / %${(richRaw.base_p_draw*100).toFixed(1)} / %${(richRaw.base_p_away*100).toFixed(1)}`
    : '';
  document.getElementById('lineupMeta').textContent = statusText + customNote + baseNote;

  const hm = lineup.home?.metrics || {};
  const am = lineup.away?.metrics || {};
  const sStats = [
    ['Ev 11 / Yedek', `${hm.xi_strength ?? '-'} / ${hm.bench_strength ?? '-'}`],
    ['Dep 11 / Yedek', `${am.xi_strength ?? '-'} / ${am.bench_strength ?? '-'}`],
    ['Omurga', `%${Math.round((hm.backbone_continuity ?? 0)*100)} vs %${Math.round((am.backbone_continuity ?? 0)*100)}`],
    ['Tamlık', `${hm.completeness_delta ?? 0} vs ${am.completeness_delta ?? 0}`],
  ];
  document.getElementById('squadStatsGrid').innerHTML = sStats.map(
    ([k, v]) => `<div class="stat-item"><div class="stat-k">${k}</div><div class="stat-v">${v}</div></div>`
  ).join('');

  const renderPlayer = (p, side, role) => {
    const subMeta = p.pos_group === 'GK'
      ? `11:${p.starts} · Kurt:${p.saves}`
      : `11:${p.starts} · G:${p.goals} · A:${p.assists}`;
    return `<div class="pl-row">
      <span class="pl-pos">${esc(p.pos_group)}</span>
      <div style="min-width:0;">
        <div class="pl-name">${esc(p.name)}</div>
        <div class="pl-meta">${esc(subMeta)}</div>
      </div>
      <span class="pl-rate">${Number(p.rating).toFixed(1)}</span>
      <select class="pl-role" data-side="${side}" data-pid="${esc(p.player_id)}">
        <option value="starter"${role==='starter'?' selected':''}>İlk 11</option>
        <option value="bench"${role==='bench'?' selected':''}>Yedek</option>
        <option value="out"${role==='out'?' selected':''}>Dışı</option>
      </select>
    </div>`;
  };

  const renderCol = (sideData, side, titlePrefix) => {
    const starters = sideData?.starters || [];
    const bench = sideData?.bench || [];
    const out = sideData?.out || [];
    const fm = sideData?.formation ? ` (${esc(sideData.formation)})` : '';
    return `<div class="squad-col">
      <h3><span>${titlePrefix}: ${esc(sideData?.team_name || '')}${fm}</span><span class="hint">${starters.length} + ${bench.length}</span></h3>
      <div class="squad-sub">İlk 11 (${starters.length})</div>
      ${starters.map(p => renderPlayer(p, side, 'starter')).join('') || '<div class="hint">Oyuncu yok</div>'}
      <div class="squad-sub">Yedekler (${bench.length})</div>
      ${bench.map(p => renderPlayer(p, side, 'bench')).join('') || '<div class="hint">Yedek yok</div>'}
      ${out.length ? `<details style="margin-top:8px;padding-top:8px;"><summary class="hint">Diğer (${out.length})</summary>${out.map(p => renderPlayer(p, side, 'out')).join('')}</details>` : ''}
    </div>`;
  };

  document.getElementById('squadColumns').innerHTML =
    renderCol(lineup.home, 'home', 'Ev') + renderCol(lineup.away, 'away', 'Dep');
}

initApp();
