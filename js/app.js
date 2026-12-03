/* Baguio Road Access: road closure explorer
 * Static app: all results are precomputed by scripts/export_data.py into /data.
 * Nothing is simulated in the browser; clicking a road looks up its saved results.
 */
(function () {
  "use strict";

  // ---------------------------------------------------------------- state
  const state = {
    model: "hgb",          // "hgb" (default) or "rf"
    colorMode: "sim",      // "sim" | "pred" | "err"
    basemap: "satellite",        // "map" | "satellite"
    panel: "overview",     // "overview" | "road" | "barangay"
    selected: null,        // road index (number) or "b<index>" for a barangay
    roads: [],
    layers: [],
    impacts: {},           // road index -> [[barangayIndex, loss, isolated, detour], ...]
    byBarangay: [],        // barangay index -> [[roadIndex, loss, isolated], ...] (worst first)
    barangayNames: [],
    barangayLayers: [],
    metrics: null,
    simRank: null,
    predRank: {},
    breaks: null,
    errBreaks: null,
    searchIndex: [],
    showNotEligible: true,
    community: null,
  };

  const MODEL_LABEL = { hgb: "HistGradientBoosting", rf: "Random Forest" };
  const MODEL_SHORT = { hgb: "HGB", rf: "RF" };
  const OTHER = { hgb: "rf", rf: "hgb" };
  const LOSS_COLORS = ["#fcd977", "#f9a83a", "#f2711c", "#dc2626", "#7f1d1d"];
  const SEVERITY = ["Minor", "Low", "Moderate", "High", "Severe"];
  const SEV_COLORS = ["#b8860b", "#d97706", "#ea580c", "#dc2626", "#7f1d1d"];
  const LOSS_WEIGHTS = [1.6, 2, 2.7, 3.7, 5.4];
  const ERR_COLORS = ["#b42318", "#f4a582", "#c9cfd6", "#92c5de", "#2166ac"];
  const ERR_LABELS = ["Under-predicts a lot", "Under-predicts", "Close to simulation", "Over-predicts", "Over-predicts a lot"];
  const HAZARD = [
    ["LL", "Low", "#fef3c7"], ["ML", "Moderate", "#fcd34d"], ["HL", "High", "#f59e0b"],
    ["VHL", "Very high", "#b45309"], ["DF", "DF (unverified code)", "#7c5c45"], ["UNKNOWN", "Unmapped", "#d1d5db"],
  ];
  const HAZARD_FILL = Object.fromEntries(HAZARD.map(([c, , col]) => [c, col]));
  const THEME = {
    map: { zero: "#a3acb8", notSim: "#cdc9bf", boundary: "#8b7bd0", errClose: "#c3c9d1" },
    satellite: { zero: "#e5e7eb", notSim: "#ffffff", boundary: "#ffffff", errClose: "#e5e7eb" },
  };
  const theme = () => THEME[state.basemap];
  const BRGY_LABEL_ZOOM = 15;

  const ICON = {
    road: '<svg viewBox="0 0 24 24"><path d="M8 3L4 21M16 3l4 18M12 5v2M12 11v2M12 17v2"/></svg>',
    area: '<svg viewBox="0 0 24 24"><path d="M4 5l5-2 6 2 5-2v16l-5 2-6-2-5 2z"/></svg>',
    close: '<svg viewBox="0 0 24 24"><path d="M6 6l12 12M18 6L6 18"/></svg>',
    back: '<svg viewBox="0 0 24 24"><path d="M19 12H5M11 6l-6 6 6 6"/></svg>',
    search: '<svg viewBox="0 0 24 24"><circle cx="10.5" cy="10.5" r="6.5"/><path d="M15.5 15.5L21 21"/></svg>',
    cut: '<svg viewBox="0 0 24 24"><circle cx="12" cy="12" r="9"/><path d="M6 6l12 12"/></svg>',
    detour: '<svg viewBox="0 0 24 24"><path d="M5 19V9a4 4 0 0 1 4-4h6M12 2l3 3-3 3M19 5v14"/></svg>',
    ruler: '<svg viewBox="0 0 24 24"><path d="M3 17L17 3l4 4L7 21zM7 13l2 2M10 10l2 2M13 7l2 2"/></svg>',
    target: '<svg viewBox="0 0 24 24"><circle cx="12" cy="12" r="8"/><circle cx="12" cy="12" r="3"/></svg>',
    check: '<svg viewBox="0 0 24 24"><path d="M5 12l5 5L20 7"/></svg>',
    up: '<svg viewBox="0 0 24 24"><path d="M12 19V5M6 11l6-6 6 6"/></svg>',
    down: '<svg viewBox="0 0 24 24"><path d="M12 5v14M6 13l6 6 6-6"/></svg>',
    cross: '<svg viewBox="0 0 24 24"><path d="M12 5v14M5 12h14"/></svg>',
  };

  // ---------------------------------------------------------------- helpers
  const $ = (sel) => document.querySelector(sel);
  const $$ = (sel) => Array.from(document.querySelectorAll(sel));
  const pred = (r, m = state.model) => r[m];
  const isSim = (r) => r && r.sim !== null && r.sim !== undefined;

  function fmtLoss(v) {
    if (v === null || v === undefined) return "—";
    if (v <= 0) return "0";
    if (v >= 0.01) return v.toFixed(3);
    if (v >= 0.0001) return v.toPrecision(2);
    return "<0.0001";
  }
  const fmtInt = (v) => (v === null || v === undefined ? "—" : Number(v).toLocaleString());
  const fmtM = (v) => (v === null || v === undefined ? "—" : `${Math.round(v).toLocaleString()} m`);
  const roadName = (r) => r.nm || `Unnamed ${String(r.hw || "road").replace(/_/g, " ")} road`;
  const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

  function quantile(sorted, q) {
    const pos = (sorted.length - 1) * q;
    const lo = Math.floor(pos), hi = Math.ceil(pos);
    return sorted[lo] + (sorted[hi] - sorted[lo]) * (pos - lo);
  }

  function rankBy(list, valueFn) {
    const sorted = list.slice().sort((a, b) => valueFn(b) - valueFn(a));
    const ranks = {};
    sorted.forEach((r, k) => { ranks[r.i] = k + 1; });
    return ranks;
  }

  function avgRanks(values) {
    const idx = values.map((v, i) => [v, i]).sort((a, b) => a[0] - b[0]);
    const ranks = new Array(values.length);
    let i = 0;
    while (i < idx.length) {
      let j = i;
      while (j + 1 < idx.length && idx[j + 1][0] === idx[i][0]) j++;
      const avg = (i + j) / 2 + 1;
      for (let k = i; k <= j; k++) ranks[idx[k][1]] = avg;
      i = j + 1;
    }
    return ranks;
  }

  function spearman(a, b) {
    const ra = avgRanks(a), rb = avgRanks(b);
    const n = a.length;
    const ma = ra.reduce((s, x) => s + x, 0) / n, mb = rb.reduce((s, x) => s + x, 0) / n;
    let num = 0, da = 0, db = 0;
    for (let i = 0; i < n; i++) {
      num += (ra[i] - ma) * (rb[i] - mb);
      da += (ra[i] - ma) ** 2;
      db += (rb[i] - mb) ** 2;
    }
    return num / Math.sqrt(da * db);
  }

  // ---------------------------------------------------------------- colours
  function lossClass(v) {
    if (v === null || v === undefined) return -2;
    if (v <= 1e-9) return -1;
    const b = state.breaks;
    for (let k = 0; k < b.length; k++) if (v <= b[k]) return k;
    return b.length;
  }

  function errClass(e) {
    const [t1, t2] = state.errBreaks;
    if (e < -t2) return 0;
    if (e < -t1) return 1;
    if (e <= t1) return 2;
    if (e <= t2) return 3;
    return 4;
  }

  function roadStyle(r) {
    const t = theme();
    if (!isSim(r)) return { color: t.notSim, weight: 1, opacity: state.showNotEligible ? 0.85 : 0, dashArray: "3 4" };
    if (state.colorMode === "err") {
      const c = errClass(pred(r) - r.sim);
      return { color: c === 2 ? t.errClose : ERR_COLORS[c], weight: c === 2 ? 1.4 : 3, opacity: 0.95, dashArray: null };
    }
    const c = lossClass(state.colorMode === "sim" ? r.sim : pred(r));
    if (c === -1) return { color: t.zero, weight: 1.2, opacity: 0.85, dashArray: null };
    return { color: LOSS_COLORS[c], weight: LOSS_WEIGHTS[c] + (state.basemap === "satellite" ? 0.6 : 0), opacity: 0.96, dashArray: null };
  }

  function computeBreaks() {
    const nonzero = state.roads.filter((r) => isSim(r) && r.sim > 1e-9).map((r) => r.sim).sort((a, b) => a - b);
    state.breaks = [0.5, 0.75, 0.9, 0.99].map((q) => quantile(nonzero, q));
    const errs = [];
    state.roads.forEach((r) => { if (isSim(r)) errs.push(Math.abs(r.hgb - r.sim), Math.abs(r.rf - r.sim)); });
    errs.sort((a, b) => a - b);
    state.errBreaks = [quantile(errs, 0.5), quantile(errs, 0.9)];
  }

  function legendHTML() {
    const t = theme();
    const line = (color, weight, label, dash) =>
      `<div class="key-row"><span class="key-swatch" style="height:${Math.max(3, weight)}px;background:${dash ? `repeating-linear-gradient(90deg,${color} 0 4px,transparent 4px 7px)` : color}"></span>${label}</div>`;
    let html = "";
    if (state.colorMode === "err") {
      for (let k = 4; k >= 0; k--) html += line(k === 2 ? t.errClose : ERR_COLORS[k], k === 2 ? 2 : 4, ERR_LABELS[k]);
      html += `<div class="key-note">${MODEL_LABEL[state.model]} minus simulation. "Close" = within ±${state.errBreaks[0].toPrecision(1)}</div>`;
    } else {
      const b = state.breaks;
      const labels = [`Severe · top 1% (&gt; ${fmtLoss(b[3])})`, `High · ${fmtLoss(b[2])}–${fmtLoss(b[3])}`, `Moderate · ${fmtLoss(b[1])}–${fmtLoss(b[2])}`, `Low · ${fmtLoss(b[0])}–${fmtLoss(b[1])}`, `Minor · up to ${fmtLoss(b[0])}`];
      for (let k = 4; k >= 0; k--) html += line(LOSS_COLORS[k], LOSS_WEIGHTS[k], labels[4 - k]);
      html += line(t.zero, 1.5, "No loss");
    }
    if (state.showNotEligible) html += line(t.notSim === "#ffffff" ? "#9ca3af" : t.notSim, 1.5, "Not eligible for closure", true);
    html += `<div class="key-row"><span class="key-dot"></span>Hospital entrance</div>`;
    if ($("#opt-landslide") && $("#opt-landslide").checked) {
      html += `<div class="key-note" style="margin-top:6px">Landslide susceptibility</div>`;
      html += HAZARD.slice(0, 5).map(([, label, col]) => `<div class="key-row"><span class="key-box" style="background:${col};opacity:.75"></span>${label}</div>`).join("");
    }
    return html;
  }

  function restyleRoads() {
    state.layers.forEach((layer, i) => layer.setStyle(roadStyle(state.roads[i])));
    const val = (r) => (state.colorMode === "err" ? Math.abs(pred(r) - r.sim) : state.colorMode === "sim" ? r.sim : pred(r));
    state.roads.filter(isSim).sort((a, b) => val(a) - val(b)).forEach((r) => state.layers[r.i].bringToFront());
    if (highlight) highlight.eachLayer((l) => l.bringToFront());
    if (state.panel === "overview" && state.metrics) renderOverview();
  }

  function restyleBarangays() {
    const show = $("#opt-barangays").checked;
    state.barangayLayers.forEach((layer) => layer.setStyle({ color: theme().boundary, opacity: show ? 0.8 : 0 }));
  }

  // ---------------------------------------------------------------- map
  let map, highlight = null, landslideLayer, barangayGroup, hospitalLayer, homeBounds;
  // One shared canvas for every clickable shape (barangays, roads, selected-road highlight).
  // Separate canvases stack on top of each other and the top one swallows all clicks.
  let vectors;
  const basemaps = {}, labelLayers = {};

  function initMap() {
    map = L.map("map", { zoomControl: false, preferCanvas: true, zoomSnap: 0.5 }).setView([16.405, 120.596], 13);
    map.createPane("landslidePane").style.zIndex = 350;
    map.createPane("roadsPane").style.zIndex = 420;
    map.createPane("labelsPane").style.zIndex = 450;
    map.getPane("labelsPane").style.pointerEvents = "none";
    vectors = L.canvas({ pane: "roadsPane", tolerance: 7 });
    map.createPane("hospitalPane").style.zIndex = 640;

    // Basemaps. Esri tiles need no key. If a free CARTO key is set in js/config.js,
    // the CARTO Voyager style is used for the street map instead.
    const cartoKey = (window.APP_CONFIG && window.APP_CONFIG.cartoKey || "").trim();
    const esri = (service, extra = {}) => L.tileLayer(`https://server.arcgisonline.com/ArcGIS/rest/services/${service}/MapServer/tile/{z}/{y}/{x}`, {
      attribution: "Tiles &copy; Esri", maxZoom: 20, ...extra,
    });
    const carto = (style, extra = {}) => L.tileLayer(`https://basemaps.cartocdn.com/rastertiles/${style}/{z}/{x}/{y}{r}.png?key=${encodeURIComponent(cartoKey)}`, {
      attribution: '&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> &copy; <a href="https://carto.com/attributions">CARTO</a>',
      maxZoom: 20, ...extra,
    });
    // street and place labels sit ABOVE the coloured roads so names stay readable
    if (cartoKey) {
      basemaps.map = carto("voyager_nolabels");
      labelLayers.map = carto("voyager_only_labels", { pane: "labelsPane" });
    } else {
      // Esri's street map already has street names drawn into it, so it needs no separate label layer
      basemaps.map = esri("World_Street_Map", { maxNativeZoom: 19, className: "warm-tiles",
        attribution: "Tiles &copy; Esri, HERE, Garmin, &copy; OpenStreetMap contributors" });
      labelLayers.map = null;
    }
    basemaps.satellite = esri("World_Imagery", { maxNativeZoom: 19, attribution: "Imagery &copy; Esri, Maxar, Earthstar Geographics" });
    labelLayers.satellite = esri("Reference/World_Boundaries_and_Places", { maxNativeZoom: 19, pane: "labelsPane", attribution: "" });
    basemaps[state.basemap].addTo(map);
    if ($("#opt-labels").checked && labelLayers[state.basemap]) labelLayers[state.basemap].addTo(map);
    map.getContainer().classList.toggle("sat", state.basemap === "satellite");

    const Recenter = L.Control.extend({
      options: { position: "topright" },
      onAdd() {
        const div = L.DomUtil.create("div", "leaflet-bar recenter-ctl");
        div.innerHTML = `<a href="#" title="Show all of Baguio" role="button" aria-label="Show all of Baguio">${ICON.target}</a>`;
        L.DomEvent.on(div, "click", (e) => { L.DomEvent.preventDefault(e); focusBounds(homeBounds, 15); });
        L.DomEvent.disableClickPropagation(div);
        return div;
      },
    });
    new Recenter().addTo(map);
    L.control.zoom({ position: "topright" }).addTo(map);

    const zoomClass = () => map.getContainer().classList.toggle("map-z-low", map.getZoom() < BRGY_LABEL_ZOOM);
    map.on("zoomend", zoomClass);
    zoomClass();
    map.on("click", () => { if (state.panel !== "overview") showOverview(); });
  }

  /** Fit bounds while keeping clear of the floating panel and bottom sheet. */
  function focusBounds(bounds, maxZoom = 17) {
    if (!bounds) return;
    const panelOpen = !document.body.classList.contains("panel-collapsed");
    const sheetOpen = document.body.classList.contains("sheet-open");
    map.flyToBounds(bounds, {
      paddingTopLeft: window.innerWidth<850?[20,120]:[panelOpen ? 440 : 60, 90],
      paddingBottomRight: window.innerWidth<850?[35,Math.min(220,window.innerHeight*.3)]:[90, sheetOpen ? 280 : 40],
      maxZoom, duration: 0.7,
    });
  }

  function setBasemap(name) {
    if (name === state.basemap) return;
    const labelsOn = $("#opt-labels").checked;
    map.removeLayer(basemaps[state.basemap]);
    if (labelLayers[state.basemap]) map.removeLayer(labelLayers[state.basemap]);
    state.basemap = name;
    basemaps[name].addTo(map);
    if (labelsOn && labelLayers[name]) labelLayers[name].addTo(map);
    map.getContainer().classList.toggle("sat", name === "satellite");
    const other = name === "map" ? "satellite" : "map";
    $("#layer-thumb").className = `layer-thumb ${other}`;
    $("#layer-label").textContent = other === "map" ? "Map" : "Satellite";
    $("#layer-btn").setAttribute("aria-label", `Switch to ${other} view`);
    restyleRoads();
    restyleBarangays();
  }

  function polygonCenter(layer) {
    let best = null, bestArea = -1;
    layer.eachLayer((l) => {
      const b = l.getBounds();
      const area = (b.getEast() - b.getWest()) * (b.getNorth() - b.getSouth());
      if (area > bestArea) { bestArea = area; best = l; }
    });
    try { return best.getCenter(); } catch (e) { return layer.getBounds().getCenter(); }
  }

  function addBarangays(geo) {
    barangayGroup = L.featureGroup().addTo(map);
    geo.features.forEach((f) => {
      const b = f.properties.b;
      state.barangayNames[b] = f.properties.name;
      const layer = L.geoJSON(f, {
        renderer: vectors,
        style: { color: theme().boundary, weight: 1, opacity: 0.8, fillOpacity: 0, fillColor: "#8b7bd0" },
      });
      layer.bindTooltip(() => barangayTooltip(b), { sticky: true, direction: "top", offset: [0, -8] });
      layer.on("click", (e) => { L.DomEvent.stopPropagation(e); selectBarangay(b); });
      layer.addTo(barangayGroup);
      state.barangayLayers[b] = layer;
      L.tooltip({ permanent: true, direction: "center", className: "brgy-label", interactive: false })
        .setLatLng(polygonCenter(layer)).setContent(esc(f.properties.name)).addTo(map);
    });
    homeBounds = barangayGroup.getBounds();
  }

  function barangayTooltip(b) {
    const name = `<strong>${esc(state.barangayNames[b])}</strong>`;
    if (typeof state.selected !== "number") return `${name}<br><span style="color:#6c716b">Click to see the roads it depends on</span>`;
    const hit = (state.impacts[state.selected] || []).find((x) => x[0] === b);
    if (!hit) return `${name}<br>No loss from this closure`;
    return `${name}<br>Loss ${fmtLoss(hit[1])}${hit[2] ? ` · ${hit[2]} place(s) cut off` : ""}`;
  }

  function addLandslide(geo) {
    landslideLayer = L.geoJSON(geo, {
      pane: "landslidePane",
      style: (f) => ({ stroke: false, fillColor: HAZARD_FILL[f.properties.class_code] || "#ccc", fillOpacity: 0.5 }),
      interactive: false,
    });
  }

  function addHospitals(geo) {
    const labelled = new Set();
    hospitalLayer = L.layerGroup();
    geo.features.forEach((f) => {
      const [x, y] = f.geometry.coordinates;
      const name = f.properties.hospital_name;
      const first = !labelled.has(name);
      labelled.add(name);
      const icon = L.divIcon({
        className: "hosp-marker", iconSize: [26, 26], iconAnchor: [13, 13],
        html: `<div class="hosp-pin">${ICON.cross}</div>${first ? `<div class="hosp-label">${esc(name)}</div>` : ""}`,
      });
      L.marker([y, x], { icon, pane: "hospitalPane", keyboard: false })
        .bindTooltip(`<strong>${esc(name)}</strong><br>Entrance ${esc(f.properties.entrance_id)} · ${esc(f.properties.entrance_type_reported || "")}`, { direction: "top", offset: [0, -14] })
        .addTo(hospitalLayer);
    });
    hospitalLayer.addTo(map);
  }

  function addRoads(geo) {
    geo.features.forEach((f) => {
      const r = f.properties;
      state.roads[r.i] = r;
      const coords = f.geometry.type === "LineString" ? [f.geometry.coordinates] : f.geometry.coordinates;
      const layer = L.polyline(coords.map((line) => line.map(([x, y]) => [y, x])), { renderer: vectors, color: "#999", weight: 1 });
      if (isSim(r)) {
        layer.on("click", (e) => { L.DomEvent.stopPropagation(e); selectRoad(r.i); });
        layer.bindTooltip(() => `<strong>${esc(roadName(r))}</strong><br>Simulated impact ${fmtLoss(r.sim)}${state.colorMode!=="sim"?` · ${MODEL_SHORT[state.model]} ${fmtLoss(pred(r))}`:""}`, { sticky: true, direction: "top", offset: [0, -10] });
      } else {
        layer.bindTooltip(() => `<strong>${esc(roadName(r))}</strong><br>Not eligible for simulated closure`, { sticky: true, direction: "top", offset: [0, -10] });
      }
      layer.addTo(map);
      state.layers[r.i] = layer;
    });
  }

  // ---------------------------------------------------------------- selection
  function clearMapSelection() {
    if (highlight) { map.removeLayer(highlight); highlight = null; }
    state.barangayLayers.forEach((layer) => layer.setStyle({ fillOpacity: 0, weight: 1 }));
  }

  function selectRoad(i, fly = false) {
    clearMapSelection();
    state.selected = i;
    state.panel = "road";
    const latlngs = state.layers[i].getLatLngs();
    highlight = L.layerGroup([
      L.polyline(latlngs, { renderer: vectors, color: "#ffffff", weight: 13, opacity: 1, interactive: false, lineCap: "round" }),
      L.polyline(latlngs, { renderer: vectors, color: "#2563eb", weight: 7, opacity: 1, interactive: false, lineCap: "round" }),
    ]).addTo(map);
    highlight.eachLayer((l) => l.bringToFront());
    const hits = new Map((state.impacts[i] || []).map((x) => [x[0], x[1]]));
    state.barangayLayers.forEach((layer, b) => {
      const v = hits.get(b);
      layer.setStyle({ fillOpacity: v ? Math.min(0.42, 0.06 + Math.sqrt(v) * 0.4) : 0 });
    });
    document.body.classList.remove("panel-collapsed");
    renderRoadPanel();
    if(isSim(state.roads[i])) renderSheet(); else hideSheet();
    if (fly) focusBounds(state.layers[i].getBounds(), 16.5);
  }

  function selectBarangay(b) {
    clearMapSelection();
    hideSheet();
    state.selected = `b${b}`;
    state.panel = "barangay";
    state.barangayLayers[b].setStyle({ weight: 3, fillOpacity: 0.14 });
    document.body.classList.remove("panel-collapsed");
    renderBarangayPanel(b);
    focusBounds(state.barangayLayers[b].getBounds(), 16);
  }

  function showOverview() {
    clearMapSelection();
    hideSheet();
    state.selected = null;
    state.panel = "overview";
    renderOverview();
  }

  // ---------------------------------------------------------------- panel
  function searchHTML() {
    return `<div class="search" role="search">
      <div class="search-box">${ICON.search}
        <input id="search" type="text" placeholder="Search a road or barangay" autocomplete="off" aria-label="Search a road or barangay">
        <button type="button" class="clear" id="search-clear" aria-label="Clear search" hidden>${ICON.close}</button>
      </div>
      <ul id="suggestions" class="suggestions" role="listbox" hidden></ul>
    </div>`;
  }

  function sevBadge(v) {
    const c = lossClass(v);
    if (c === -2) return `<span class="tag">Not evaluated</span>`;
    if (c < 0) return `<span class="tag">No loss</span>`;
    return `<span class="tag sev" style="background:${SEV_COLORS[c]}">${SEVERITY[c]}${c === 4 ? " · top 1%" : ""}</span>`;
  }

  function renderOverview() {
    const c = state.metrics.counts;
    const seen = new Set(), top = [];
    state.roads.filter(isSim).sort((a, b) => b.sim - a.sim).some((r) => {
      const key = r.nm || `#${r.i}`;
      if (!seen.has(key)) { seen.add(key); top.push(r); }
      return top.length >= 5;
    });
    $("#panel").innerHTML = `
      <div class="panel-kicker">Baguio City · hospital access</div>
      <div class="panel-head"><div class="panel-title">What happens if a road closes?</div></div>
      ${searchHTML()}
      <div class="hero-card">
        <p>Each eligible road segment was closed in a computer simulation to estimate changes in hospital access. Select a road to see which communities could be affected, or select a barangay to find the roads it depends on.</p>
        <div class="hero-stats">
          <div><strong>${fmtInt(c.segments_simulated)}</strong>roads simulated</div>
          <div><strong>${fmtInt(c.barangays)}</strong>barangays</div>
          <div><strong>${fmtInt(c.hospital_entrances)}</strong>hospital entrances</div>
        </div>
      </div>
      <div class="sec-h">Important road connections <button type="button" class="link" data-go="community">My community</button></div>
      <ul class="list">${top.map((r) => `
        <li class="row-item" data-road="${r.i}">
          <span class="row-badge" style="background:#fdecea;color:${SEV_COLORS[4]}">#${state.simRank[r.i]}</span>
          <span class="row-main"><div class="row-title">${esc(roadName(r))}</div><div class="row-sub">${esc(r.home || "")} · ${fmtInt(r.ab)} barangays affected</div></span>
          <span class="row-val">${fmtLoss(r.sim)}</span>
        </li>`).join("")}</ul>
      <div class="sec-h">${state.colorMode === "sim" ? "Simulated accessibility loss" : state.colorMode === "pred" ? `Predicted loss · ${MODEL_LABEL[state.model]}` : `Prediction error · ${MODEL_LABEL[state.model]}`}</div>
      <div class="key">${legendHTML()}</div>`;
    $$("#panel [data-road]").forEach((li) => li.addEventListener("click", () => selectRoad(Number(li.dataset.road), true)));
    $$("#panel [data-go]").forEach((b) => b.addEventListener("click", () => showView(b.dataset.go)));
    initSearch();
  }

  function renderRoadPanel() {
    const r = state.roads[state.selected];
    if (!isSim(r)) {
      $("#panel").innerHTML = `<button type="button" class="back-link" data-act="back">${ICON.back}All roads</button><div class="panel-kicker">${esc(r.home || "—")}</div><div class="panel-title">${esc(roadName(r))}</div><p class="hero-card">This segment was not evaluated in the closure study. Its impact on hospital access is unknown, not zero.</p>`;
      $("#panel [data-act='back']").onclick=showOverview; return;
    }
    const m = state.model, p = pred(r), diff = p - r.sim;
    const close = Math.abs(diff) <= state.errBreaks[0];
    const verdict = close
      ? `<div class="verdict ok">${ICON.check}${MODEL_LABEL[m]} is close to the simulation.</div>`
      : diff > 0
        ? `<div class="verdict over">${ICON.up}${MODEL_LABEL[m]} over-predicts by ${fmtLoss(diff)}.</div>`
        : `<div class="verdict under">${ICON.down}${MODEL_LABEL[m]} under-predicts by ${fmtLoss(-diff)}.</div>`;
    const nSim = state.metrics.counts.segments_simulated;
    const topPct = Math.max(0.01, (state.simRank[r.i] / nSim) * 100);
    const split = r.sp === "test"
      ? `<span class="tag test" title="Held-out test road: predicted by the final model, never seen in training">Test road</span>`
      : `<span class="tag cv" title="Training road: out-of-fold prediction from a model that did not see this road">Cross-validation road</span>`;
    const hz = HAZARD.map(([c, label, col]) => ({ label, col, v: r[`h_${c}`] || 0 })).filter((x) => x.v > 0);
    const all = state.impacts[r.i] || [];
    const hits = all.slice(0, 6);
    const maxHit = hits.length ? hits[0][1] : 1;

    $("#panel").innerHTML = `
      <button type="button" class="back-link" data-act="back">${ICON.back}All roads</button>
      <div class="panel-head">
        <div><div class="panel-kicker">${esc(String(r.hw).replace(/_/g, " "))} road · ${fmtM(r.len)} · ${esc(r.home || "—")}</div>
        <div class="panel-title">${esc(roadName(r))}</div></div>
        <button type="button" class="icon-btn" data-act="back" aria-label="Close">${ICON.close}</button>
      </div>
      <div class="chips-row">${sevBadge(r.sim)}${r.bridge ? '<span class="tag">Bridge</span>' : ""}${r.acc === "destination" ? '<span class="tag">Destination-only</span>' : ""}</div>

      <div class="hero-card"><p><strong>${fmtInt(r.ab)} barangays</strong> have modeled impacts if this segment closes.</p><p class="small">${fmtInt(r.det)} community locations with longer routes · ${fmtInt(r.iso)} disconnected locations. These are modeled locations, not people.</p></div>
      <details class="road-analysis"><summary>Detailed scores and model estimates</summary><div class="chips-row">${split}</div>
      <div class="compare">
        <div class="box truth"><div class="lbl">Simulated loss</div><div class="val">${fmtLoss(r.sim)}</div><div class="note">Rank #${fmtInt(state.simRank[r.i])} · top ${topPct < 1 ? topPct.toFixed(2) : topPct.toFixed(0)}%</div></div>
        <div class="box"><div class="lbl">${MODEL_LABEL[m]}</div><div class="val">${fmtLoss(p)}</div><div class="note">Rank #${fmtInt(state.predRank[m][r.i])}</div></div>
      </div>
      ${verdict}
      <div class="other-model">${MODEL_LABEL[OTHER[m]]} predicted ${fmtLoss(pred(r, OTHER[m]))} (rank #${fmtInt(state.predRank[OTHER[m]][r.i])})</div></details>

      <div class="mobile-impact"><div class="sec-h">Closure impact</div><p>${fmtInt(r.iso)} origins disconnected · ${fmtInt(r.det)} origins with longer routes · ${fmtInt(r.ab)} affected barangays</p><p class="muted small">Average extra distance among origins with detours: ${r.det ? fmtM(r.add) : "—"}</p>${all.length ? `<details><summary>All affected barangays (${all.length})</summary><ul class="bars">${all.map(([b,v,iso])=>`<li><span>${esc(state.barangayNames[b])}${iso?` · ${iso} disconnected`:""}</span><span class="num">${esc(fmtLoss(v))}</span></li>`).join("")}</ul></details>` : ""}</div>
      <div class="sec-h">Most affected barangays</div>
      ${hits.length ? `<ul class="bars">${hits.map(([b, v, iso]) => `<li><span>${esc(state.barangayNames[b])}${iso ? ` <span class="muted small">· ${iso} cut off</span>` : ""}</span><span class="bar" style="width:${Math.max(4, (v / maxHit) * 72)}px"></span><span class="num">${fmtLoss(v)}</span></li>`).join("")}</ul>
        ${all.length > 6 ? `<p class="muted small">+ ${all.length - 6} more barangays with smaller losses</p>` : ""}`
        : `<p class="muted small">No modeled barangay accessibility loss for this closure.</p>`}

      <div class="sec-h">Landslide susceptibility along the road</div>
      ${hz.length ? `<div class="hazard-bar">${hz.map((x) => `<span style="width:${x.v * 100}%;background:${x.col}"></span>`).join("")}</div>
        <div class="hazard-keys">${hz.map((x) => `<span><i style="background:${x.col}"></i>${x.label} ${(x.v * 100).toFixed(0)}%</span>`).join("")}</div>` : '<p class="muted small">No mapped exposure.</p>'}
      <p class="muted small">Context only. The simulation closes every road regardless of hazard.</p>`;
    $$("#panel [data-act='back']").forEach((b) => b.addEventListener("click", showOverview));
  }

  function renderBarangayPanel(b) {
    const grouped = new Map();
    (state.byBarangay[b] || []).forEach(([i, v, iso]) => {
      const key = state.roads[i].nm || `__${i}`;
      const g = grouped.get(key);
      if (!g) grouped.set(key, [i, v, iso, 1]); else g[3] += 1;
    });
    const list = [...grouped.values()].slice(0, 10);
    const maxV = list.length ? list[0][1] : 1;
    const n = (state.byBarangay[b] || []).length;
    $("#panel").innerHTML = `
      <button type="button" class="back-link" data-act="back">${ICON.back}All roads</button>
      <div class="panel-head">
        <div><div class="panel-kicker">Barangay</div><div class="panel-title">${esc(state.barangayNames[b])}</div></div>
        <button type="button" class="icon-btn" data-act="back" aria-label="Close">${ICON.close}</button>
      </div>
      <div class="hero-card"><p style="margin:0"><strong>${fmtInt(n)}</strong> single-road closure${n === 1 ? "" : "s"} reduce hospital access for this barangay.</p></div>
      <div class="sec-h">Roads it depends on most</div>
      ${list.length ? `<ul class="bars">${list.map(([i, v, iso, segs]) => `<li><span><a href="#" data-road="${i}">${esc(roadName(state.roads[i]))}</a>${segs > 1 ? ` <span class="muted small">· ${segs} segments</span>` : ""}${iso ? ` <span class="muted small">· ${iso} cut off</span>` : ""}</span><span class="bar" style="width:${Math.max(4, (v / maxV) * 72)}px"></span><span class="num">${fmtLoss(v)}</span></li>`).join("")}</ul>`
        : '<p class="muted small">No single road closure reduces hospital access for this barangay.</p>'}
      <p class="muted small">Worst segment of each road. The value is this barangay's own accessibility loss when that segment closes.</p>`;
    $$("#panel a[data-road]").forEach((a) => a.addEventListener("click", (e) => { e.preventDefault(); selectRoad(Number(a.dataset.road), true); }));
    $$("#panel [data-act='back']").forEach((x) => x.addEventListener("click", showOverview));
  }

  // ---------------------------------------------------------------- bottom sheet
  function renderSheet() {
    const r = state.roads[state.selected];
    if(!isSim(r)){hideSheet();return;}
    const m = state.model, c = lossClass(r.sim);
    $("#sheet-stats").innerHTML = `
      <div class="stat-item"><div class="v">${fmtLoss(r.sim)}</div><div class="k">Simulated loss</div></div>
      <div class="stat-item technical-sheet"><div class="v">${fmtLoss(pred(r))}</div><div class="k">${MODEL_LABEL[m]}</div></div>
      <div class="stat-item"><div class="v">${fmtInt(r.iso)}</div><div class="k">Community locations cut off</div></div>
      <div class="stat-item"><div class="v">${fmtInt(r.det)}</div><div class="k">Locations with longer routes</div></div>
      <div class="stat-item"><div class="v">${fmtInt(r.ab)}<small>/129</small></div><div class="k">Barangays affected</div></div>
      <div class="stat-item"><div class="v">${r.det ? Math.round(r.add).toLocaleString() : "—"}<small>${r.det ? "m" : ""}</small></div><div class="k">Avg. extra distance</div></div>
      <div class="stat-item"><span class="stat-badge" style="background:${c < 0 ? "#9ca3af" : SEV_COLORS[c]}">${c < 0 ? "No loss" : SEVERITY[c]}</span><div class="k">Severity</div></div>`;
    const rows = (state.impacts[r.i] || []).slice(0, 48);
    const chart = $("#chart");
    if (!rows.length) {
      chart.innerHTML = `<div class="chart-empty">No barangay loses access when this road closes.</div>`;
      $("#chart-note").textContent = "";
    } else {
      const maxV = rows[0][1];
      chart.innerHTML = `<div class="gridline" style="top:4px"><span>${fmtLoss(maxV)}</span></div><div class="gridline" style="top:50%"><span>${fmtLoss(maxV / 2)}</span></div>` +
        rows.map(([b, v, iso]) => `<div class="col${iso ? " iso" : ""}" style="height:${Math.max(2, (v / maxV) * 100)}%" title="${esc(state.barangayNames[b])}: ${fmtLoss(v)}${iso ? ` · ${iso} place(s) cut off` : ""}"></div>`).join("");
      const total = (state.impacts[r.i] || []).length;
      $("#chart-note").innerHTML = `${total > 48 ? `Top 48 of ${total} barangays · ` : ""}<span style="color:#c2410c">■</span> has places cut off &nbsp;<span style="color:#8b7bd0">■</span> longer routes only`;
    }
    $("#sheet").hidden = false;
    document.body.classList.add("sheet-open");
  }

  function hideSheet() {
    $("#sheet").hidden = true;
    document.body.classList.remove("sheet-open");
  }

  // ---------------------------------------------------------------- ranking tab
  function renderRanking() {
    const scope = $("#rank-scope").value;
    const m = state.model;
    const list = state.roads.filter((r) => isSim(r) && (scope === "all" || r.sp === "test"));
    const n = list.length;
    const k = Math.ceil(state.metrics.top_share * n);
    const bySim = list.slice().sort((a, b) => b.sim - a.sim);
    const byPred = list.slice().sort((a, b) => pred(b) - pred(a));
    const simTop = new Set(bySim.slice(0, k).map((r) => r.i));
    const predTop = new Set(byPred.slice(0, k).map((r) => r.i));
    const found = [...simTop].filter((i) => predTop.has(i)).length;
    const rho = spearman(list.map((r) => r.sim), list.map((r) => pred(r)));
    const randomExpected = (k * k) / n;
    const simRankLocal = {}, predRankLocal = {};
    bySim.forEach((r, j) => { simRankLocal[r.i] = j + 1; });
    byPred.forEach((r, j) => { predRankLocal[r.i] = j + 1; });

    $("#rank-summary").innerHTML = `
      <div class="stat"><div class="lbl">Critical roads found</div><div class="val">${found} of ${k}</div>
        <div class="note">Recall@k = ${(found / k).toFixed(2)} · top 1% of ${fmtInt(n)} roads</div></div>
      <div class="stat"><div class="lbl">Expected by chance</div><div class="val">${randomExpected.toFixed(1)} of ${k}</div>
        <div class="note">Expected overlap by chance</div></div>
      <div class="stat"><div class="lbl">Ranking agreement</div><div class="val">${rho.toFixed(3)}</div>
        <div class="note">1.0 = same order as the simulation (Spearman ρ)</div></div>`;

    const row = (r, j, cols) => `<tr class="clickable" data-road="${r.i}"><td>${j + 1}</td>${cols}</tr>`;
    $("#rank-sim").innerHTML = `<thead><tr><th>#</th><th>Road</th><th>Barangay</th><th class="r">Simulated</th><th class="r">Model rank</th><th></th></tr></thead><tbody>${
      bySim.slice(0, k).map((r, j) => row(r, j, `<td>${esc(roadName(r))}</td><td>${esc(r.home || "—")}</td><td class="r">${fmtLoss(r.sim)}</td><td class="r">#${fmtInt(predRankLocal[r.i])}</td><td>${predTop.has(r.i) ? '<span class="yes" title="Model also ranks it top 1%">✓</span>' : '<span class="no" title="Model missed it">✗</span>'}</td>`)).join("")
    }</tbody>`;
    $("#rank-pred").innerHTML = `<thead><tr><th>#</th><th>Road</th><th class="r">Predicted</th><th class="r">Simulated</th><th class="r">Simulation rank</th><th></th></tr></thead><tbody>${
      byPred.slice(0, k).map((r, j) => row(r, j, `<td>${esc(roadName(r))}</td><td class="r">${fmtLoss(pred(r))}</td><td class="r">${fmtLoss(r.sim)}</td><td class="r">#${fmtInt(simRankLocal[r.i])}</td><td>${simTop.has(r.i) ? '<span class="yes">✓</span>' : '<span class="no" title="Not in the simulation top 1%">✗</span>'}</td>`)).join("")
    }</tbody>`;
    $$("#view-ranking tr.clickable").forEach((tr) => tr.addEventListener("click", () => openOnMap(Number(tr.dataset.road))));
  }

  // ---------------------------------------------------------------- models tab
  function renderMetrics() {
    const rows = [
      ["mae", "MAE", "↓", false], ["rmse", "RMSE", "↓", false], ["r2", "R²", "↑", true],
      ["spearman_rho", "Spearman ρ", "↑", true], ["recall_at_k", "Recall@k", "↑", true], ["ndcg_at_k", "NDCG@k", "↑", true],
    ];
    const M = state.metrics.models;
    const fmt = (v, key) => (key === "mae" || key === "rmse" ? v.toPrecision(3) : v.toFixed(3));
    const cell = (key, model, split, higherBetter) => {
      const v = M[model].metrics[key][split === "cv" ? "cv_mean" : "test"];
      const o = M[OTHER[model]].metrics[key][split === "cv" ? "cv_mean" : "test"];
      const best = higherBetter ? v >= o : v <= o;
      let txt = fmt(v, key);
      if (split === "cv") txt += ` <span class="muted small">± ${fmt(M[model].metrics[key].cv_std, key)}</span>`;
      return `<td class="r">${best ? `<strong>${txt}</strong>` : txt}</td>`;
    };
    $("#metrics-table").innerHTML = `<thead>
      <tr><th></th><th class="r" colspan="2">Cross-validation (mean ± std)</th><th class="r" colspan="2">Held-out test set</th></tr>
      <tr><th>Metric</th><th class="r">HistGradientBoosting</th><th class="r">Random Forest</th><th class="r">HistGradientBoosting</th><th class="r">Random Forest</th></tr>
      </thead><tbody>${rows.map(([key, label, arrow, hb]) =>
        `<tr><td>${label} ${arrow}</td>${cell(key, "hgb", "cv", hb)}${cell(key, "rf", "cv", hb)}${cell(key, "hgb", "test", hb)}${cell(key, "rf", "test", hb)}</tr>`).join("")}</tbody>`;
  }

  const SC = { lo: -6, hi: 0, pad: { l: 58, r: 14, t: 14, b: 46 }, pts: [] };

  function renderScatter() {
    const canvas = $("#scatter");
    const dpr = window.devicePixelRatio || 1;
    const W = 560, H = 460;
    canvas.width = W * dpr; canvas.height = H * dpr;
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, W, H);
    const { l, r, t, b } = SC.pad;
    const pw = W - l - r, ph = H - t - b;
    const tx = (v) => l + ((Math.log10(Math.max(v, 1e-6)) - SC.lo) / (SC.hi - SC.lo)) * pw;
    const ty = (v) => t + ph - ((Math.log10(Math.max(v, 1e-6)) - SC.lo) / (SC.hi - SC.lo)) * ph;

    ctx.strokeStyle = "#ebe8df"; ctx.fillStyle = "#6c716b"; ctx.font = "11px Inter, system-ui, sans-serif";
    for (let e = SC.lo; e <= SC.hi; e++) {
      const x = tx(10 ** e), y = ty(10 ** e);
      ctx.beginPath(); ctx.moveTo(x, t); ctx.lineTo(x, t + ph); ctx.stroke();
      ctx.beginPath(); ctx.moveTo(l, y); ctx.lineTo(l + pw, y); ctx.stroke();
      const lab = e === SC.lo ? "≤10⁻⁶" : e === 0 ? "1" : `10${"⁻" + "⁰¹²³⁴⁵⁶"[-e]}`;
      ctx.textAlign = "center"; ctx.fillText(lab, x, t + ph + 16);
      ctx.textAlign = "right"; ctx.fillText(lab, l - 6, y + 4);
    }
    ctx.textAlign = "center"; ctx.fillStyle = "#1f2420"; ctx.font = "12px Inter, system-ui, sans-serif";
    ctx.fillText("Simulated accessibility loss", l + pw / 2, H - 8);
    ctx.save(); ctx.translate(14, t + ph / 2); ctx.rotate(-Math.PI / 2);
    ctx.fillText("Predicted accessibility loss", 0, 0); ctx.restore();

    ctx.strokeStyle = "#1f2420"; ctx.setLineDash([4, 4]);
    ctx.beginPath(); ctx.moveTo(tx(1e-6), ty(1e-6)); ctx.lineTo(tx(1), ty(1)); ctx.stroke(); ctx.setLineDash([]);

    const testOnly = $("#scatter-test-only").checked;
    const rows = state.roads.filter((rr) => isSim(rr) && (!testOnly || rr.sp === "test"));
    SC.pts = [];
    const draw = (rr, color) => {
      const x = tx(rr.sim), y = ty(pred(rr));
      ctx.fillStyle = color; ctx.beginPath(); ctx.arc(x, y, 2.2, 0, Math.PI * 2); ctx.fill();
      SC.pts.push([x, y, rr.i]);
    };
    rows.filter((rr) => rr.sp !== "test").forEach((rr) => draw(rr, "rgba(55,138,221,0.28)"));
    rows.filter((rr) => rr.sp === "test").forEach((rr) => draw(rr, "rgba(186,117,23,0.75)"));
    if (typeof state.selected === "number") {
      const s = state.roads[state.selected];
      ctx.strokeStyle = "#111827"; ctx.lineWidth = 2;
      ctx.beginPath(); ctx.arc(tx(s.sim), ty(pred(s)), 7, 0, Math.PI * 2); ctx.stroke(); ctx.lineWidth = 1;
    }
    // legend
    ctx.font = "11.5px Inter, system-ui, sans-serif"; ctx.textAlign = "left";
    const lg = (y, color, label) => { ctx.fillStyle = color; ctx.beginPath(); ctx.arc(l + 12, y, 4, 0, Math.PI * 2); ctx.fill(); ctx.fillStyle = "#1f2420"; ctx.fillText(label, l + 22, y + 4); };
    if (!testOnly) lg(t + 14, "rgba(55,138,221,0.8)", "Cross-validation roads");
    lg(t + (testOnly ? 14 : 32), "rgba(186,117,23,0.9)", "Test roads");
  }

  function scatterClick(ev) {
    const canvas = $("#scatter");
    const rect = canvas.getBoundingClientRect();
    const x = ((ev.clientX - rect.left) / rect.width) * 560;
    const y = ((ev.clientY - rect.top) / rect.height) * 460;
    let best = null, bd = 64;
    SC.pts.forEach(([px, py, i]) => { const d = (px - x) ** 2 + (py - y) ** 2; if (d < bd) { bd = d; best = i; } });
    if (best !== null) openOnMap(best);
  }

  // ---------------------------------------------------------------- views, search & controls
  function renderDashboard() {
    const c=state.metrics.counts, M=state.metrics.models, roads=state.roads.filter(isSim);
    const stat=(label,value,note)=>`<div class="stat"><div class="lbl">${label}</div><div class="val">${fmtInt(value)}</div><div class="note">${note}</div></div>`;
    $("#overview-stats").innerHTML=[stat("Barangays",c.barangays,"Communities covered"),stat("Road closures studied",c.segments_simulated,"Individual hypothetical scenarios"),stat("Hospital entrances",c.hospital_entrances,"Access points included")].join("");
    const bins=[["No loss",v=>v===0],["0 < loss ≤ 0.0001",v=>v>0&&v<=.0001],["0.0001 < loss ≤ 0.001",v=>v>.0001&&v<=.001],["0.001 < loss ≤ 0.01",v=>v>.001&&v<=.01],["Above 0.01",v=>v>.01]];
    $("#loss-distribution").innerHTML=bins.map(([label,fn])=>{const n=roads.filter(r=>fn(r.sim)).length;return `<div class="distribution-row"><span>${esc(label)}</span><strong>${fmtInt(n)} · ${(100*n/roads.length).toFixed(1)}%</strong><div class="distribution-track"><div style="width:${100*n/roads.length}%"></div></div></div>`}).join("");
    const h=M.hgb.metrics,r=M.rf.metrics;
    $("#overview-findings").innerHTML=`<div class="finding"><strong>${(100*h.recall_at_k.test).toFixed(0)}% of critical test roads found</strong><p>HistGradientBoosting identified this share of the simulation’s top 1% of unseen test roads.</p></div><div class="finding"><strong>${r.spearman_rho.test.toFixed(3)} ranking agreement</strong><p>Random Forest more closely matched the ordering of unseen test roads (Spearman correlation).</p></div><div class="finding"><strong>${h.mae.test.toFixed(6)} average prediction error</strong><p>HistGradientBoosting had lower mean absolute error (MAE) on unseen test roads.</p></div>`;
    const row=(name,sub,val,attr)=>`<button class="overview-row" ${attr}><span><strong>${esc(name)}</strong><small>${esc(sub)}</small></span><span>${esc(fmtLoss(val))} →</span></button>`;
    $("#overview-roads").innerHTML=roads.slice().sort((a,b)=>b.sim-a.sim).slice(0,5).map((r,i)=>row(`${i+1}. ${roadName(r)}`,r.home||"Unknown barangay",r.sim,`data-road="${r.i}"`)).join("");
    const bs=state.barangayNames.map((name,b)=>({name,b,rows:state.byBarangay[b]||[]}));
    $("#overview-barangays").innerHTML=bs.slice().sort((a,b)=>(b.rows[0]?.[1]||0)-(a.rows[0]?.[1]||0)).slice(0,5).map(x=>row(x.name,`${fmtInt(x.rows.length)} affected closure scenarios`,x.rows[0]?.[1]||0,`data-b="${x.b}"`)).join("");
    const opts=bs.slice().sort((a,b)=>a.name.localeCompare(b.name)).map(x=>`<option value="${x.b}">${esc(x.name)}</option>`).join("");
    ["#barangay-picker","#community-picker"].forEach(id=>$(id).innerHTML+=opts);
    $$("#overview-roads [data-road]").forEach(b=>b.onclick=()=>openOnMap(+b.dataset.road));
    $$("#overview-barangays [data-b]").forEach(b=>b.onclick=()=>openCommunity(+b.dataset.b));
    $("#barangay-picker").onchange=e=>{$("#home-community").disabled=e.target.value==="";};
    $("#home-community").onclick=()=>{const v=$("#barangay-picker").value;if(v!=="")openCommunity(+v);};
    $("#community-picker").onchange=e=>{state.community=e.target.value===""?null:+e.target.value;renderCommunity();};
    $("#community-map").onclick=()=>{if(state.community!==null){if(state.colorMode!=="sim")$(".pill-btn[data-mode=sim]").click();showView("map");selectBarangay(state.community);}};
    $("#home-hazard").onclick=()=>{showView("map");if(state.colorMode!=="sim")$(".pill-btn[data-mode=sim]").click();if(!$("#opt-landslide").checked)$("#opt-landslide").click();};
    $("#ranking-result").innerHTML=`<p>Share of critical unseen test roads identified: <strong>${(100*h.recall_at_k.test).toFixed(0)}% HGB</strong> and <strong>${(100*r.recall_at_k.test).toFixed(0)}% RF</strong>. Ranking quality (NDCG): ${h.ndcg_at_k.test.toFixed(3)} and ${r.ndcg_at_k.test.toFixed(3)}, respectively.</p>`;
  }
  function openCommunity(b) {
    state.community=b; showView("community");
  }
  function renderCommunity() {
    const b=state.community, el=$("#community-content");
    $("#community-picker").value=b===null?"":String(b);
    $("#community-map").disabled=b===null;
    if(b===null){el.innerHTML='<article class="card"><h2>Find your barangay to get started</h2><p class="muted">Choose a community above to explore its road connections.</p></article>';return;}
    const rows=state.byBarangay[b]||[];
    const grouped=new Map();
    rows.forEach(([i,v,iso])=>{const key=state.roads[i].nm||`__${i}`;if(!grouped.has(key))grouped.set(key,[i,v,iso,1]);else grouped.get(key)[3]++;});
    const list=[...grouped.values()];
    const row=([i,v,iso,count])=>`<button type="button" class="overview-row community-road" data-road="${i}"><span><strong>${esc(roadName(state.roads[i]))}</strong><small>${esc(state.roads[i].home||"Location not specified")} · ${count} affected segment${count===1?"":"s"}${iso?` · ${iso} community locations disconnected in this scenario`:""}</small></span><span>${esc(fmtLoss(v))} →</span></button>`;
    el.innerHTML=`<h2 class="section-title">Hospital access in ${esc(state.barangayNames[b])}</h2><div class="community-stats"><div class="stat"><div class="lbl">Individual closures affecting this barangay</div><div class="val">${fmtInt(rows.length)}</div><div class="note">Separate evaluated road segments</div></div><div class="stat"><div class="lbl">Largest modeled impact score</div><div class="val">${esc(fmtLoss(rows[0]?.[1]||0))}</div><div class="note">From a single closure · 0–1 scale, not a percentage</div></div></div><article class="card community-list"><h2>Roads your community depends on</h2><p class="muted small">Ordered by the greatest impact on this barangay for each road name. The score belongs to the individual worst segment, not the whole road. Roads can be outside the barangay.</p>${list.length?list.slice(0,10).map(row).join(""):'<p>No modeled reduction in hospital access from the evaluated single closures.</p>'}${list.length>10?`<details><summary>Show ${list.length-10} more road connections</summary>${list.slice(10).map(row).join("")}</details>`:""}</article>`;
    $$("#community-content [data-road]").forEach(btn=>btn.onclick=()=>{if(state.colorMode!=="sim")$(".pill-btn[data-mode=sim]").click();openOnMap(+btn.dataset.road);});
  }
  function showView(name) {
    document.body.dataset.view=name;
    $$(".nav-link").forEach((b) => {const active=b.dataset.view===name || (b.dataset.view==="about" && ["models","ranking"].includes(name));b.classList.toggle("active",active);if(active)b.setAttribute("aria-current","page");else b.removeAttribute("aria-current");});
    $$(".view").forEach((v) => { v.hidden = v.id !== `view-${name}`; });
    if (name === "map") setTimeout(() => map.invalidateSize(), 0);
    if (name === "models") renderScatter();
    if (name === "community") renderCommunity();
    const current=$("#view-"+name);if(current)current.scrollTop=0;
  }

  function openOnMap(i) {
    showView("map");
    setTimeout(() => selectRoad(i, true), 30);
  }

  function setModel(m) {
    state.model = m;
    $$(".seg").forEach((b) => {
      const on = b.dataset.model === m;
      b.classList.toggle("active", on);
      b.setAttribute("aria-pressed", String(on));
    });
    $$(".model-name").forEach((el) => { el.textContent = MODEL_LABEL[m]; });
    if (state.colorMode !== "sim") restyleRoads();
    else if (state.panel === "overview") renderOverview();
    if (state.panel === "road") { renderRoadPanel(); renderSheet(); }
    renderRanking();
    if (!$("#view-models").hidden) renderScatter();
  }

  function buildSearchIndex() {
    const byName = new Map();
    state.roads.forEach((r) => {
      if (!isSim(r) || !r.nm) return;
      const cur = byName.get(r.nm);
      if (!cur) byName.set(r.nm, { best: r.i, count: 1 });
      else { cur.count += 1; if (r.sim > state.roads[cur.best].sim) cur.best = r.i; }
    });
    state.searchIndex = [
      ...[...byName].map(([name, v]) => ({ type: "road", name, i: v.best, sub: `Road · ${v.count} segment${v.count > 1 ? "s" : ""} · worst loss ${fmtLoss(state.roads[v.best].sim)}` })),
      ...state.barangayNames.map((name, b) => ({ type: "barangay", name, b, sub: "Barangay" })),
    ];
  }

  /** Search lives inside the overview panel, so it is re-bound each time the overview renders. */
  function initSearch() {
    const input = $("#search"), list = $("#suggestions"), clear = $("#search-clear");
    if (!input) return;
    let items = [], active = -1;
    const choose = (it) => {
      if (!it) return;
      list.hidden = true;
      if (it.type === "road") selectRoad(it.i, true); else selectBarangay(it.b);
    };
    const render = () => {
      const q = input.value.trim().toLowerCase();
      clear.hidden = !input.value;
      if (!q) { list.hidden = true; return; }
      items = state.searchIndex
        .filter((it) => it.name.toLowerCase().includes(q))
        .sort((a, b) => (a.name.toLowerCase().startsWith(q) ? 0 : 1) - (b.name.toLowerCase().startsWith(q) ? 0 : 1) || a.name.localeCompare(b.name))
        .slice(0, 8);
      active = items.length ? 0 : -1;
      list.innerHTML = items.length
        ? items.map((it, k) => `<li role="option" data-k="${k}" class="${k === active ? "active" : ""}"><span class="sg-icon ${it.type === "road" ? "road" : "area"}">${it.type === "road" ? ICON.road : ICON.area}</span><span><div class="sg-main">${esc(it.name)}</div><div class="sg-sub">${esc(it.sub)}</div></span></li>`).join("")
        : `<li class="sg-empty">No roads or barangays match “${esc(input.value)}”</li>`;
      list.hidden = false;
      $$("#suggestions li[data-k]").forEach((li) => li.addEventListener("mousedown", (e) => { e.preventDefault(); choose(items[Number(li.dataset.k)]); }));
    };
    input.addEventListener("input", render);
    input.addEventListener("focus", () => { if (input.value) render(); });
    input.addEventListener("blur", () => setTimeout(() => { list.hidden = true; }, 120));
    input.addEventListener("keydown", (e) => {
      if (e.key === "ArrowDown" || e.key === "ArrowUp") {
        if (!items.length) return;
        e.preventDefault();
        active = (active + (e.key === "ArrowDown" ? 1 : items.length - 1)) % items.length;
        $$("#suggestions li[data-k]").forEach((li, k) => li.classList.toggle("active", k === active));
      } else if (e.key === "Enter") {
        choose(items[active]);
      } else if (e.key === "Escape") {
        list.hidden = true;
      }
    });
    clear.addEventListener("click", () => { input.value = ""; clear.hidden = true; list.hidden = true; input.focus(); });
  }

  function initControls() {
    $$("[data-view]").forEach((b) => b.addEventListener("click", (e) => { e.preventDefault(); showView(b.dataset.view); }));
    $$('[data-guide]').forEach(b => b.addEventListener('click', () => {
      showView('map'); showOverview();
      document.body.classList.remove('panel-collapsed');
      $('#panel-tab').setAttribute('aria-label','Collapse panel');
      const input = $('#panel input'); if(input && b.dataset.guide === 'barangay') input.focus();
    }));
    $$(".seg").forEach((b) => b.addEventListener("click", () => setModel(b.dataset.model)));
    $$(".pill-btn[data-mode]").forEach((btn) => btn.addEventListener("click", () => {
      $$(".pill-btn[data-mode]").forEach((c) => c.classList.toggle("active", c === btn));
      state.colorMode = btn.dataset.mode;
      $("#map-mode-label").textContent={sim:"Road closure impact",pred:"Estimated closure impact",err:"Prediction difference"}[state.colorMode];
      document.body.classList.toggle("advanced-mode",state.colorMode!=="sim");
      restyleRoads();
    }));

    const menu = $("#content-menu"), menuBtn = $("#content-btn");
    menuBtn.addEventListener("click", (e) => { e.stopPropagation(); menu.hidden = !menu.hidden; menuBtn.setAttribute("aria-expanded", String(!menu.hidden)); });
    document.addEventListener("click", (e) => { if (!menu.hidden && !menu.contains(e.target)) { menu.hidden = true; menuBtn.setAttribute("aria-expanded", "false"); } });
    $("#opt-labels").addEventListener("change", (e) => {
      const layer = labelLayers[state.basemap];
      if (!layer) return;
      if (e.target.checked) layer.addTo(map); else map.removeLayer(layer);
    });
    $("#opt-brgy-labels").addEventListener("change", (e) => map.getContainer().classList.toggle("hide-brgy-labels", !e.target.checked));
    $("#opt-barangays").addEventListener("change", restyleBarangays);
    $("#opt-hospitals").addEventListener("change", (e) => { if (e.target.checked) hospitalLayer.addTo(map); else map.removeLayer(hospitalLayer); });
    $("#opt-landslide").addEventListener("change", (e) => {
      if (e.target.checked) landslideLayer.addTo(map); else map.removeLayer(landslideLayer);
      if (state.panel === "overview") renderOverview();
    });
    $("#opt-noteligible").addEventListener("change", (e) => { state.showNotEligible = e.target.checked; restyleRoads(); });

    $("#layer-btn").addEventListener("click", () => setBasemap(state.basemap === "map" ? "satellite" : "map"));
    $("#panel-tab").addEventListener("click", () => {
      const collapsed = document.body.classList.toggle("panel-collapsed");
      $("#panel-tab").setAttribute("aria-label", collapsed ? "Expand panel" : "Collapse panel");
    });
    $("#sheet-handle").addEventListener("click", () => {
      const s = $("#sheet");
      s.classList.toggle("collapsed");
      document.documentElement.style.setProperty("--sheet-h", s.classList.contains("collapsed") ? "92px" : "236px");
    });
    $("#rank-scope").addEventListener("change", renderRanking);
    $("#scatter-test-only").addEventListener("change", renderScatter);
    $("#scatter").addEventListener("click", scatterClick);
    document.addEventListener("keydown", (e) => {
      if (e.key !== "Escape") return;
      if (!menu.hidden) menu.hidden = true;
      else if ($$(".view").some((v) => !v.hidden)) showView("map");
      else if (state.panel !== "overview") showOverview();
    });
  }

  // ---------------------------------------------------------------- boot
  async function load(path) {
    const res = await fetch(path);
    if (!res.ok) throw new Error(`Could not load ${path} (${res.status})`);
    return res.json();
  }

  async function main() {
    initMap();
    try {
      const [roads, barangays, hospitals, landslide, impacts, metrics] = await Promise.all([
        load("data/roads.geojson"), load("data/barangays.geojson"), load("data/hospitals.geojson"),
        load("data/landslide.geojson"), load("data/closure_impacts.json"), load("data/metrics.json"),
      ]);
      state.impacts = impacts;
      addLandslide(landslide);
      addBarangays(barangays);
      addRoads(roads);
      addHospitals(hospitals);

      Object.entries(impacts).forEach(([i, rows]) => rows.forEach(([b, v, iso]) => {
        (state.byBarangay[b] = state.byBarangay[b] || []).push([Number(i), v, iso]);
      }));
      state.byBarangay.forEach((rows) => rows && rows.sort((a, b) => b[1] - a[1]));

      const simulated = state.roads.filter(isSim);
      state.simRank = rankBy(simulated, (r) => r.sim);
      state.predRank = { hgb: rankBy(simulated, (r) => r.hgb), rf: rankBy(simulated, (r) => r.rf) };
      computeBreaks();
      buildSearchIndex();
      state.metrics = metrics;
      restyleRoads();
      restyleBarangays();
      initControls();
      renderOverview();
      renderRanking();
      renderMetrics();
      renderDashboard();
      showView("overview");
      $$(".model-name").forEach((el) => { el.textContent = MODEL_LABEL[state.model]; });
      map.invalidateSize();
      map.fitBounds(homeBounds, { paddingTopLeft: window.innerWidth<850?[20,100]:[430,70], paddingBottomRight: window.innerWidth<850?[35,150]:[80,20] });
      $("#loading").classList.add("hidden");
    } catch (err) {
      console.error(err);
      $("#loading").innerHTML = `Failed to load data: ${esc(err.message)}.<br>If you opened index.html directly, run a local server instead (see README).`;
    }
  }

  main();
})();
