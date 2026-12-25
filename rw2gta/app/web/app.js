"use strict";
const $ = id => document.getElementById(id);
const token = document.querySelector("meta[name=token]").content;
let state = { maps: [], job: {}, game: null }, centre = { lat: 46.1885, lng: -123.8313 }, place = "Astoria, Oregon", seen = null;

async function get(path) {
  const r = await fetch(path), data = await r.json();
  if (!r.ok) throw new Error(data.error || "Something went wrong.");
  return data;
}
async function post(name, body = {}) {
  const r = await fetch("/api/" + name, { method: "POST", headers: { "X-Token": token }, body: JSON.stringify(body) });
  const data = await r.json();
  if (!r.ok) throw new Error(data.error || "Something went wrong.");
}
function el(tag, props = {}, ...children) {
  const e = Object.assign(document.createElement(tag), props);
  e.append(...children.filter(c => c != null));
  return e;
}
let toastTimer;
function fail(e) {
  $("toast").textContent = e.message || e;
  $("toast").hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => { $("toast").hidden = true; }, 9000);
}
const act = work => async () => { try { await work(); await refresh(); } catch (e) { fail(e); } };
function ask(title, text, yes, input) {
  $("dTitle").textContent = title; $("dText").textContent = text; $("dYes").textContent = yes;
  $("dInput").hidden = input === undefined; $("dInput").value = input || "";
  $("dialog").returnValue = "no"; $("dialog").showModal();
  return new Promise(done => { $("dialog").onclose = () => done($("dialog").returnValue === "yes" ? (input === undefined ? true : $("dInput").value) : null); });
}

// ---------------------------------------------------------------- map

const map = L.map("map").setView(centre, 14);
L.tileLayer("https://tile.openstreetmap.org/{z}/{x}/{y}.png", { maxZoom: 19,
  attribution: '&copy; <a href="https://www.openstreetmap.org/copyright" target="_blank">OpenStreetMap</a> contributors' }).addTo(map);
const pin = L.marker(centre, { draggable: true, alt: "Centre of the map area", icon: L.divIcon({ className: "", iconSize: [26, 26], iconAnchor: [13, 13],
  html: '<svg width="26" height="26"><circle cx="13" cy="13" r="9" fill="#f0b429" stroke="#1d1600" stroke-width="3"/></svg>' }) }).addTo(map);
const area = L.rectangle([[0, 0], [0, 0]], { color: "#1d1600", weight: 3, fillColor: "#f0b429", fillOpacity: .22, interactive: false }).addTo(map);

function drawArea(fit) {
  const size = +$("size").value, dy = size / 2 / 111195, dx = dy / Math.cos(centre.lat * Math.PI / 180);
  area.setBounds([[centre.lat - dy, centre.lng - dx], [centre.lat + dy, centre.lng + dx]]);
  pin.setLatLng(centre);
  $("sizeText").textContent = `${(size / 1000).toFixed(1)} × ${(size / 1000).toFixed(1)} km`;
  $("sizeHint").textContent = size > 3600 ? "Experimental. The map takes the place of Los Santos, which is gone until you remove the map; your game files stay as they are. Generating takes half an hour or more, and several gigabytes of disk space." : size > 2100 ? "Areas this large are new and take 10 minutes or more. Try a smaller one first in dense cities. The preview shows simple buildings, the game shows the full ones around you." : size > 1200 ? "Takes several minutes. The preview shows simple buildings, the game shows the full ones around you." : "";
  if (fit) map.fitBounds(area.getBounds(), { padding: [60, 60] });
}
function pick(lat, lng, name = "", fit = false) {
  centre = { lat, lng: ((lng + 540) % 360) - 180 }; place = name; drawArea(fit);
}
map.on("click", e => pick(e.latlng.lat, e.latlng.lng));
pin.on("drag", e => { centre = e.latlng; place = ""; drawArea(); });
$("size").oninput = () => drawArea();

$("search").onsubmit = async e => {
  e.preventDefault();
  if (!$("q").value.trim()) return;
  const list = $("results");
  list.hidden = false; list.replaceChildren(el("li", { className: "hint", textContent: "Searching…" }));
  try {
    const found = await get("/api/search?q=" + encodeURIComponent($("q").value));
    list.replaceChildren(...found.map(r => el("li", {}, el("button", { textContent: r.name, onclick: () => {
      list.hidden = true; pick(r.lat, r.lon, r.name.split(", ").filter((_, i, a) => i === 0 || i === a.length - 1).join(", "), true);
    } }))));
    if (!found.length) list.replaceChildren(el("li", { className: "hint", textContent: "Nothing found. Try another spelling, or click the map." }));
  } catch (err) { list.hidden = true; fail("The search did not answer. You can still click the map. (" + err.message + ")"); }
};

// ---------------------------------------------------------------- jobs and maps

$("generate").onclick = act(() => post("generate", { lat: centre.lat, lon: centre.lng, size: +$("size").value,
  quality: document.querySelector("[name=quality]:checked").value, place, rooms: $("rooms").checked, winter: $("winter").checked }));
$("rooms").checked = localStorage.getItem("rooms") !== "no";
$("rooms").onchange = () => localStorage.setItem("rooms", $("rooms").checked ? "yes" : "no");
$("cancel").onclick = act(() => post("cancel"));

const minutes = s => s < 60 ? `${Math.round(s)} s` : `${Math.floor(s / 60)} min ${Math.round(s % 60)} s`;
function showJob() {
  const j = state.job, on = j.state === "running";
  $("job").hidden = !on;
  $("generate").disabled = on;
  $("cancel").hidden = j.kind !== "generate";
  if (on) {
    $("jobTitle").textContent = (j.kind === "install" ? "Installing " : "Generating ") + (j.place || "map");
    $("bar").value = j.fraction;
    $("jobStep").textContent = `${j.step} (${minutes(Date.now() / 1000 - j.started)})`;
  }
}
function showMaps() {
  const busy = state.job.state === "running";
  $("maps").replaceChildren(...state.maps.map(m => {
    const live = state.installed === m.id, size = (m.size_m[0] / 1000).toFixed(1);
    return el("li", {},
      el("strong", { textContent: m.place || "Unnamed place" }), live ? el("span", { className: "tag", textContent: "  In the game" }) : null,
      el("div", { className: "meta", textContent: `${size} × ${size} km, ${m.buildings.toLocaleString()} buildings, ${m.quality || "balanced"} quality` + (m.rooms ? `, ${m.rooms} to walk into` : "") + (m.climate?.snow ? ", snow" : "") }),
      el("div", { className: "row" },
        el("button", { className: "quiet", textContent: "View in 3D", onclick: () => openViewer(m) }),
        live ? el("button", { className: "quiet", textContent: "Remove from GTA V", disabled: busy, onclick: act(() => post("uninstall")) })
             : el("button", { className: "quiet", textContent: "Install in GTA V", disabled: busy || !state.game, onclick: () => installMap(m) }),
        el("button", { className: "quiet", textContent: "Regenerate", disabled: busy, onclick: act(async () => {
          pick(m.lat, m.lon, m.place); $("size").value = Math.round(m.size_m[0]); drawArea(true);
          await post("generate", { lat: m.lat, lon: m.lon, size: Math.min(Math.round(m.size_m[0]), +$("size").max), quality: document.querySelector("[name=quality]:checked").value, place: m.place, rooms: $("rooms").checked, winter: $("winter").checked });
        }) }),
        el("button", { className: "quiet", textContent: "Delete", disabled: busy, onclick: act(async () => {
          if (await ask("Delete this map?", `"${m.place}" is deleted from this PC.` + (live ? " The copy inside GTA V stays until you remove it." : ""), "Delete map")) await post("delete", { id: m.id });
        }) })));
  }));
  if (!state.maps.length) $("maps").replaceChildren(el("li", { className: "hint", textContent: "Maps you generate appear here." }));
}
async function installMap(m) {
  const yes = await ask("Install in GTA V?", `"${m.place}" is added to the "mods" folder of GTA V Legacy. The original game files are not changed. The first time, a 2 GB copy of update.rpf is made there.\n\nIn Story Mode, press F9 to visit the map. Never go online with mods installed.`, "Install map");
  if (yes) act(() => post("install", { id: m.id }))();
}
function showGame() {
  const g = state.game, box = $("game");
  const change = el("button", { className: "quiet", textContent: g ? "Change folder" : "Choose game folder", onclick: act(async () => {
    const folder = await ask("GTA V folder", "Paste the folder that contains GTA5.exe.", "Use folder", g ? g.folder : "");
    if (folder) await post("set_game", { folder });
  }) });
  if (!g) return box.replaceChildren(el("p", { className: "warn", textContent: "GTA V Legacy was not found on this PC." }), change);
  const parts = [el("p", { textContent: "GTA V: " + g.folder })];
  if (g.missing.length) parts.push(el("p", { className: "warn", textContent: "Needed before you can install a map:" }), el("ul", {}, ...g.missing.map(x => el("li", { textContent: `${x.file}: ${x.what}` }))));
  if (g.outdated) parts.push(el("p", { className: "warn", textContent: "The game was updated after mods\\update\\update.rpf was made. If the game does not start, delete that file and install the map again." }));
  if (g.problem) parts.push(el("p", { className: "bad", textContent: g.problem }));
  box.replaceChildren(...parts, change);
}

// ---------------------------------------------------------------- 3D

async function openViewer(m) {
  $("viewer").hidden = false;
  $("viewerTitle").textContent = m.place;
  $("viewerNote").textContent = "Loading…";
  try {
    await Viewer.open(`/maps/${m.id}/`, $("canvas"));
    $("viewerNote").textContent = "Map data © OpenStreetMap contributors, Overture Maps Foundation";
  } catch (e) { $("viewer").hidden = true; fail(e); }
}
$("closeViewer").onclick = () => { $("viewer").hidden = true; Viewer.close(); };

async function refresh() {
  state = await get("/api/state");
  document.querySelector("header h1").textContent = "RealWorld2GTA " + state.version;
  showJob(); showMaps(); showGame();
}
async function tick() {
  try {
    const before = state.job.state;
    state.job = await get("/api/job");
    showJob();
    if (before === "running" && state.job.state !== "running") {
      const j = state.job;
      await refresh();
      if (j.state === "failed") fail(j.error);
      if (j.state === "done" && j.kind === "generate") openViewer(state.maps.find(m => m.id === j.map));
      if (j.state === "done" && j.kind === "install") await ask("The map is in the game", "Start GTA V Legacy in Story Mode and press F9.", "OK");
    }
  } catch { /* the app is closing */ }
  setTimeout(tick, 700);
}
drawArea(true);
refresh().catch(fail).then(tick);
