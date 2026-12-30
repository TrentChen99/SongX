"use strict";
const $ = (id) => document.getElementById(id);
const paths = {
  play: "M6 4L20 12L6 20Z",
  pause: "M6 4h4v16H6z M14 4h4v16h-4z",
  home: "M5 5v14M19 5L9 12l10 7z",
  plus: "M12 5v14M5 12h14",
  close: "M6 6l12 12M18 6L6 18",
  library: "M4 4v16M9 4v16M14 5l5 15",
  upload: "M4 15v5h16v-5M12 15V3m-5 5l5-5 5 5",
  download: "M4 16v4h16v-4M12 3v12m-5-5 5 5 5-5",
  search: "M17 10a7 7 0 1 1-14 0 7 7 0 1 1 14 0M15 15l6 6",
  loop: "M3 12V9q0-3 3-3h14l-3-3m3 3-3 3M21 12v3q0 3-3 3H4l3 3m-3-3 3-3",
  volume: "M3 9h4l5-4v14l-5-4H3zM16 8q4 4 0 8m3-11q6 7 0 14",
  silent: "M3 9h4l5-4v14l-5-4H3zM16 9l6 6m0-6-6 6",
  reset: "M4 4v6h6M4 10a8 8 0 1 1 2 8",
};
const icon = (k) =>
  '<svg aria-hidden="true" viewBox="0 0 24 24" stroke="currentColor" stroke-linejoin="round" stroke-linecap="round" stroke-width="1.8" fill="' +
  (["play", "pause"].includes(k) ? "currentColor" : "none") +
  '"><path d="' +
  paths[k] +
  '"/></svg>';
document
  .querySelectorAll("[data-icon]")
  .forEach((el) => el.insertAdjacentHTML("afterbegin", icon(el.dataset.icon)));
document
  .querySelectorAll("button[aria-label]")
  .forEach((el) => (el.title = el.ariaLabel));
const fmt = (x) =>
  Math.floor(x / 60) + ":" + String(Math.floor(x % 60)).padStart(2, "0");
const label = (s) =>
  s.tracks.includes("lead")
    ? s.tracks.includes("backing")
      ? "Guitar split"
      : "Guitar pair"
    : s.tracks.length + " tracks";
const nameOf = (k) =>
  ({ lead: "Lead guitar", rhythm: "Rhythm guitar", backing: "Backing" })[k] ||
  k[0].toUpperCase() + k.slice(1);
function cover(c, s) {
  const g = c.getContext("2d"),
    n = c.width;
  const colors = {
    3: ["#30264d", "#fc795d", "#ffdc9e", "#1e193b"],
    2: ["#162344", "#6296cd", "#fff0bf", "#091c38"],
    4: ["#20423c", "#91d1ab", "#fcf9c3", "#112931"],
    6: ["#412249", "#ec92b8", "#ffd3be", "#22172e"],
  }[s.tracks.length];
  g.resetTransform();
  g.scale(n / 200, n / 200);
  const grad = g.createLinearGradient(0, 0, 0, 160);
  grad.addColorStop(0, colors[0]);
  grad.addColorStop(0.7, colors[1]);
  grad.addColorStop(1, colors[2]);
  g.fillStyle = grad;
  g.fillRect(0, 0, 200, 200);
  let seed = [...s.id].reduce((a, x) => a + x.charCodeAt(0), 0);
  const rand = () => (seed = (seed * 16807) % 2147483647) / 2147483647;
  g.fillStyle = colors[2];
  for (let i = 0; i < 75; i++) g.fillRect(rand() * 200, rand() * 83, 1, 1);
  g.beginPath();
  g.arc(80 + rand() * 55, 84, 36, 0, Math.PI * 2);
  g.fill();
  for (let k = 0; k < 7; k++) {
    g.beginPath();
    g.moveTo(0, 200);
    let y = 0,
      phase = rand() * 6;
    for (let i = 0; i <= 200; i++) {
      y = 0.94 * y + rand() * 4 - 2;
      g.lineTo(
        i,
        101 +
          k * 13 +
          Math.sin(phase + i * 0.033) * 14 +
          Math.cos(phase * 2 + i * 0.08) * 4 +
          y,
      );
    }
    g.lineTo(200, 200);
    g.fillStyle = colors[3];
    g.globalAlpha = 0.28 + k * 0.115;
    g.fill();
  }
  g.globalAlpha = 1;
}
let songs = [],
  selected,
  tracks = [],
  ctx,
  bus,
  epoch = 0,
  offset = 0,
  started = 0,
  playing = false,
  duration = 0,
  speed = 1,
  loop = false,
  muted = false;
let busy = false,
  jobId = null,
  watch = 0,
  loadAbort;
const alertUser = (msg) => {
  $("notice").textContent = msg;
  $("notice").hidden = !msg;
};
async function api(url, opts) {
  const r = await fetch(url, opts);
  if (!r.ok)
    throw Error(
      {
        409: "Another separation is running.",
        413: "File too large.",
        507: "Free at least 2.3 GB of disk space.",
      }[r.status] ||
        "Could not complete the request. Check the SongX launcher.",
    );
  return r.json();
}
function drawList() {
  const el = $("list");
  el.replaceChildren();
  $("count").textContent = songs.length;
  for (const s of songs) {
    if (
      !(s.title + " " + label(s))
        .toLowerCase()
        .includes($("filter").value.trim().toLowerCase())
    )
      continue;
    const b = document.createElement("button");
    b.className = "song";
    b.title = s.title + " · " + label(s);
    b.innerHTML =
      '<canvas class="cover" width="96" height="96"></canvas><span class="grow"><strong></strong><small></small></span>';
    b.querySelector("strong").textContent = s.title;
    b.querySelector("small").textContent = label(s) + " · " + fmt(s.duration);
    b.setAttribute("aria-current", selected?.id === s.id);
    cover(b.firstChild, s);
    b.onclick = () => {
      $("sidebar").classList.remove("open");
      loadSong(s);
    };
    el.append(b);
  }
  if (!el.childElementCount)
    el.textContent = songs.length ? "No matches" : "No songs yet";
}
$("filter").oninput = drawList;
$("libraryToggle").onclick = () => $("sidebar").classList.toggle("open");
async function refresh(id) {
  songs = await api("/songs");
  let s = songs.find((s) => s.id === id) || songs[0];
  if (s && selected?.id !== s.id) await loadSong(s);
  else drawList();
  $("welcome").hidden = !!s;
}
const pos = () =>
  playing ? Math.max(0, (ctx.currentTime - started) * speed) : offset;
function halt() {
  offset = Math.min(duration, pos());
  playing = false;
  for (const t of tracks) {
    if (t.src) {
      t.src.stop();
      t.src.disconnect();
      t.src = null;
    }
  }
  sync();
}
function start() {
  if (!tracks.length || $("play").disabled) return;
  if (offset >= duration - 0.001) offset = 0;
  ctx.resume();
  const at = ctx.currentTime + 0.04;
  started = at - offset / speed;
  for (const t of tracks) {
    const node = (t.src = ctx.createBufferSource());
    node.buffer = t.audio;
    node.playbackRate.value = speed;
    node.loop = loop;
    node.connect(t.gain);
    node.start(at, offset);
  }
  playing = true;
  sync();
}
function seek(x) {
  const resume = playing;
  halt();
  offset = Math.max(0, Math.min(duration, x));
  if (resume) start();
  render();
}
function sync() {
  $("play").innerHTML = icon(playing ? "pause" : "play");
  $("play").title = $("play").ariaLabel = playing ? "Pause" : "Play";
  const solo = tracks.some((t) => t.solo);
  for (const t of tracks) {
    const off = t.mute || (solo && !t.solo);
    t.row.classList.toggle("quiet", off);
    t.gain.gain.setTargetAtTime(off ? 0 : t.vol, ctx.currentTime, 0.009);
    for (const k of ["solo", "mute"])
      t[k + "Btn"].setAttribute("aria-pressed", !!t[k]);
    const own =
      playing && !off && t.solo && tracks.filter((x) => x.solo).length === 1;
    t.button.innerHTML = icon(own ? "pause" : "play");
    t.button.ariaLabel = t.button.title =
      (own ? "Pause " : "Play only ") + nameOf(t.key);
    t.input.value = t.vol;
    t.output.textContent = Math.round(t.vol * 100) + "%";
  }
}
function render() {
  if (!duration) return;
  let x = pos();
  if (x >= duration && playing) {
    if (loop) {
      started += (Math.floor(x / duration) * duration) / speed;
      x %= duration;
    } else {
      halt();
      offset = x = 0;
    }
  }
  $("current").textContent = fmt(x);
  $("seek").value = x;
  $("rack").style.setProperty("--pos", (100 * x) / duration + "%");
}
function frame() {
  if (playing) render();
  requestAnimationFrame(frame);
}
frame();
$("play").onclick = () => (playing ? halt() : start());
$("home").onclick = () => seek(0);
$("seek").oninput = (e) => seek(+e.target.value);
$("rate").onchange = (e) => {
  const was = playing;
  halt();
  speed = +e.target.value;
  if (was) start();
};
$("loop").onclick = () => {
  const was = playing;
  halt();
  loop = !loop;
  $("loop").setAttribute("aria-pressed", loop);
  if (was) start();
};
function master() {
  if (bus)
    bus.gain.setTargetAtTime(
      muted ? 0 : +$("master").value,
      ctx.currentTime,
      0.01,
    );
  $("sound").innerHTML = icon(muted ? "silent" : "volume");
  $("sound").ariaLabel = $("sound").title = muted
    ? "Unmute master"
    : "Mute master";
}
$("master").oninput = () => {
  muted = false;
  master();
};
$("sound").onclick = () => {
  muted = !muted;
  master();
};
$("reset").onclick = () => {
  for (const t of tracks)
    Object.assign(t, { mute: false, solo: false, vol: 1 });
  muted = false;
  $("master").value = 0.85;
  master();
  sync();
};
document.onkeydown = (e) => {
  if (
    !tracks.length ||
    $("importer").open ||
    e.ctrlKey ||
    e.altKey ||
    e.metaKey ||
    e.target.matches("input,select,a") ||
    (e.target.matches("button:focus-visible") && e.code === "Space")
  )
    return;
  if (e.code === "Space") {
    e.preventDefault();
    $("play").click();
  }
  if (["ArrowRight", "ArrowLeft"].includes(e.key)) {
    e.preventDefault();
    seek(pos() + (e.key === "ArrowRight" ? 5 : -5));
  }
};
function scrub(el) {
  let resume = false;
  const move = (e) => {
    const r = el.getBoundingClientRect();
    offset =
      Math.max(0, Math.min(1, (e.clientX - r.left) / r.width)) * duration;
    render();
  };
  el.onpointerdown = (e) => {
    if (e.button !== 0) return;
    resume = playing;
    halt();
    el.setPointerCapture(e.pointerId);
    move(e);
  };
  el.onpointermove = (e) => {
    if (el.hasPointerCapture(e.pointerId)) move(e);
  };
  el.onlostpointercapture = () => {
    if (resume) start();
    resume = false;
  };
}
scrub($("ticks"));
function waveform(canvas, a, color) {
  const g = canvas.getContext("2d"),
    left = a.getChannelData(0),
    right = a.getChannelData(a.numberOfChannels - 1);
  const peaks = new Float32Array(720);
  let max = 0.001;
  for (let i = 0; i < peaks.length; i++) {
    const end = Math.floor(((i + 1) * left.length) / peaks.length);
    for (
      let j = Math.floor((i * left.length) / peaks.length);
      j < end;
      j += Math.max(1, Math.floor(left.length / 720000))
    )
      peaks[i] = Math.max(peaks[i], Math.abs(left[j]), Math.abs(right[j]));
    max = Math.max(max, peaks[i]);
  }
  g.fillStyle = color;
  peaks.forEach((v, i) => {
    const h = 1 + 85 * Math.pow(v / max, 0.68);
    g.fillRect(3 * i, 100 - h, 3, 2 * h);
  });
}
function row(t, i) {
  const name = nameOf(t.key),
    el = (t.row = document.createElement("div"));
  const color = [
    "#c0f574",
    "#ad9bff",
    "#69cfed",
    "#f5b378",
    "#ef91b7",
    "#80ddbc",
  ][i];
  el.className = "track";
  el.style.setProperty("--tint", color);
  el.innerHTML =
    '<div class="controls"><div class="name flex"><button class="individual"></button><span></span></div><div class="adjust flex"><button class="mute">M</button><button class="solo">S</button><input type="range" min="0" max="1" step=".01"><output></output></div></div><div class="wave"><canvas width="2160" height="200"></canvas></div><a class="save">' +
    icon("download") +
    "</a>";
  el.querySelector("span").textContent = name;
  t.button = el.querySelector(".individual");
  t.button.onclick = () => {
    if (
      playing &&
      t.solo &&
      !t.mute &&
      tracks.filter((x) => x.solo).length === 1
    ) {
      halt();
      return;
    }
    for (const other of tracks) other.solo = other === t;
    t.mute = false;
    sync();
    if (!playing) start();
  };
  for (const k of ["mute", "solo"]) {
    const b = (t[k + "Btn"] = el.querySelector("." + k));
    b.ariaLabel = b.title = (k === "mute" ? "Mute " : "Solo ") + name;
    b.onclick = () => {
      t[k] = !t[k];
      if (k === "solo" && t.solo) t.mute = false;
      sync();
    };
  }
  t.input = el.querySelector("input");
  t.input.ariaLabel = name + " volume";
  t.output = el.querySelector("output");
  t.input.oninput = () => {
    t.vol = +t.input.value;
    sync();
  };
  const a = el.querySelector("a");
  a.href = t.url;
  a.download = selected.title + " - " + name + ".wav";
  a.ariaLabel = a.title = "Download " + name + " WAV";
  waveform(el.querySelector("canvas"), t.audio, color);
  scrub(el.querySelector(".wave"));
  $("rows").append(el);
}
async function loadSong(s) {
  const id = ++epoch;
  loadAbort?.abort();
  loadAbort = new AbortController();
  halt();
  for (const t of tracks) t.gain.disconnect();
  tracks = [];
  selected = s;
  offset = 0;
  duration = s.duration;
  $("studio").hidden = false;
  $("welcome").hidden = true;
  $("play").disabled = true;
  $("title").textContent = s.title.replace(/ \(guitars\)$/, "");
  $("kind").textContent = label(s);
  $("details").textContent = "Loading audio…";
  cover($("art"), s);
  drawList();
  $("rows").replaceChildren();
  $("length").textContent = fmt(duration);
  $("seek").max = duration;
  render();
  $("ticks").replaceChildren();
  for (let i = 0; i <= 4; i++) {
    const tick = document.createElement("span");
    tick.textContent = fmt((duration * i) / 4);
    $("ticks").append(tick);
  }
  try {
    if (!ctx) {
      ctx = new AudioContext({ sampleRate: 44100 });
      bus = ctx.createGain();
      bus.connect(ctx.destination);
      master();
    }
    const next = [];
    for (const key of s.tracks) {
      const url = "/audio/" + encodeURIComponent(s.id) + "/" + key + ".wav";
      const r = await fetch(url, { signal: loadAbort.signal });
      if (!r.ok) throw Error();
      const audio = await ctx.decodeAudioData(await r.arrayBuffer());
      if (epoch !== id) return;
      next.push({ key, url, audio, vol: 1, solo: false, mute: false });
    }
    tracks = next;
    tracks.forEach((t, i) => {
      t.gain = ctx.createGain();
      t.gain.connect(bus);
      row(t, i);
    });
    sync();
    $("play").disabled = false;
    $("details").textContent =
      fmt(duration) +
      "   ·   " +
      tracks.length +
      " tracks   ·   44.1 kHz stereo";
  } catch (e) {
    if (epoch === id)
      $("details").textContent =
        "Audio unavailable. Reopen this song or check its WAV files.";
  }
}
function setBusy(v) {
  busy = v;
  $("job").hidden = !v;
  for (const id of ["add", "choose", "start", "drop"]) $(id).disabled = v;
}
async function poll(init = false) {
  const seq = ++watch;
  try {
    const s = await api("/status");
    if (watch !== seq) return;
    if (s.busy) {
      jobId = s.id;
      setBusy(true);
      $("jobTitle").textContent = s.title;
      $("phase").textContent = s.message;
      $("pct").textContent = s.percent + "%";
      $("bar").value = s.percent;
      setTimeout(() => {
        if (seq === watch) poll();
      }, 1200);
    } else {
      setBusy(false);
      jobId = null;
      if (!init && s.error) alertUser(s.error);
      if (!init && s.result) {
        $("filter").value = "";
        await refresh(s.result);
      }
    }
  } catch {
    setBusy(false);
    alertUser("Connection lost. Open python app.py and refresh this tab.");
  }
}
$("cancel").onclick = async () => {
  if (jobId) {
    try {
      await api("/cancel?id=" + jobId, { method: "POST" });
    } catch {}
    await poll();
  }
};
function openDialog() {
  if (busy) return;
  $("mode").value = "guitar";
  $("mode").onchange();
  $("importer").showModal();
}
$("mode").onchange = () => {
  $("hint").textContent = {
    guitar:
      "Two models isolate the guitars and split the parts. This can take several minutes.",
    4: "Vocals, drums, bass and other instruments.",
    6: "Vocals, drums, bass, guitar, piano and other instruments.",
  }[$("mode").value];
};
$("add").onclick = $("start").onclick = $("drop").onclick = openDialog;
$("close").onclick = () => $("importer").close();
$("choose").onclick = () => $("file").click();
$("file").onchange = (e) => {
  split(e.target.files[0], $("mode").value);
  e.target.value = "";
};
async function split(f, mode = "guitar") {
  if (!f || busy) return;
  $("importer").close();
  $("sidebar").classList.remove("open");
  if (!/\.(mp3|wav|flac)$/i.test(f.name) || !f.size || f.size > 300 * 1024 ** 2)
    return alertUser("Choose one MP3, WAV or FLAC file up to 300 MB.");
  ++watch;
  alertUser("");
  setBusy(true);
  $("jobTitle").textContent = f.name;
  $("phase").textContent = "Reading audio";
  $("bar").value = 0;
  $("pct").textContent = "0%";
  $("cancel").disabled = true;
  try {
    const data = await api(
      "/split?mode=" +
        mode +
        "&title=" +
        encodeURIComponent(f.name.replace(/\.[^.]+$/, "")),
      { method: "POST", body: f },
    );
    jobId = data.id;
    await poll();
  } catch (e) {
    alertUser(e.message);
    setBusy(false);
    poll(true);
  } finally {
    $("cancel").disabled = false;
  }
}
document.ondragover = (e) => {
  e.preventDefault();
  if (!busy && !$("importer").open) $("veil").hidden = false;
};
document.ondragleave = (e) => {
  if (!e.relatedTarget) $("veil").hidden = true;
};
document.ondrop = (e) => {
  e.preventDefault();
  $("veil").hidden = true;
  if (busy) return alertUser("Finish or cancel the current split first.");
  if (e.dataTransfer.files.length !== 1)
    return alertUser("Drop one audio file at a time.");
  split(
    e.dataTransfer.files[0],
    $("importer").open ? $("mode").value : "guitar",
  );
};
refresh().catch(() =>
  alertUser("Library unavailable. Restart SongX and refresh."),
);
poll(true);
