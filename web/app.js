import { FilesetResolver, HandLandmarker } from "/static/vendor/tasks-vision/vision_bundle.mjs";

const $ = (id) => document.getElementById(id);
const CONNECTIONS = [[0,1],[1,2],[2,3],[3,4],[0,5],[5,6],[6,7],[7,8],[5,9],[9,10],[10,11],
  [11,12],[9,13],[13,14],[14,15],[15,16],[13,17],[0,17],[17,18],[18,19],[19,20]];

let videoLandmarker = null, imageLandmarker = null, fileset = null;
let classes = [];
const settings = { thr: 0.6, smooth: 7, hold: 600 };

// ---------- службове ----------
function setStatus(text, warn = false) {
  $("status").textContent = text;
  $("status").classList.toggle("warn", warn);
}

async function createLandmarker(mode) {
  if (!fileset) fileset = await FilesetResolver.forVisionTasks("/static/vendor/tasks-vision/wasm");
  const opts = (delegate) => ({
    baseOptions: { modelAssetPath: "/model/hand_landmarker.task", delegate },
    runningMode: mode, numHands: 1,
    minHandDetectionConfidence: 0.5, minHandPresenceConfidence: 0.5, minTrackingConfidence: 0.5,
  });
  try { return await HandLandmarker.createFromOptions(fileset, opts("GPU")); }
  catch { return await HandLandmarker.createFromOptions(fileset, opts("CPU")); }
}

function handOf(res) {
  const hs = res.handedness || res.handednesses;
  return hs && hs[0] ? hs[0][0].categoryName : "Right";
}

async function predict(landmarks, handedness, history = null) {
  const r = await fetch("/api/predict", {
    method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ landmarks: landmarks.map((p) => [p.x, p.y, p.z]), handedness, history }),
  });
  if (!r.ok) throw new Error((await r.json()).error || r.statusText);
  return r.json();
}

function drawHand(ctx, lm, w, h) {
  ctx.lineWidth = Math.max(2, w / 300);
  ctx.strokeStyle = "#3ddc97";
  for (const [a, b] of CONNECTIONS) {
    ctx.beginPath(); ctx.moveTo(lm[a].x * w, lm[a].y * h); ctx.lineTo(lm[b].x * w, lm[b].y * h); ctx.stroke();
  }
  ctx.fillStyle = "#ff4d4d";
  lm.forEach((p, i) => {
    ctx.beginPath();
    ctx.arc(p.x * w, p.y * h, [4, 8, 12, 16, 20].includes(i) ? w / 110 : w / 160, 0, 2 * Math.PI);
    ctx.fill();
  });
}

function renderTop(el, pairs) {
  el.innerHTML = pairs.map(([c, p]) => `<li><span>${c}</span><span>${(p * 100).toFixed(0)}%</span></li>`).join("");
}

function topK(proba, k) {
  return proba.map((p, i) => [classes[i], p]).sort((a, b) => b[1] - a[1]).slice(0, k);
}

// ---------- камера ----------
const video = $("video"), overlay = $("overlay"), octx = overlay.getContext("2d");
let running = false, inFlight = false, history = [], lastT = performance.now(), fps = 0;
let motionBuf = [];      // останні ~1.5 с кадрів — для динамічних літер (Ґ, Ї, Й, Щ)
let hasMotion = false;
const typer = { text: "", cand: null, since: 0, locked: null };

function updateTyper(letter, now) {
  if (!letter) { typer.cand = null; typer.locked = null; $("hold-bar").style.width = "0"; return; }
  if (letter !== typer.cand) { typer.cand = letter; typer.since = now; }
  const prog = letter === typer.locked ? 0 : Math.min((now - typer.since) / settings.hold, 1);
  $("hold-bar").style.width = `${prog * 100}%`;
  if (prog >= 1) { typer.text += letter; typer.locked = letter; renderTyped(); }
}
function renderTyped() { $("typed").textContent = typer.text; }

// ---------- абетка ----------
let alphabet = {};  // літера → {file, dynamic}
async function loadAlphabet(modelClasses) {
  let meta;
  try { meta = await (await fetch("/static/alphabet/alphabet.json")).json(); }
  catch { $("alpha-note").textContent = "Абетку ще не створено: запустіть make_alphabet.bat"; return; }
  const known = new Set(modelClasses);
  $("alpha-grid").innerHTML = meta.letters.map((e) => {
    alphabet[e.letter] = e;
    const img = e.file ? `<img src="/static/alphabet/${e.file}" alt="${e.letter}" loading="lazy">`
                       : `<div class="none">немає в датасеті</div>`;
    let tag = "";
    if (e.dynamic && known.has(e.letter) && hasMotion) tag = `<span class="tag ok">з рухом · розпізнається</span>`;
    else if (e.dynamic && known.has(e.letter)) tag = `<span class="tag">з рухом · ненадійно</span>`;
    else if (e.dynamic) tag = `<span class="tag">з рухом · не розпізнається</span>`;
    else if (!e.file) tag = `<span class="tag">не розпізнається</span>`;
    else if (known.size && !known.has(e.letter)) tag = `<span class="tag">немає в моделі</span>`;
    else tag = `<span class="tag ok">розпізнається</span>`;
    return `<div class="alpha"><div class="l">${e.letter}</div>${img}${tag}</div>`;
  }).join("");
  $("alpha-source").textContent = `Кадри: ${meta.source}`;
}

function showRef(letter) {
  const e = letter && alphabet[letter];
  $("ref-img").hidden = !(e && e.file);
  if (e && e.file && $("ref-img").dataset.l !== letter) {
    $("ref-img").src = `/static/alphabet/${e.file}`;
    $("ref-img").dataset.l = letter;
  }
  $("ref-cap").textContent = e && e.file ? "так виглядає ця літера в датасеті" : "";
}

function showLetter(letter, conf) {
  showRef(letter);
  $("letter").textContent = letter || "·";
  $("letter").classList.toggle("dim", !letter);
  $("conf-bar").style.width = `${(conf || 0) * 100}%`;
  $("conf").textContent = conf ? `впевненість: ${(conf * 100).toFixed(0)}%` : "впевненість: —";
}

async function loop() {
  if (!running) return;
  const now = performance.now();
  if (video.readyState >= 2) {
    overlay.width = video.videoWidth; overlay.height = video.videoHeight;
    let res;
    try { res = videoLandmarker.detectForVideo(video, now); }
    catch (e) { setStatus(`MediaPipe: ${e.message}`, true); requestAnimationFrame(loop); return; }
    octx.clearRect(0, 0, overlay.width, overlay.height);
    if (res.landmarks && res.landmarks.length) {
      const lm = res.landmarks[0];
      const hand = handOf(res);
      drawHand(octx, lm, overlay.width, overlay.height);
      motionBuf.push({ t: now / 1000, landmarks: lm.map((p) => [p.x, p.y, p.z]), handedness: hand });
      while (motionBuf.length && now / 1000 - motionBuf[0].t > 1.5) motionBuf.shift();
      if (!inFlight) {
        inFlight = true;
        predict(lm, hand, hasMotion ? motionBuf : null).then((r) => {
          classes = r.classes;
          history.push(r.proba);
          while (history.length > settings.smooth) history.shift();
          const avg = r.proba.map((_, i) => history.reduce((s, h) => s + h[i], 0) / history.length);
          const top = topK(avg, 3);
          const letter = top[0][1] >= settings.thr ? top[0][0] : null;
          showLetter(letter, top[0][1]);
          renderTop($("top3"), top);
          updateTyper(letter, performance.now());
        }).catch((e) => setStatus(e.message, true)).finally(() => { inFlight = false; });
      }
    } else {
      history = []; motionBuf = []; showLetter(null, 0); $("top3").innerHTML = ""; updateTyper(null, now);
    }
    fps = 0.9 * fps + 0.1 * (1000 / Math.max(now - lastT, 1));
    lastT = now;
    $("fps").textContent = `${fps.toFixed(0)} кадрів/с`;
  }
  requestAnimationFrame(loop);
}

async function openCamera(deviceId) {
  const dev = deviceId ? { deviceId: { exact: deviceId } } : {};
  // спершу просимо HD, якщо камера не вміє — будь-який режим
  try {
    return await navigator.mediaDevices.getUserMedia({ video: { ...dev, width: { ideal: 1280 }, height: { ideal: 720 } } });
  } catch (e) {
    if (e.name === "NotAllowedError") throw e;
    return await navigator.mediaDevices.getUserMedia({ video: deviceId ? dev : true });
  }
}

async function fillCameraList(currentStream) {
  const sel = $("cam-select");
  const cams = (await navigator.mediaDevices.enumerateDevices()).filter((d) => d.kind === "videoinput");
  const currentId = currentStream.getVideoTracks()[0]?.getSettings().deviceId;
  sel.innerHTML = cams.map((c, i) =>
    `<option value="${c.deviceId}" ${c.deviceId === currentId ? "selected" : ""}>${c.label || "Камера " + (i + 1)}</option>`).join("");
  sel.hidden = cams.length < 2;
}

async function switchCamera(deviceId) {
  if (!running) return;
  video.srcObject?.getTracks().forEach((t) => t.stop());
  try {
    video.srcObject = await openCamera(deviceId);
    await video.play();
    setStatus(statusText);
  } catch (e) { setStatus(cameraError(e), true); }
}

function cameraError(e) {
  const tips = {
    NotReadableError: "Камера зайнята іншою програмою (Teams, Zoom, Skype, «Камера») або вимкнена шторкою/клавішею. Закрийте їх і спробуйте ще раз.",
    NotAllowedError: "Доступ до камери заборонено. Натисніть на значок замка в адресному рядку → Камера → Дозволити, і оновіть сторінку.",
    NotFoundError: "Камеру не знайдено. Перевірте, чи вона підключена.",
  };
  return tips[e.name] || `Камера: ${e.message}`;
}

async function toggleCamera() {
  if (running) {
    running = false;
    video.srcObject?.getTracks().forEach((t) => t.stop());
    video.srcObject = null;
    $("cam-btn").textContent = "Увімкнути камеру";
    $("video-hint").style.display = "flex";
    octx.clearRect(0, 0, overlay.width, overlay.height);
    return;
  }
  try {
    $("cam-btn").disabled = true;
    if (!videoLandmarker) { setStatus("Завантаження MediaPipe…"); videoLandmarker = await createLandmarker("VIDEO"); }
    setStatus("Вмикаю камеру…");
    const stream = await openCamera($("cam-select").value || undefined);
    video.srcObject = stream;
    await video.play();
    await fillCameraList(stream);
    setTimeout(() => {
      if (running && (!video.videoWidth || video.readyState < 2)) {
        setStatus("Камера увімкнена, але не передає зображення. Оберіть іншу камеру у списку поруч із кнопкою.", true);
      }
    }, 3000);
    $("video-hint").style.display = "none";
    $("cam-btn").textContent = "Вимкнути камеру";
    running = true;
    setStatus(statusText);
    loop();
  } catch (e) {
    setStatus(cameraError(e), true);
  } finally { $("cam-btn").disabled = false; }
}

// ---------- фото ----------
async function handlePhoto(file) {
  if (!file) return;
  const img = new Image();
  img.src = URL.createObjectURL(file);
  await img.decode();
  const cv = $("photo-canvas"), ctx = cv.getContext("2d");
  cv.width = img.naturalWidth; cv.height = img.naturalHeight;
  ctx.drawImage(img, 0, 0);
  $("photo-msg").textContent = "Аналіз…";
  if (!imageLandmarker) imageLandmarker = await createLandmarker("IMAGE");
  const res = imageLandmarker.detect(img);
  if (!res.landmarks || !res.landmarks.length) {
    $("photo-letter").textContent = "·"; $("photo-letter").classList.add("dim"); $("photo-top").innerHTML = "";
    $("photo-msg").textContent = "Кисть не знайдено. Спробуйте інше фото (кисть цілком у кадрі, добре освітлення).";
    return;
  }
  drawHand(ctx, res.landmarks[0], cv.width, cv.height);
  try {
    const r = await predict(res.landmarks[0], handOf(res));
    classes = r.classes;
    const top = topK(r.proba, 5);
    $("photo-letter").textContent = top[0][0]; $("photo-letter").classList.remove("dim");
    $("photo-msg").textContent = `впевненість: ${(top[0][1] * 100).toFixed(0)}%  ·  рука: ${handOf(res) === "Left" ? "ліва" : "права"} (за MediaPipe)`;
    renderTop($("photo-top"), top);
  } catch (e) { $("photo-msg").textContent = e.message; }
}

// ---------- про модель ----------
let statusText = "";
async function loadInfo() {
  const info = await (await fetch("/api/info")).json();
  classes = info.classes;
  hasMotion = !!info.has_motion;
  if (!info.hand_model) setStatus("Немає моделі MediaPipe: python download_model.py", true);
  else if (info.model_error) setStatus(info.model_error, true);
  else if (!info.model) setStatus("Модель не навчена: запустіть 3_train.bat", true);
  else { statusText = `Модель: ${info.model} · ${info.classes.length} літер`; setStatus(statusText); }

  $("model-info").textContent = info.model ? `Класифікатор: ${info.model}` : "Модель ще не навчена";
  $("classes").textContent = info.classes.join(" ");
  loadAlphabet(info.classes);
  const res = info.results;
  if (res) {
    const rows = Object.entries(res.results).map(([name, m]) => {
      const f = (v) => (v === undefined ? "—" : v.toFixed(3));
      const best = name === res.best ? " ★" : "";
      return `<tr><td>${name}${best}</td><td>${f(m.random_acc)}</td><td>${f(m.random_f1)}</td>` +
             `<td>${m.latency_ms.toFixed(2)}</td></tr>`;
    }).join("");
    $("metrics").innerHTML = `<tr><th>Модель</th><th>Accuracy</th><th>Macro-F1</th><th>мс/кадр</th></tr>${rows}`;
    $("model-info").textContent += ` · навчено на ${res.n_samples} зразках · оцінка: ${res.eval || "тестова вибірка"}`;
  }
  const img = (id, has, src) => {
    $(id).style.display = has ? "" : "none";
    if (has) $(id).querySelector("img").src = `${src}?t=${Date.now()}`;
  };
  img("img-cmp", info.has_comparison, "/reports/model_comparison.png");
  img("img-cm", info.has_confusion, "/reports/confusion_matrix.png");
}

// ---------- події ----------
document.querySelectorAll(".tab").forEach((b) => b.addEventListener("click", () => {
  document.querySelectorAll(".tab, .panel").forEach((e) => e.classList.remove("active"));
  b.classList.add("active");
  $(`tab-${b.dataset.tab}`).classList.add("active");
}));
$("cam-btn").addEventListener("click", toggleCamera);
$("cam-select").addEventListener("change", (e) => switchCamera(e.target.value));
$("btn-space").addEventListener("click", () => { typer.text += " "; renderTyped(); });
$("btn-back").addEventListener("click", () => { typer.text = typer.text.slice(0, -1); renderTyped(); });
$("btn-clear").addEventListener("click", () => { typer.text = ""; renderTyped(); });
for (const k of ["thr", "smooth", "hold"]) {
  $(k).addEventListener("input", (e) => {
    settings[k] = Number(e.target.value);
    $(`${k}-v`).textContent = k === "thr" ? settings[k].toFixed(2) : settings[k];
  });
}
$("file").addEventListener("change", (e) => handlePhoto(e.target.files[0]));
const drop = $("drop");
drop.addEventListener("dragover", (e) => { e.preventDefault(); drop.classList.add("over"); });
drop.addEventListener("dragleave", () => drop.classList.remove("over"));
drop.addEventListener("drop", (e) => { e.preventDefault(); drop.classList.remove("over"); handlePhoto(e.dataTransfer.files[0]); });

loadInfo().catch((e) => setStatus(`Сервер недоступний: ${e.message}`, true));
