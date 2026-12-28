// Flow bar behaviour. Python (app.py) runs the pipeline and sends {id, stage, result, error, hint};
// this file owns the microphone, the keys, playback and everything that moves.

// ---- State (pure, tested in tests/flowbar.test.mjs) ----
export const INITIAL = { mode: "idle", stage: "", question: "", result: null, error: null, hint: "", tone: "none" };

const FROM = {
  type: ["idle", "result", "error"],
  ask: ["idle", "typing", "result", "error", "transcribing"],
  stage: ["thinking", "transcribing"],
  result: ["thinking", "transcribing"],
  error: ["thinking", "idle", "typing", "listening", "transcribing"],
  cancel: ["typing", "thinking", "listening", "transcribing", "result", "error", "speaking"],
  listen: ["idle", "typing", "result", "error", "speaking"],
  stop: ["listening"],
  too_short: ["listening", "transcribing", "thinking"], // later modes: the server heard nothing in the recording
  speak: ["result"],
  speak_end: ["speaking"],
};

/** Unknown or out-of-place events return the same object, so the caller can skip a render. */
export function reduce(s, e) {
  if (e.type === "hint") return s.hint === e.text ? s : { ...s, hint: e.text };
  if (!FROM[e.type]?.includes(s.mode)) return s;
  switch (e.type) {
    case "type": return { ...s, mode: "typing", hint: "" };
    case "ask": return { ...s, mode: "thinking", stage: "Understanding the question", question: e.question, result: null, error: null, hint: "" };
    case "stage": return s.mode === "thinking" && s.stage === e.label ? s : { ...s, mode: "thinking", stage: e.label };
    case "result": return { ...s, mode: "result", stage: "", question: e.result.question, result: e.result, error: null, tone: "ok" };
    case "error": return { ...s, mode: "error", stage: "", result: null, error: e.error, tone: "warning" };
    case "cancel":
      if (s.mode === "speaking") return { ...s, mode: "result" };
      if (s.mode === "typing" && s.result) return { ...s, mode: "result" };
      if (s.mode === "typing" && s.error) return { ...s, mode: "error" };
      return { ...s, mode: "idle", stage: "", result: null, error: null };
    case "listen": return { ...s, mode: "listening", stage: "Listening", question: "", result: null, error: null, hint: "" };
    case "stop": return { ...s, mode: "transcribing", stage: "Transcribing" };
    case "too_short": return { ...s, mode: "idle", stage: "", hint: e.text ?? "Didn't catch that" };
    case "speak": return { ...s, mode: "speaking" };
    case "speak_end": return { ...s, mode: "result" };
  }
}

/** Short first sentence becomes the serif headline, the rest is body text. */
export function splitAnswer(text) {
  const m = text.trim().match(/^([^\n]{20,90}?[.!?।])\s+(?=\D)(.+)$/s);
  return m ? [m[1], m[2]] : ["", text.trim()];
}

/** Frequency bins (0..255) -> 21 symmetric levels, low frequencies in the middle. */
export function levelsFrom(bins, sampleRate, fftSize) {
  const hz = sampleRate / fftSize, side = [];
  for (let b = 0; b < 11; b++) {
    const edge = (n) => 90 * (5000 / 90) ** (n / 11);
    const lo = Math.floor(edge(b) / hz), hi = Math.max(lo + 1, Math.ceil(edge(b + 1) / hz));
    let sum = 0;
    for (let i = lo; i < hi; i++) sum += bins[i] ?? 0;
    side.push(Math.min(1, Math.max(0, (sum / (hi - lo) / 255 - 0.18) / 0.62)));
  }
  return Array.from({ length: 21 }, (_, i) => side[Math.abs(i - 10)]);
}

// ---- Helpers ----
const BUSY = ["thinking", "transcribing", "listening", "speaking"];
const HINT_MS = 2400;
const MIN_SPEECH_MS = 500;
const HOLD_MS = 250; // on our own buttons a tap clicks and a hold talks
const MAX_AUDIO = 10 * 1024 * 1024; // app.py enforces the same cap
const STARTERS = ["What is this document about?", "What are the most important numbers?", "Who is this written for?"];

function h(tag, attrs = {}, ...children) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k.startsWith("on")) el.addEventListener(k.slice(2), v);
    else if (v !== false && v != null) el.setAttribute(k, v === true ? "" : v);
  }
  el.append(...children.filter((c) => c != null && c !== false)); // strings become text nodes, never HTML
  return el;
}

const toBase64 = (blob) => new Promise((ok, fail) => {
  const r = new FileReader();
  r.onload = () => ok(r.result.slice(r.result.indexOf(",") + 1));
  r.onerror = () => fail(r.error);
  r.readAsDataURL(blob);
});

const readVoicePref = () => { try { return localStorage.getItem("flowbar.voice") !== "off"; } catch { return true; } };
const saveVoicePref = (on) => { try { localStorage.setItem("flowbar.voice", on ? "on" : "off"); } catch { /* private mode */ } };

const ERRORS = {
  mic: { title: "The microphone is blocked", detail: "Allow the microphone for this site in your browser's address bar, then try again." },
  recorder: { title: "Voice input is off", detail: "This browser couldn't start a recording. Try the latest Chrome, Edge, Firefox or Safari." },
  audio: { title: "I couldn't use that recording", detail: "It may have been too long. Try a shorter question." },
};

// ---- Component ----
function create(root) {
  const $ = (s) => root.querySelector(s);
  const hero = $(".hero"), overlay = $(".overlay"), bar = $(".bar"), card = $(".card"), stageEl = $(".stage");
  const input = $(".type input"), pill = $(".pill"), neu = $(".neu"), stopBtn = $(".stop"), live = $(".live");
  const off = new AbortController();
  const on = (el, type, fn, opts) => el.addEventListener(type, fn, { signal: off.signal, ...opts });
  const calm = matchMedia("(prefers-reduced-motion: reduce)");

  let state = INITIAL, send = () => {}, data = {};
  let askId = null; // the one question whose updates we still accept
  let voiceOn = readVoicePref(), keysHint = false, hintTimer = 0, said = "";
  let levels = Array(21).fill(0), raf = 0, analyser = null, bins = null;
  let rec = null; // live recording {stream, ctx, recorder, chunks, startedAt}
  let recToken = 0; // bumped to drop a microphone that arrives after we gave up on it
  let player = null; // {stop()} while speaking
  let shown = null; // the result or error object now drawn in the card
  let spoken = null, noted = null; // result ids already read aloud, and whose voice notice was announced
  let spaceHeld = false, holdTimer = 0, lastInput = "keyboard";

  const icon = (name) => $(`template[data-icon="${name}"]`).content.cloneNode(true);
  $(".lines").append(icon("lines"));
  $(".mic").append(icon("mic"));
  $(".send").append(icon("up"));
  $(".cancel").append(icon("x"));
  stopBtn.append(icon("stop"));
  const bars = Array.from({ length: 21 }, (_, i) => {
    const el = document.createElement("i");
    el.style.animationDelay = `${-700 + Math.abs(i - 10) * 80}ms`;
    return el;
  });
  $(".bars").append(...bars);

  function dispatch(event) {
    const next = reduce(state, event);
    if (next === state) return false;
    const prev = state, focused = root.activeElement;
    state = next;
    if (event.type === "hint" || event.type === "too_short") {
      clearTimeout(hintTimer);
      if (state.hint) hintTimer = setTimeout(() => dispatch({ type: "hint", text: "" }), HINT_MS);
    }
    render();
    if (focused && (!focused.isConnected || focused.hidden || focused.closest(".view:not(.active)") || (card.contains(focused) && !shown))) refocus();
    announce(prev);
    return true;
  }

  /** The focused control just went away: move to the one that took its place, so keyboard users aren't sent to the top. */
  function refocus() {
    const next = state.mode === "typing" ? input : !BUSY.includes(state.mode) ? pill : stopBtn.hidden ? $(".cancel") : stopBtn;
    next.focus({ preventScroll: true });
  }

  // ---- Drawing ----
  function render() {
    const { mode } = state;
    place();
    const view = mode === "typing" ? ".type" : BUSY.includes(mode) ? ".voice" : ".idle";
    for (const v of root.querySelectorAll(".view")) v.classList.toggle("active", v.matches(view));
    overlay.dataset.bars = mode === "thinking" || mode === "transcribing" ? "shimmer" : mode === "listening" || mode === "speaking" ? "live" : "off";
    overlay.toggleAttribute("data-recording", mode === "listening");
    $(".dot").dataset.tone = state.tone;

    stopBtn.hidden = mode !== "listening" && mode !== "speaking";
    const stopLabel = mode === "speaking" ? "Stop speaking" : "Stop and send";
    stopBtn.setAttribute("aria-label", stopLabel);
    stopBtn.title = stopLabel;

    drawHero(mode);
    drawStage();
    drawCard();
    if (overlay.dataset.bars === "live") { if (!raf) raf = requestAnimationFrame(tick); } else stopTick();
    fit();
  }

  function fit() { bar.style.width = `${Math.ceil($(".view.active").getBoundingClientRect().width)}px`; }

  function drawHero(mode) {
    hero.dataset.mode = mode;
    const [label, name] = mode === "listening" ? ["Send", "up"]
      : mode === "speaking" ? ["Stop", "stop"]
      : mode === "thinking" || mode === "transcribing" ? ["Cancel", "x"]
      : ["Talk", "mic"];
    if ($(".neu-label").textContent !== label) {
      $(".neu-label").textContent = label;
      $(".neu-icon").replaceChildren(icon(name));
    }
    $(".neu-hint").textContent = mode === "listening" ? "I'm listening. Press again to send."
      : mode === "speaking" ? "Reading the answer aloud"
      : mode === "thinking" || mode === "transcribing" ? "Working on your answer"
      : matchMedia("(hover: hover)").matches ? "Press the button, or hold Space anywhere" : "Press the button and ask out loud";
  }

  function drawStage() {
    const { mode, stage, hint } = state;
    const text = (mode !== "speaking" && BUSY.includes(mode) && stage) || hint;
    if (text) stageEl.textContent = text;
    else if (keysHint && ["idle", "result", "error"].includes(mode))
      stageEl.replaceChildren("Hold ", h("kbd", {}, "Space"), " to ask · ", h("kbd", {}, "/"), " to type");
    else { stageEl.hidden = true; return; }
    stageEl.hidden = false;
  }

  function drawCard() {
    const { mode, result, error } = state;
    const content = ["result", "typing", "speaking"].includes(mode) && result ? result
      : ["error", "typing"].includes(mode) && error ? error : null;
    if (content !== shown) {
      const wasOpen = shown !== null;
      shown = content;
      if (!content) return closeCard();
      card.replaceChildren(...(content === result ? resultCard(result) : errorCard(error)));
      card.hidden = false;
      card.classList.remove("leave");
      card.classList.toggle("enter", !wasOpen);
    }
    if (content && content === result) drawVoice();
  }

  function closeCard() {
    const empty = () => { if (!shown) { card.hidden = true; card.classList.remove("leave"); card.replaceChildren(); } };
    card.classList.remove("enter");
    if (calm.matches || card.hidden) return empty();
    card.classList.add("leave");
    card.addEventListener("animationend", empty, { once: true });
  }

  const cardTop = (question) => h("div", { class: "top" },
    h("p", { class: "asked", title: question || null }, question ? `“${question}”` : "Ask your documents"),
    h("button", { type: "button", class: "icon-btn", "aria-label": "Close answer", title: "Close (Esc)", onclick: closeByUser }, icon("x")));

  function resultCard(r) {
    const [headline, rest] = splitAnswer(r.answer);
    const copy = h("button", { type: "button", class: "btn", onclick: async () => {
      let ok = true;
      try { await navigator.clipboard.writeText(r.answer); } catch { ok = false; }
      copy.lastChild.textContent = ok ? "Copied" : "Couldn't copy";
      say(ok ? "Answer copied" : "Couldn't copy. Select the text instead.");
      setTimeout(() => { copy.lastChild.textContent = "Copy answer"; }, HINT_MS);
    } }, icon("copy"), "Copy answer");
    return [
      h("div", { class: "notice", hidden: true }, icon("alert"), h("span")),
      cardTop(r.question),
      h("div", { class: "body", tabindex: "0", role: "group", "aria-labelledby": "card-title" },
        headline ? h("h2", { id: "card-title", lang: r.lang }, headline) : h("h2", { id: "card-title", class: "sr" }, "Answer"),
        h("p", { lang: r.lang }, rest),
        h("div", { class: "actions" }, h("button", { type: "button", class: "btn primary listen", onclick: () => {
          if (state.mode === "speaking") return stopSpeaking();
          if (voiceStatus() === "pending") return;
          dispatch({ type: "hint", text: "" });
          if (state.mode === "typing") dispatch({ type: "cancel" });
          speak(shown);
        } }), copy)),
      h("div", { class: "foot" },
        h("span", { class: "source", title: r.source }, r.source),
        h("button", { type: "button", class: "toggle voice-toggle", onclick: toggleVoice })),
    ];
  }

  const voiceStatus = () => (data.id === shown?.id && data.result?.voice) || shown?.voice;

  /** The parts of the answer card that change while it stays open. */
  function drawVoice() {
    const speaking = state.mode === "speaking", pending = voiceStatus() === "pending";
    const listen = card.querySelector(".listen"), toggle = card.querySelector(".voice-toggle"), notice = card.querySelector(".notice");
    listen.replaceChildren(icon(speaking ? "stop" : "play"), speaking ? "Stop speaking" : pending ? "Preparing the voice…" : "Play answer");
    listen.setAttribute("aria-disabled", String(pending && !speaking));
    toggle.replaceChildren(icon(voiceOn ? "sound" : "muted"), voiceOn ? "Voice on" : "Voice off");
    const note = data.id === shown.id ? data.result?.note : "";
    notice.hidden = !note;
    notice.lastChild.textContent = note || "";
    if (note && noted !== shown.id) { noted = shown.id; say(note); }
  }

  function errorCard(e) {
    const typeBtn = h("button", { type: "button", class: `btn${e.retry ? "" : " primary"}`, onclick: openTyping }, "Type a question");
    return [
      cardTop(state.question),
      h("div", { class: "body", tabindex: "0", role: "group", "aria-labelledby": "card-title" },
        h("div", { class: "mark" }, icon("alert")),
        h("h2", { id: "card-title", class: "small" }, e.title),
        h("p", {}, e.detail),
        h("p", {}, h("strong", {}, "Still works: "), e.works || "You can type instead: press / or click the bar."),
        h("div", { class: "actions" },
          e.retry && h("button", { type: "button", class: "btn primary", onclick: () => ask(state.question) }, "Try again"), !data.limit && typeBtn)),
    ];
  }

  function say(...parts) {
    live.textContent = "";
    requestAnimationFrame(() => { live.replaceChildren(...parts); });
  }

  function announce(prev) {
    const { mode, hint } = state;
    let text = "";
    if (hint && hint !== prev.hint) text = hint;
    else if (mode === "typing" && prev.mode !== "typing") text = "Type a question and press Enter.";
    else if (mode === "thinking" || mode === "transcribing") text = state.stage;
    else if (mode === "result" && prev.mode === "thinking") {
      const { answer, lang } = state.result;
      say("Answer ready. ", h("span", { lang }, splitAnswer(answer)[0] || answer)); // lang picks the right screen reader voice
      said = "";
      return;
    }
    else if (mode === "error" && prev.mode !== "typing") text = state.error.title;
    else if (mode === "listening") text = "Listening. Release Space or press stop to send.";
    else if (mode === "idle" && prev.mode !== "idle") text = "Closed";
    if (text && text !== said) say(text);
    if (text || mode === "idle") said = mode === "idle" ? "" : text;
  }

  // ---- Bars ----
  function tick(t) {
    raf = requestAnimationFrame(tick);
    let target = Array(21).fill(0);
    if (analyser) {
      analyser.getByteFrequencyData(bins);
      target = levelsFrom(bins, analyser.context.sampleRate, analyser.fftSize);
      // A low wave under the voice, so the bar looks alive in a pause; speech rises well above it.
      if (state.mode === "listening") target = target.map((v, i) => Math.max(v, 0.1 + 0.08 * Math.sin(t / 220 - Math.abs(i - 10) * 0.7)));
    } else if (player?.fake) { // the browser's own voice can't be measured
      target = levels.map((_, i) => (0.35 + 0.3 * Math.sin(t / 130 + i * 0.9)) * (1 - Math.abs(i - 10) / 16));
    }
    levels = levels.map((p, i) => p + (target[i] - p) * (target[i] > p ? 0.55 : 0.18));
    const avg = levels.reduce((a, b) => a + b, 0) / 21;
    // Runs under reduced motion too: small, and it is the only proof that the microphone hears you.
    bars.forEach((el, i) => { el.style.transform = `scaleY(${0.12 + 0.88 * levels[i]})`; });
    hero.style.setProperty("--level", Math.min(1, avg * 2.2).toFixed(3));
  }

  function stopTick() {
    cancelAnimationFrame(raf);
    raf = 0;
    levels.fill(0);
    for (const el of bars) el.style.transform = "";
    hero.style.removeProperty("--level");
  }

  function listenTo(ctx, node) {
    analyser = ctx.createAnalyser();
    analyser.fftSize = 1024;
    analyser.smoothingTimeConstant = 0.6;
    bins = new Uint8Array(analyser.frequencyBinCount);
    node.connect(analyser);
    return analyser;
  }

  // ---- Listening ----
  /** With no questions left, say so before anyone talks or types for nothing. app.py enforces the limit. */
  function limitReached() {
    if (!data.limit) return false;
    if (state.mode === "result" || state.mode === "error") dispatch({ type: "cancel" });
    state = { ...state, question: "" }; // the last question was answered, so don't quote it here
    dispatch({ type: "error", error: { ...data.limit } });
    return true;
  }

  async function startListening() {
    stopSpeaking();
    if (limitReached()) return;
    if (!dispatch({ type: "listen" })) return;
    askId = null;
    input.value = "";
    const token = ++recToken;
    let stream;
    try {
      stream = await navigator.mediaDevices.getUserMedia({ audio: { echoCancellation: true, noiseSuppression: true } });
    } catch {
      if (token === recToken) dispatch({ type: "error", error: { ...ERRORS.mic } });
      return;
    }
    if (token !== recToken) { stream.getTracks().forEach((t) => t.stop()); return; }
    let ctx;
    try {
      ctx = new AudioContext();
      listenTo(ctx, ctx.createMediaStreamSource(stream));
      const mimeType = ["audio/webm;codecs=opus", "audio/webm", "audio/ogg;codecs=opus", "audio/mp4"].find((m) => MediaRecorder.isTypeSupported(m));
      const recorder = new MediaRecorder(stream, mimeType ? { mimeType } : {});
      const chunks = [];
      recorder.ondataavailable = (e) => { if (e.data.size) chunks.push(e.data); };
      recorder.start(250);
      rec = { stream, ctx, recorder, chunks, startedAt: performance.now() };
    } catch {
      stream.getTracks().forEach((t) => t.stop());
      ctx?.close();
      analyser = null;
      dispatch({ type: "error", error: { ...ERRORS.recorder } });
    }
  }

  /** Lets go of the microphone. Resolves with the recording once the last chunk is in. */
  function releaseMic() {
    recToken++;
    const r = rec;
    rec = null;
    analyser = null;
    if (!r) return Promise.resolve(null);
    return new Promise((done) => {
      r.recorder.onstop = () => done(new Blob(r.chunks, { type: r.recorder.mimeType }));
      if (r.recorder.state === "inactive") r.recorder.onstop(); else r.recorder.stop();
      r.stream.getTracks().forEach((t) => t.stop());
      r.ctx.close();
    });
  }

  async function stopListening() {
    if (state.mode !== "listening") return;
    if (!rec) { releaseMic(); dispatch({ type: "too_short", text: "The microphone wasn't ready. Try again" }); return; }
    const tooShort = performance.now() - rec.startedAt < MIN_SPEECH_MS;
    const recording = releaseMic();
    if (tooShort) { dispatch({ type: "too_short" }); return; }
    dispatch({ type: "stop" });
    const id = askId = crypto.randomUUID();
    let audio, blob;
    try { blob = await recording; audio = blob.size <= MAX_AUDIO && await toBase64(blob); } catch { audio = null; }
    if (askId !== id) return; // cancelled while the recording was being packed
    if (!audio) { dispatch({ type: "error", error: { ...ERRORS.audio } }); return; }
    send("ask", { id, audio, mime: blob.type, voice: voiceOn });
  }

  // ---- Asking ----
  function ask(text) {
    const question = text.trim().slice(0, 500);
    if (!question) return;
    stopSpeaking();
    if (!dispatch({ type: "ask", question })) return;
    askId = crypto.randomUUID();
    send("ask", { id: askId, question, voice: voiceOn });
  }

  function openTyping() {
    stopSpeaking();
    if (limitReached()) return;
    dispatch({ type: "type" });
    input.focus();
  }

  function cancel() {
    const { mode } = state;
    if (mode === "speaking") return stopSpeaking();
    if (mode === "listening") releaseMic();
    if (mode === "typing") input.value = "";
    if (mode === "thinking" || mode === "transcribing") { askId = null; send("cancel", true); }
    dispatch({ type: "cancel" });
  }

  function closeByUser() {
    stopSpeaking();
    if (state.mode === "typing") cancel(); // typing over a card: leave typing first, then close the card
    dispatch({ type: "cancel" });
    pill.focus();
  }

  // ---- Speaking ----
  function toggleVoice() {
    voiceOn = !voiceOn;
    saveVoicePref(voiceOn);
    if (!voiceOn) stopSpeaking();
    if (shown && shown === state.result) drawVoice(); // not while the card is fading out
    say(voiceOn ? "Voice on" : "Voice off");
  }

  function stopSpeaking() { player?.stop(); }

  function speak(r) {
    if (state.mode !== "result") return;
    spoken = r.id;
    if (data.id === r.id && data.result?.audio) playAudio(data.result.audio, r);
    else playBrowserVoice(r);
  }

  function playAudio(b64, r) {
    const url = URL.createObjectURL(new Blob([Uint8Array.from(atob(b64), (c) => c.charCodeAt(0))], { type: "audio/wav" }));
    const audio = new Audio(url), ctx = new AudioContext();
    listenTo(ctx, ctx.createMediaElementSource(audio)).connect(ctx.destination);
    const me = player = { stop() {
      if (player !== me) return;
      player = null;
      analyser = null;
      audio.onended = audio.onerror = null;
      audio.pause();
      URL.revokeObjectURL(url);
      ctx.close();
      dispatch({ type: "speak_end" });
    } };
    audio.onended = () => me.stop();
    audio.onerror = () => { me.stop(); playBrowserVoice(r); };
    dispatch({ type: "speak" });
    ctx.resume();
    audio.play().catch(() => {
      if (player !== me) return;
      me.stop();
      dispatch({ type: "hint", text: "Press Play answer to hear it" });
    });
  }

  function playBrowserVoice(r) {
    const synth = window.speechSynthesis;
    const pick = () => {
      const voices = synth.getVoices(), code = r.lang.slice(0, 2);
      return voices.find((v) => v.lang.replace("_", "-") === r.lang) || voices.find((v) => v.lang.startsWith(code));
    };
    const noVoice = () => dispatch({ type: "hint", text: `No ${r.language} voice here. Try Microsoft Edge` });
    if (!synth) return noVoice();
    let timer = 0;
    const me = player = { fake: true, stop() {
      if (player !== me) return;
      player = null;
      clearTimeout(timer);
      synth.cancel();
      dispatch({ type: "speak_end" });
    } };
    const start = () => {
      if (player !== me) return;
      const voice = pick();
      if (!voice) { me.stop(); noVoice(); return; }
      const u = new SpeechSynthesisUtterance(r.answer);
      u.lang = r.lang;
      u.voice = voice;
      u.rate = 1.02;
      u.onend = u.onerror = () => me.stop();
      synth.cancel();
      synth.speak(u);
      timer = setTimeout(() => me.stop(), 4000 + 450 * r.answer.split(/\s+/).length); // some engines never fire "end"
    };
    dispatch({ type: "speak" });
    if (pick()) start(); else setTimeout(start, 1000); // voices load late on a fresh page
  }

  // ---- Mouse ----
  on(pill, "click", openTyping);
  on(pill, "pointerenter", () => { keysHint = matchMedia("(hover: hover)").matches; drawStage(); });
  on(pill, "pointerleave", () => { keysHint = false; drawStage(); });
  on(pill, "focus", () => { keysHint = pill.matches(":focus-visible") && lastInput === "keyboard"; drawStage(); });
  on(pill, "blur", () => { keysHint = false; drawStage(); });
  on($(".type"), "submit", (e) => {
    e.preventDefault();
    const text = input.value;
    if (!text.trim()) return;
    input.value = "";
    ask(text);
  });
  on(input, "blur", (e) => {
    if (state.mode === "typing" && !input.value && !bar.contains(e.relatedTarget)) dispatch({ type: "cancel" });
  });
  on($(".mic"), "pointerdown", (e) => e.preventDefault()); // keeps the input focused; Safari would blur it and hide this button before the click
  on($(".mic"), "click", startListening);
  on($(".cancel"), "click", cancel);
  // The second half of a double click must not undo the first.
  on(stopBtn, "click", (e) => e.detail < 2 && (state.mode === "speaking" ? stopSpeaking() : stopListening()));
  on(neu, "click", (e) => {
    if (e.detail > 1) return;
    if (state.mode === "listening") stopListening();
    else if (BUSY.includes(state.mode)) cancel();
    else startListening();
  });

  // ---- Keyboard ----
  on(document, "pointerdown", () => { lastInput = "pointer"; }, { capture: true });
  const pageDialogOpen = () => document.querySelector('[role="dialog"], [role="alertdialog"]') !== null;
  const isField = (el) => el instanceof HTMLElement && (el.isContentEditable || el.matches("textarea, select, audio, video, input:not([type=radio], [type=checkbox], [type=button])"));

  on(document, "keydown", (e) => {
    if (e.key === "Tab" || e.key.startsWith("Arrow")) lastInput = "keyboard";
    if (e.ctrlKey || e.metaKey || e.altKey || e.isComposing || pageDialogOpen()) return;
    const target = e.composedPath()[0];
    if (e.key === "Escape") {
      if (state.mode === "idle") return;
      if (isField(target) && target !== input) return;
      const closing = state.mode === "result" || state.mode === "error";
      if (closing) closeByUser(); else cancel();
      e.preventDefault();
      return;
    }
    if (isField(target)) return;
    if (e.key === "/") {
      if (["idle", "result", "error"].includes(state.mode) || state.mode === "speaking") { e.preventDefault(); openTyping(); }
      return;
    }
    if (e.code !== "Space") return;
    if (spaceHeld) { e.preventDefault(); return; } // key repeat while held
    const control = target instanceof Element && target.closest("button, a, summary, [role=button], [role=radio], [tabindex]:not([tabindex='-1'])");
    const ours = control === pill || control === neu;
    // A control reached by keyboard keeps Space for itself; one that merely kept focus after a mouse click does not.
    if (control && !ours && lastInput === "keyboard") return;
    if (BUSY.includes(state.mode) && state.mode !== "speaking") return;
    e.preventDefault();
    spaceHeld = true;
    if (ours) holdTimer = setTimeout(() => { holdTimer = 0; startListening(); }, HOLD_MS);
    else startListening();
  });

  function endHold(tapped) {
    if (!spaceHeld) return;
    spaceHeld = false;
    if (!holdTimer) { stopListening(); return; }
    clearTimeout(holdTimer);
    holdTimer = 0;
    if (tapped) tapped.click();
  }
  on(document, "keyup", (e) => {
    if (e.code !== "Space" || !spaceHeld) return;
    e.preventDefault(); // Firefox clicks a focused button on keyup
    const target = e.composedPath()[0];
    endHold(target === pill || target === neu ? target : null);
  });
  on(window, "blur", () => endHold(null));

  // ---- Layout: stay centred over the main column, also while the sidebar opens and closes ----
  const place = () => {
    const r = hero.getBoundingClientRect();
    if (r.width) overlay.style.setProperty("--center", `${r.left + r.width / 2}px`);
  };
  const resize = new ResizeObserver(place);
  resize.observe(hero);
  // Past its max width the column only moves, so watch the area around it too.
  resize.observe(document.querySelector('[data-testid="stMain"]') ?? document.documentElement);
  document.fonts.ready.then(fit);

  // ---- Updates from Python ----
  let first = true;
  function update(component) {
    data = component.data ?? {};
    send = component.setTriggerValue;
    if (first) {
      first = false;
      if (data.stage) { askId = data.id; dispatch({ type: "ask", question: data.question || "" }); } // remounted mid-question
      render();
    }
    const starters = $(".starters");
    if (data.starters && !starters.childElementCount)
      starters.append(...STARTERS.map((q) => h("button", { type: "button", onclick: () => ask(q) }, q)));
    else if (!data.starters) {
      const focused = starters.contains(root.activeElement);
      starters.replaceChildren();
      if (focused) refocus();
    }
    place();

    if (!askId || data.id !== askId) return; // a late answer to an old or cancelled question
    if (data.hint) { askId = null; dispatch({ type: "too_short", text: data.hint }); return; }
    if (data.error) {
      askId = null;
      state = { ...state, question: data.question || state.question };
      dispatch({ type: "error", error: data.error });
      return;
    }
    if (data.stage) { dispatch({ type: "stage", label: data.stage }); return; }
    if (!data.result) return;
    if (!dispatch({ type: "result", result: { ...data.result, id: data.id, question: data.question } }) && shown?.id === data.id) drawVoice();
    if (voiceOn && ["audio", "browser"].includes(data.result.voice) && spoken !== data.id) {
      spoken = data.id; // one chance: never start talking later, out of nowhere
      speak(state.result);
    }
  }

  return { update, destroy() { off.abort(); resize.disconnect(); clearTimeout(hintTimer); clearTimeout(holdTimer); releaseMic(); stopSpeaking(); stopTick(); } };
}

const instances = new WeakMap();
export default function (component) {
  const root = component.parentElement;
  if (!instances.has(root)) instances.set(root, create(root));
  instances.get(root).update(component);
  return () => { instances.get(root)?.destroy(); instances.delete(root); };
}
