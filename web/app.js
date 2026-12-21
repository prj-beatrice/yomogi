import models, {defaultVersion} from "./models.js";

const input = document.querySelector("#input");
const model = document.querySelector("#model");
const status = document.querySelector("#status");
const output = document.querySelector("section");
const segments = document.querySelector("#segments");
const reading = document.querySelector("#reading");
const maxChars = 500;
const graphemes = new Intl.Segmenter("ja");

function hiragana(text) {
  return text.replace(/[ァ-ヶヽヾ]/g, c => String.fromCharCode(c.charCodeAt(0) - 0x60));
}

function appendRuby(parent, surface, kana) {
  if (!surface) return;
  const text = hiragana(surface);
  if (!kana || kana === text || kana === "、") {
    parent.append(surface);
    return;
  }

  // Trim matching kana on both sides, unless this would leave an empty base or reading.
  const limit = Math.min(text.length, kana.length);
  let left = 0, right = 0;
  while (left < limit && text[left] === kana[left]) ++left;
  while (left + right < limit && text.at(-1 - right) === kana.at(-1 - right)) ++right;
  if (left + right === limit) left = right = 0;

  const ruby = document.createElement("ruby");
  const rt = document.createElement("rt");
  rt.textContent = kana.slice(left, kana.length - right);
  ruby.append(surface.slice(left, surface.length - right), rt);
  if (left) parent.append(surface.slice(0, left));
  parent.append(ruby);
  if (right) parent.append(surface.slice(-right));
}

function appendReading(parent, surface, {reading, pronunciation}) {
  const kana = hiragana(reading);
  const pron = pronunciation ?? reading;

  // Give は→わ and へ→え their own ruby, even in 実は or たとへば.
  let start = 0, offset = 0;
  for (const {index: i} of surface.matchAll(/[はへ]/g)) {
    const letter = surface[i];
    const sound = letter === "は" ? "わ" : "え";
    const target = kana.includes(letter) ? letter : sound;
    const j = i === surface.length - 1 ? kana.length - 1 : kana.indexOf(target, offset + i - start);
    if (kana[j] !== target || hiragana(pron.charAt(j)) !== sound) continue;
    if ((i === start) !== (j === offset)) continue;

    appendRuby(parent, surface.slice(start, i), kana.slice(offset, j));
    appendRuby(parent, letter, sound);
    start = i + 1;
    offset = j + 1;
  }
  appendRuby(parent, surface.slice(start), kana.slice(offset));
}

function render(result) {
  // Model offsets count code points. Join segments that split a single glyph.
  const chars = [], ends = new Set();
  for (const {segment} of graphemes.segment(result.normalized)) {
    // Emoji keycaps need an ASCII base even after the model's fullwidth normalization.
    const keycap = /^[＃＊０-９]\uFE0F?\u20E3$/u.test(segment);
    chars.push(...(keycap ? segment.normalize("NFKC") : segment));
    ends.add(chars.length);
  }

  const fragment = document.createDocumentFragment();
  let start = 0, pending = "";
  for (const s of result.segments) {
    if (!ends.has(s.end)) {
      pending += s.reading;
      continue;
    }
    const surface = chars.slice(start, s.end).join("");
    if (start === s.start) appendReading(fragment, surface, s);
    else appendRuby(fragment, surface, hiragana(pending + s.reading));
    start = s.end;
    pending = "";
  }
  segments.replaceChildren(fragment);
  reading.textContent = result.reading;
  output.hidden = false;
}

let worker;
function start() {
  worker?.terminate();
  input.oninput = null;
  output.hidden = true;
  status.textContent = `モデルを読み込み中… (約${models[model.value].mb} MB)`;
  worker = new Worker("./worker.js", {type: "module"});

  // Keep the previous result visible and send only the newest pending edit.
  let running = null;
  let displayed = null;
  function update() {
    const text = input.value;
    // Each code point takes at most two UTF-16 units. Bound work on large pastes.
    const tooLong = text.length > 2 * maxChars || Array.from(text).length > maxChars;
    status.textContent = tooLong ? `${maxChars}文字以内で入力してください。` : "";
    if (tooLong || !text.trim()) {
      output.hidden = true;
      displayed = null;
    } else if (text !== displayed && running === null) {
      running = text;
      worker.postMessage({text});
    }
  }

  function failed() {
    worker.terminate();
    input.oninput = null;
    output.hidden = true;
    status.textContent = "推論を開始できませんでした。ブラウザの対応状況と通信を確認してください。";
  }
  worker.onerror = failed;
  worker.onmessage = ({data}) => {
    if (data.error === "init") return failed();
    if (data.ready) {
      input.oninput = update;
      update();
      return;
    }
    const text = running;
    running = null;
    if (text !== input.value) {
      update();
    } else if (data.error) {
      displayed = null;
      output.hidden = true;
      status.textContent = "この文章の読みを推定できませんでした。";
    } else {
      displayed = text;
      render(data.result);
    }
  };
  worker.postMessage({version: model.value});
}

for (const version of Object.keys(models)) model.add(new Option(version, version));
model.value = defaultVersion;
model.onchange = start;
start();
