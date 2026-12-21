import createYomogi from "./yomogi.mjs";
import models from "./models.js";

async function loadModel(version) {
  const {size, hash} = models[version];
  const response = await fetch(`./${version}/model.bin`);
  if (!response.ok) throw new Error(`HTTP ${response.status}`);
  const stream = response.body.pipeThrough(new DecompressionStream("gzip"));
  const bytes = await new Response(stream).arrayBuffer();
  if (bytes.byteLength !== size) throw new Error("Invalid model size");
  const digest = await crypto.subtle.digest("SHA-256", bytes);
  const hex = Array.from(new Uint8Array(digest), b => b.toString(16).padStart(2, "0")).join("");
  if (hex !== hash) throw new Error("Invalid model checksum");
  return new Uint8Array(bytes);
}

let engine;
self.onmessage = async ({data}) => {
  try {
    if (data.version) {
      const [runtime, model] = await Promise.all([createYomogi(), loadModel(data.version)]);
      runtime.load(model);
      engine = runtime;
      self.postMessage({ready: true});
    } else {
      self.postMessage({result: engine.analyze(data.text)});
    }
  } catch (error) {
    console.error(error);
    self.postMessage({error: data.version ? "init" : "read"});
  }
};
