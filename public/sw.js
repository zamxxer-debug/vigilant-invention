const CACHE_NAME = "reptile-lens-v1";
const APP_BASE = new URL("./", self.registration.scope);
const APP_SHELL = [
  new URL("manifest.webmanifest", APP_BASE),
  new URL("icons/icon-192.png", APP_BASE),
  new URL("icons/icon-512.png", APP_BASE),
  new URL("icons/apple-touch-icon.png", APP_BASE),
  new URL("models/mobilenet_reptiles.onnx", APP_BASE),
  new URL("models/mobilenet_reptiles.onnx.data", APP_BASE),
];

async function fetchAndCache(cache, url) {
  const request = String(url);
  const response = await fetch(request);
  if (!response.ok) {
    throw new Error(`Could not cache offline resource: ${request}`);
  }
  await cache.put(request, response.clone());
  return response;
}

self.addEventListener("install", (event) => {
  event.waitUntil(
    (async () => {
      const cache = await caches.open(CACHE_NAME);
      const pageResponse = await fetchAndCache(cache, APP_BASE);
      const page = await pageResponse.clone().text();
      const scripts = Array.from(
        page.matchAll(/src=["']([^"']+\.js)["']/g),
        (match) => new URL(match[1], APP_BASE),
      );
      const styles = Array.from(
        page.matchAll(/href=["']([^"']+\.css)["']/g),
        (match) => new URL(match[1], APP_BASE),
      );
      const wasmAssets = [];

      for (const url of APP_SHELL) {
        await fetchAndCache(cache, url);
      }

      for (const scriptUrl of scripts) {
        const scriptResponse = await fetchAndCache(cache, scriptUrl);
        const script = await scriptResponse.text();
        const wasmFile = script.match(/ort-wasm-simd-threaded-[A-Za-z0-9_-]+\.wasm/)?.[0];
        if (!wasmFile) {
          throw new Error("Could not find the ONNX Runtime WebAssembly file.");
        }
        wasmAssets.push(new URL(wasmFile, scriptUrl));
      }

      for (const url of styles) {
        await fetchAndCache(cache, url);
      }
      for (const url of wasmAssets) {
        await fetchAndCache(cache, url);
      }
      await cache.put(new URL("index.html", APP_BASE).href, pageResponse.clone());
      await self.skipWaiting();
    })(),
  );
});

self.addEventListener("activate", (event) => {
  event.waitUntil(
    (async () => {
      const cacheNames = await caches.keys();
      await Promise.all(
        cacheNames
          .filter((name) => name.startsWith("reptile-lens-") && name !== CACHE_NAME)
          .map((name) => caches.delete(name)),
      );
      await self.clients.claim();
    })(),
  );
});

self.addEventListener("fetch", (event) => {
  const request = event.request;
  if (request.method !== "GET" || new URL(request.url).origin !== self.location.origin) {
    return;
  }

  event.respondWith(
    (async () => {
      const cache = await caches.open(CACHE_NAME);
      const cachedResponse = await cache.match(request);
      if (cachedResponse) {
        return cachedResponse;
      }

      try {
        const response = await fetch(request);
        if (response.ok) {
          await cache.put(request, response.clone());
        }
        return response;
      } catch (error) {
        if (request.mode === "navigate") {
          const cachedPage = await cache.match(APP_BASE.href);
          if (cachedPage) {
            return cachedPage;
          }
        }
        throw error;
      }
    })(),
  );
});
