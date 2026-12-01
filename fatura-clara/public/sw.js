// Service worker: guarda o app e as bibliotecas da CDN para funcionar offline.
const CACHE = 'fatura-clara-v1';
const SHELL = ['./', './index.html', './manifest.webmanifest', './icons/icon.svg', './icons/icon-192.png'];

self.addEventListener('install', e => {
  e.waitUntil(caches.open(CACHE).then(c => c.addAll(SHELL)).then(() => self.skipWaiting()));
});
self.addEventListener('activate', e => {
  e.waitUntil(caches.keys().then(keys => Promise.all(keys.filter(k => k !== CACHE).map(k => caches.delete(k)))).then(() => self.clients.claim()));
});
self.addEventListener('fetch', e => {
  const { request } = e;
  if (request.method !== 'GET') return;            // POST /api/parse-fatura vai direto para a rede
  const url = new URL(request.url);
  if (url.pathname.startsWith('/api/')) return;
  const isCdn = /cdnjs\.cloudflare\.com|fonts\.(googleapis|gstatic)\.com/.test(url.host);
  if (isCdn) {
    // Bibliotecas versionadas: cache primeiro
    e.respondWith(caches.match(request).then(hit => hit || fetch(request).then(res => {
      const copy = res.clone(); caches.open(CACHE).then(c => c.put(request, copy)); return res;
    })));
    return;
  }
  // App: rede primeiro (pega atualizações), cache se offline
  e.respondWith(fetch(request).then(res => {
    const copy = res.clone(); caches.open(CACHE).then(c => c.put(request, copy)); return res;
  }).catch(() => caches.match(request).then(hit => hit || caches.match('./index.html'))));
});
