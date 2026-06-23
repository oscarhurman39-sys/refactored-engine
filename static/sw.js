const CACHE = 'botbase-v4';
const SHELL = [
  '/',
  '/static/manifest.json',
  '/static/vendor/three.umd.min.js',
  '/static/vendor/CSS2DRenderer.global.js',
  '/static/vendor/chart.umd.js',
];

self.addEventListener('install', e => {
  e.waitUntil(
    caches.open(CACHE).then(c => c.addAll(SHELL)).catch(() => {})
  );
  self.skipWaiting();
});

self.addEventListener('activate', e => {
  e.waitUntil(
    caches.keys().then(keys =>
      Promise.all(keys.filter(k => k !== CACHE).map(k => caches.delete(k)))
    )
  );
  self.clients.claim();
});

self.addEventListener('fetch', e => {
  const req = e.request;

  // Never cache API calls — always hit the network.
  if (req.url.includes('/api/')) {
    e.respondWith(fetch(req));
    return;
  }

  // Network-first for HTML/navigation so the UI is NEVER stale.
  // Falls back to cache only when offline.
  if (req.mode === 'navigate' ||
      (req.headers.get('accept') || '').includes('text/html')) {
    e.respondWith(
      fetch(req).then(res => {
        const clone = res.clone();
        caches.open(CACHE).then(c => c.put('/', clone)).catch(() => {});
        return res;
      }).catch(() => caches.match('/') || caches.match(req))
    );
    return;
  }

  // Cache-first for heavy static assets (Three.js, Chart.js, icons).
  e.respondWith(
    caches.match(req).then(cached => cached || fetch(req).then(res => {
      if (res && res.status === 200 && req.method === 'GET') {
        const clone = res.clone();
        caches.open(CACHE).then(c => c.put(req, clone)).catch(() => {});
      }
      return res;
    }))
  );
});
