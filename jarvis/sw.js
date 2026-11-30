// Jarvis: lo mínimo para que el móvil lo instale como app. Sin caché de datos (siempre datos frescos de GitHub).
self.addEventListener("install", e => self.skipWaiting());
self.addEventListener("activate", e => self.clients.claim());
self.addEventListener("fetch", () => {});
