/* UI enhancements only. No sensitive data or requests. */
(() => {
  'use strict';
  const root = document.documentElement;
  const themeToggle = document.querySelector('#theme-toggle');
  try {
    const stored = localStorage.getItem('jurimetrics-theme');
    if (stored === 'light' || stored === 'dark') root.dataset.theme = stored;
  } catch (_) { /* Preference persistence is optional. */ }
  themeToggle?.addEventListener('click', () => {
    const next = root.dataset.theme === 'light' ? 'dark' : 'light';
    root.dataset.theme = next;
    try { localStorage.setItem('jurimetrics-theme', next); } catch (_) {}
  });

  const open = document.querySelector('#sidebar-open');
  const close = document.querySelector('#sidebar-close');
  const backdrop = document.querySelector('#mobile-backdrop');
  const setNav = (enabled) => {
    document.body.classList.toggle('nav-open', enabled);
    if (open) open.setAttribute('aria-expanded', String(enabled));
    if (backdrop) backdrop.hidden = !enabled;
    if (enabled) close?.focus(); else open?.focus();
  };
  open?.addEventListener('click', () => setNav(true));
  close?.addEventListener('click', () => setNav(false));
  backdrop?.addEventListener('click', () => setNav(false));
  document.addEventListener('keydown', (event) => {
    if (event.key === 'Escape' && document.body.classList.contains('nav-open')) setNav(false);
  });
  const path = window.location.pathname;
  const links = [...document.querySelectorAll('.sidebar .nav-link')];
  const current = links.filter(a => new URL(a.href).pathname === path)[0]
    || links.filter(a => {
      const url = new URL(a.href).pathname;
      return url !== '/' && path.startsWith(url) && url !== '/admin/';
    }).sort((a,b) => new URL(b.href).pathname.length - new URL(a.href).pathname.length)[0];
  if (current) current.classList.add('active');
  document.querySelectorAll('.sidebar .nav-link').forEach(a => a.addEventListener('click', () => {
    if (document.body.classList.contains('nav-open')) setNav(false);
  }));
})();
