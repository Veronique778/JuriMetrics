/* Accessible, optional autocomplete. Text never leaves the local Django app. */
(() => {
  'use strict';
  const setVisible = (panel, show) => { panel.hidden = !show; };
  document.querySelectorAll('[data-suggest-root]').forEach(root => {
    const field = root.querySelector('textarea, input[type="search"], input[type="text"]');
    const panel = root.querySelector('[data-suggest-list]');
    if (!field || !panel) return;
    const uid = `suggest-${Math.random().toString(36).slice(2, 9)}`;
    panel.id = uid;
    field.setAttribute('role', 'combobox');
    field.setAttribute('aria-autocomplete', 'list');
    field.setAttribute('aria-controls', uid);
    field.setAttribute('aria-expanded', 'false');
    let options = [], selected = -1, controller = null, timer = null;
    const hide = () => { selected = -1; field.setAttribute('aria-expanded', 'false'); field.removeAttribute('aria-activedescendant'); setVisible(panel, false); };
    const choose = item => {
      // CRITICAL: never erase a user's narrative when selecting a topic hint.
      // Only insert an example if the field was empty, e.g. from the home page.
      if (!field.value.trim()) {
        field.value = item.query;
        field.dispatchEvent(new Event('input', { bubbles: true }));
      }
      let info = root.querySelector('[data-suggest-choice]');
      if (!info) {
        info = document.createElement('p');
        info.dataset.suggestChoice = '1';
        info.className = 'ux-selected-hint';
        info.setAttribute('role', 'status');
        root.appendChild(info);
      }
      info.textContent = `Можлива тематика: ${item.title}. Твій опис залишився без змін — натисни «Знайти».`;
      hide(); field.focus();
    };
    const show = () => {
      panel.replaceChildren();
      if (!options.length) { hide(); return; }
      const heading = document.createElement('div'); heading.className = 'ux-suggestions-title'; heading.textContent = 'МОЖЛИВІ НАПРЯМИ ПОШУКУ'; panel.appendChild(heading);
      options.forEach((item, index) => {
        const btn = document.createElement('button'); btn.type = 'button'; btn.className = 'ux-suggestion-option'; btn.setAttribute('role', 'option'); btn.id = `${uid}-item-${index}`;
        const title = document.createElement('strong'); title.textContent = item.title;
        const subtitle = document.createElement('small'); subtitle.textContent = item.description;
        const arrow = document.createElement('span'); arrow.textContent = '↗'; arrow.setAttribute('aria-hidden', 'true');
        btn.append(title, subtitle, arrow);
        btn.addEventListener('mousedown', event => event.preventDefault());
        btn.addEventListener('click', () => choose(item));
        panel.appendChild(btn);
      });
      field.setAttribute('aria-expanded', 'true'); setVisible(panel, true);
    };
    const refresh = () => {
      if (controller) controller.abort();
      controller = new AbortController();
      // For long narratives examine both the beginning and latest typed detail.
      const term = field.value.length <= 160 ? field.value : `${field.value.slice(0, 80)} ${field.value.slice(-79)}`;
      const url = root.dataset.endpoint + '?q=' + encodeURIComponent(term);
      fetch(url, { headers: { Accept: 'application/json' }, credentials: 'same-origin', signal: controller.signal })
        .then(resp => { if (!resp.ok) throw new Error('Suggestions unavailable'); return resp.json(); })
        .then(data => { options = Array.isArray(data.items) ? data.items.slice(0, 7) : []; show(); })
        .catch(error => { if (error.name !== 'AbortError') hide(); });
    };
    field.addEventListener('input', () => { clearTimeout(timer); timer = setTimeout(refresh, 170); });
    field.addEventListener('focus', () => { if (field.value.trim()) refresh(); });
    field.addEventListener('keydown', event => {
      if (event.key === 'Escape') { hide(); return; }
      if (panel.hidden || !options.length) return;
      if (event.key === 'ArrowDown' || event.key === 'ArrowUp') {
        event.preventDefault(); selected = (selected + (event.key === 'ArrowDown' ? 1 : -1) + options.length) % options.length;
        panel.querySelectorAll('[role="option"]').forEach((btn, i) => { btn.setAttribute('aria-selected', String(i === selected)); });
        field.setAttribute('aria-activedescendant', `${uid}-item-${selected}`);
      } else if (event.key === 'Enter' && selected >= 0 && !event.shiftKey) {
        event.preventDefault(); choose(options[selected]);
      }
    });
    document.addEventListener('pointerdown', event => { if (!root.contains(event.target)) hide(); });
    root.querySelectorAll('[data-set-query]').forEach(btn => btn.addEventListener('click', () => {
      field.value = btn.dataset.setQuery; field.focus(); refresh();
    }));
  });
  document.querySelectorAll('form[data-confirm]').forEach(form => form.addEventListener('submit', event => {
    if (!window.confirm(form.dataset.confirm)) event.preventDefault();
  }));
})();
