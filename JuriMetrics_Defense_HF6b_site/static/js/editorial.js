(() => {
  const header = document.querySelector('.jm-header');
  if (!header) return;

  const menus = [...header.querySelectorAll('.jm-menu')];
  header.addEventListener('toggle', ({ target }) => {
    if (!target.open || !menus.includes(target)) return;
    for (const menu of menus) {
      if (menu !== target && !menu.contains(target) && !target.contains(menu)) menu.open = false;
    }
  }, true);

  document.addEventListener('click', ({ target }) => {
    for (const menu of menus) {
      if (menu.open && !menu.contains(target)) menu.open = false;
    }
  });

  header.addEventListener('keydown', (event) => {
    if (event.key !== 'Escape') return;
    const menu = event.target.closest('.jm-menu[open]');
    if (!menu) return;
    menu.open = false;
    menu.querySelector('summary').focus();
  });
})();