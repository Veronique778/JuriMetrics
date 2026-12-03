/* Progressive enhancement: the form remains functional without JavaScript. */
(() => {
  const form = document.querySelector('[data-custom-search]');
  if (!form) return;
  const event = form.querySelector('[name="event"]');
  const refusal = form.querySelector('[data-search-field="review_refusal"]');
  const updateCategory = () => {
    if (!event || !refusal) return;
    const applicable = ['', 'refusal', 'collision', 'intox'].includes(event.value);
    refusal.hidden = !applicable;
    refusal.querySelectorAll('input,select').forEach(input => { input.disabled = !applicable; });
  };
  if (event) event.addEventListener('change', updateCategory);
  updateCategory();
  form.addEventListener('submit', () => {
    const progress = form.querySelector('[data-search-progress]');
    if (progress) progress.hidden = false;
    form.setAttribute('aria-busy', 'true');
  });
  window.addEventListener('pageshow', () => {
    form.removeAttribute('aria-busy');
    const progress = form.querySelector('[data-search-progress]');
    if (progress) progress.hidden = true;
  });
})();
