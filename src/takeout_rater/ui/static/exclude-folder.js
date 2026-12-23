/**
 * Buttons that add a folder to, or remove it from, the list of folders
 * excluded from the Assets page: <button data-exclude-dir="…" aria-pressed>.
 *
 * Handled by delegation because photo details are inserted dynamically.
 * After a change, an "excluded-folders-changed" event fires on document.
 */
(function () {
  'use strict';

  const SELECTOR = '[data-exclude-dir]';

  function describe(btn) {
    const dir = btn.dataset.excludeDir;
    btn.title = btn.getAttribute('aria-pressed') === 'true'
      ? 'Excluded from the Assets page. Click to show "' + dir + '" again.'
      : 'Exclude folder "' + dir + '" from the Assets page';
    btn.setAttribute('aria-label', btn.title);
  }

  // Hovering or focusing is the first time anyone needs the tooltip.
  ['mouseover', 'focusin'].forEach(function (type) {
    document.addEventListener(type, function (e) {
      const btn = e.target.closest && e.target.closest(SELECTOR);
      if (btn) describe(btn);
    });
  });

  document.addEventListener('click', function (e) {
    const btn = e.target.closest(SELECTOR);
    if (!btn) return;
    const dir = btn.dataset.excludeDir;
    const excluded = btn.getAttribute('aria-pressed') === 'true';
    btn.disabled = true;
    const request = excluded
      ? fetch('/api/excluded-folders?path=' + encodeURIComponent(dir), { method: 'DELETE' })
      : fetch('/api/excluded-folders', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ path: dir }),
      });
    request
      .then(function (r) {
        // 404 on removal: already gone (e.g. removed in another tab).
        if (!r.ok && !(excluded && r.status === 404)) throw new Error('HTTP ' + r.status);
        // Duplicates of a photo can share a folder: update all its buttons.
        document.querySelectorAll(SELECTOR).forEach(function (b) {
          if (b.dataset.excludeDir !== dir) return;
          b.setAttribute('aria-pressed', excluded ? 'false' : 'true');
          describe(b);
        });
        document.dispatchEvent(new CustomEvent('excluded-folders-changed'));
      })
      .catch(function (err) { showError('Could not change excluded folders: ' + err.message); })
      .finally(function () { btn.disabled = false; });
  });
})();
