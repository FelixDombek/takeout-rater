/**
 * Reusable infinite-scroll helper for photo-grid detail pages
 * (Albums, Smart Albums, and Trips grid view).
 *
 * Usage:
 *   InfiniteGrid.init({
 *     gridEl:     document.getElementById('photo-grid'),
 *     sentinelEl: document.getElementById('infinite-sentinel'),
 *     buildUrl:   function (page) { return '/albums/1?page=' + page + '&partial=1'; },
 *     nextPage:   2,
 *     hasMore:    true,
 *     total:      250,
 *     cardSelector: '.card[data-lb-id]',
 *   });
 */
window.InfiniteGrid = (function () {
  'use strict';

  function init(opts) {
    var cfg = opts || {};
    var grid = cfg.gridEl;
    var sentinel = cfg.sentinelEl;
    var buildUrl = cfg.buildUrl;
    var cardSelector = cfg.cardSelector || '.card[data-lb-id]';
    var nextPage = cfg.nextPage || 2;
    var hasMore = !!cfg.hasMore;
    var totalPhotos = typeof cfg.total === 'number' ? cfg.total : null;
    var loading = false;
    var pendingCallbacks = [];

    function flushCallbacks() {
      while (pendingCallbacks.length) {
        var cb = pendingCallbacks.shift();
        try { cb(); } catch (_e) { /* ignore */ }
      }
    }

    function loadNextPage(callback) {
      if (callback) pendingCallbacks.push(callback);
      if (!hasMore || !grid || !buildUrl) { flushCallbacks(); return; }
      if (loading) return;
      loading = true;
      if (sentinel) {
        sentinel.textContent = 'Loading more photos\u2026';
        sentinel.style.display = '';
      }
      var succeeded = false;
      fetch(buildUrl(nextPage))
        .then(function (r) {
          if (!r.ok) throw new Error('HTTP ' + r.status);
          return r.text();
        })
        .then(function (html) {
          var tmp = document.createElement('div');
          tmp.innerHTML = html;
          var meta = tmp.querySelector('[data-partial-meta]');
          hasMore = !!(meta && meta.dataset.hasMore === '1');
          var frag = document.createDocumentFragment();
          tmp.querySelectorAll(cardSelector).forEach(function (card) {
            frag.appendChild(card);
          });
          grid.appendChild(frag);
          nextPage += 1;
          succeeded = true;
          if (!hasMore && sentinel) sentinel.style.display = 'none';
        })
        .catch(function () {
          if (sentinel) {
            sentinel.textContent = 'Could not load more photos. Click or scroll to retry.';
            sentinel.style.cursor = 'pointer';
          }
        })
        .finally(function () {
          loading = false;
          flushCallbacks();
          if (succeeded && hasMore && sentinel) {
            sentinel.style.cursor = '';
            var rect = sentinel.getBoundingClientRect();
            if (rect.top < window.innerHeight + 600) loadNextPage();
          }
        });
    }

    if (sentinel) {
      sentinel.addEventListener('click', function () {
        if (hasMore && !loading) loadNextPage();
      });
    }

    if (hasMore && sentinel && typeof IntersectionObserver !== 'undefined') {
      var io = new IntersectionObserver(function (entries) {
        if (entries.some(function (e) { return e.isIntersecting; })) loadNextPage();
      }, { rootMargin: '600px 0px' });
      io.observe(sentinel);
    } else if (hasMore) {
      window.addEventListener('scroll', function () {
        if (!hasMore || !sentinel) return;
        if (sentinel.getBoundingClientRect().top < window.innerHeight + 600) loadNextPage();
      }, { passive: true });
    }

    var lbOpts = {
      gridEl: grid,
      cardSelector: cardSelector,
      onNextPage: loadNextPage,
    };
    if (totalPhotos !== null) {
      lbOpts.formatCounter = function (_card, idx) {
        return (idx + 1).toLocaleString() + ' / ' + totalPhotos.toLocaleString();
      };
    }

    var lb = window.SharedLightbox ? window.SharedLightbox.init(lbOpts) : null;
    return { loadNextPage: loadNextPage, lightbox: lb };
  }

  return { init: init };
})();
