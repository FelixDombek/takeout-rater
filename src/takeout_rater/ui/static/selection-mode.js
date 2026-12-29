/**
 * selection-mode.js – universal photo multi-selection across all photo lists.
 *
 * Automatically enhances every photo card in any grid/list (`[data-lb-id]` and
 * `.mlt-card[href^="/assets/"]`, including dynamically loaded pages) with a
 * hover checkbox in the upper-left corner.
 *
 * Interaction model:
 * - Only clicking the checkbox toggles selection; clicking the photo body
 *   continues to open the lightbox / detail page normally.
 * - Selected cards get a blue outline and enter highlight mode.
 * - Holding Shift while clicking another checkbox highlights the entire range
 *   between the previously clicked checkbox and the newly clicked one.
 * - Floating bottom toolbar exposes: Add to album (existing or new), Favorite,
 *   Unfavorite, and Delete (queues photos into deletion candidates and updates
 *   the badge next to the Jobs nav tab).
 */
(function (global) {
  'use strict';

  var CARD_SELECTOR = '[data-lb-id], .mlt-card[href^="/assets/"]';
  var selectedIds = new Set();
  var queuedDeleteIds = new Set();
  var inflightDeleteIds = new Set();
  var queuedDeleteLoadedCount = -1;
  var deleteStateSynced = false;
  var lastAnchorId = null;
  var lastAnchorPos = null;
  var selectionGeneration = 0;
  var pendingRangeFetches = 0;
  var toolbarEl = null;
  var countEl = null;
  var modalEl = null;
  var toastEl = null;
  var toastTimer = null;

  function assetIdForCard(card) {
    if (!card) return null;
    if (card.dataset && card.dataset.lbId) {
      var id1 = parseInt(card.dataset.lbId, 10);
      if (Number.isFinite(id1) && id1 > 0) return id1;
    }
    var href = card.getAttribute && card.getAttribute('href');
    if (href) {
      var m = href.match(/^\/assets\/(\d+)/);
      if (m) return parseInt(m[1], 10);
    }
    return null;
  }

  function showToast(text, linkHref, linkLabel) {
    if (!toastEl) {
      toastEl = document.createElement('div');
      toastEl.id = 'sel-toast';
      toastEl.setAttribute('role', 'status');
      document.body.appendChild(toastEl);
    }
    toastEl.innerHTML = '';
    var span = document.createElement('span');
    span.textContent = text;
    toastEl.appendChild(span);
    if (linkHref && linkLabel) {
      var a = document.createElement('a');
      a.href = linkHref;
      a.textContent = linkLabel;
      toastEl.appendChild(a);
    }
    toastEl.classList.add('visible');
    clearTimeout(toastTimer);
    toastTimer = setTimeout(function () {
      toastEl.classList.remove('visible');
    }, 5000);
  }

  function syncCardVisual(card) {
    var aid = assetIdForCard(card);
    if (aid === null) return;
    var isDeleting = inflightDeleteIds.has(aid);
    var isSel = !isDeleting && selectedIds.has(aid);
    card.classList.toggle('sel-deleting', isDeleting);
    card.classList.toggle('sel-selected', isSel);
    card.classList.toggle('sel-queued-delete', !isDeleting && queuedDeleteIds.has(aid));
    var btn = card.querySelector(':scope > .sel-check');
    if (btn) {
      btn.setAttribute('aria-pressed', isSel ? 'true' : 'false');
      btn.textContent = isSel ? '\u2713' : '';
    }
  }

  function refreshQueuedDeleteIds(expectedCount, hasInflight) {
    var n = parseInt(expectedCount, 10) || 0;
    if (n <= 0 && !hasInflight) {
      queuedDeleteIds.clear();
      inflightDeleteIds.clear();
      queuedDeleteLoadedCount = 0;
      deleteStateSynced = true;
      syncAllVisuals();
      return;
    }
    if (!hasInflight && n === queuedDeleteLoadedCount && queuedDeleteIds.size === n && inflightDeleteIds.size === 0) {
      return;
    }
    fetch('/api/deletion-candidates?ids_only=1')
      .then(function (r) {
        if (!r.ok) throw new Error('HTTP ' + r.status);
        return r.json();
      })
      .then(function (data) {
        queuedDeleteIds.clear();
        inflightDeleteIds.clear();
        (data.asset_ids || []).forEach(function (id) {
          var num = parseInt(id, 10);
          if (Number.isFinite(num) && num > 0) queuedDeleteIds.add(num);
        });
        (data.inflight_ids || []).forEach(function (id) {
          var num = parseInt(id, 10);
          if (Number.isFinite(num) && num > 0) {
            inflightDeleteIds.add(num);
            selectedIds.delete(num);
          }
        });
        queuedDeleteLoadedCount = (hasInflight || inflightDeleteIds.size > 0) ? -1 : queuedDeleteIds.size;
        deleteStateSynced = true;
        syncAllVisuals();
      })
      .catch(function () { /* ignore */ });
  }

  function syncAllVisuals() {
    var active = selectedIds.size > 0;
    document.body.classList.toggle('sel-active', active);
    document.querySelectorAll('.sel-card').forEach(syncCardVisual);
    if (deleteStateSynced) syncAllDeleteButtons();
    if (toolbarEl && countEl) {
      toolbarEl.classList.toggle('visible', active);
      countEl.textContent =
        selectedIds.size + ' selected' + (pendingRangeFetches > 0 ? ' (loading range\u2026)' : '');
      setToolbarBusy(pendingRangeFetches > 0);
    }
  }

  function clearSelection() {
    selectionGeneration++;
    pendingRangeFetches = 0;
    selectedIds.clear();
    lastAnchorId = null;
    lastAnchorPos = null;
    syncAllVisuals();
  }

  function virtualPosForCard(card) {
    if (!card || !card.closest) return null;
    var grid = card.closest('#photo-grid[data-page-size]');
    if (!grid) return null;
    var pageSize = parseInt(grid.dataset.pageSize, 10);
    if (!Number.isFinite(pageSize) || pageSize <= 0) return null;
    var block = card.closest('.page-block[data-page-anchor]');
    if (!block) return null;
    var pageNum = parseInt(block.dataset.pageAnchor, 10);
    if (!Number.isFinite(pageNum) || pageNum < 1) return null;
    var pageCards = block.querySelectorAll('.sel-card');
    var idxInPage = -1;
    for (var i = 0; i < pageCards.length; i++) {
      if (pageCards[i] === card) {
        idxInPage = i;
        break;
      }
    }
    if (idxInPage === -1) return null;
    return {
      page: pageNum,
      indexInPage: idxInPage,
      globalIndex: (pageNum - 1) * pageSize + idxInPage,
    };
  }

  function hasUnloadedPagesBetween(pageA, pageB) {
    var grid = document.getElementById('photo-grid');
    if (!grid) return false;
    var lo = Math.min(pageA, pageB);
    var hi = Math.max(pageA, pageB);
    for (var p = lo; p <= hi; p++) {
      var block = grid.querySelector('.page-block[data-page-anchor="' + p + '"]');
      if (!block || block.classList.contains('page-placeholder')) {
        return true;
      }
    }
    return false;
  }

  function fetchVirtualRange(loIdx, hiIdx) {
    var gen = selectionGeneration;
    var url = new URL(global.location.href);
    url.searchParams.delete('page');
    url.searchParams.delete('partial');
    url.searchParams.delete('cursor_dir');
    url.searchParams.delete('cursor_key');
    url.searchParams.delete('cursor_id');
    url.searchParams.set('range_start', String(loIdx));
    url.searchParams.set('range_end', String(hiIdx));

    pendingRangeFetches++;
    syncAllVisuals();

    fetch(url.toString())
      .then(function (r) {
        if (!r.ok) throw new Error('HTTP ' + r.status);
        return r.json();
      })
      .then(function (data) {
        if (gen !== selectionGeneration) return;
        (data.asset_ids || []).forEach(function (id) {
          var num = parseInt(id, 10);
          if (Number.isFinite(num) && num > 0 && !inflightDeleteIds.has(num)) {
            selectedIds.add(num);
          }
        });
      })
      .catch(function (err) {
        if (gen !== selectionGeneration) return;
        if (typeof global.showError === 'function') {
          global.showError('Failed to select range: ' + err.message);
        }
      })
      .finally(function () {
        if (gen !== selectionGeneration) return;
        pendingRangeFetches = Math.max(0, pendingRangeFetches - 1);
        syncAllVisuals();
      });
  }

  function handleCheckboxClick(e, card, aid) {
    e.preventDefault();
    e.stopPropagation();
    if (inflightDeleteIds.has(aid)) return;

    var targetPos = virtualPosForCard(card);

    if (e.shiftKey && lastAnchorId !== null) {
      var cards = Array.from(document.querySelectorAll('.sel-card'));
      var idxAnchor = -1;
      var idxTarget = -1;
      for (var i = 0; i < cards.length; i++) {
        var cid = assetIdForCard(cards[i]);
        if (cid === lastAnchorId && idxAnchor === -1) idxAnchor = i;
        if (cards[i] === card) idxTarget = i;
      }

      // In virtualized grids (#photo-grid), scrolling far unloads earlier page
      // blocks (or skips intermediate pages entirely). Ask the server for all
      // asset IDs in [lo..hi] under the exact active filters & sort order.
      var needsServerRange =
        lastAnchorPos !== null &&
        targetPos !== null &&
        (idxAnchor === -1 || hasUnloadedPagesBetween(lastAnchorPos.page, targetPos.page));

      if (needsServerRange) {
        var loIdx = Math.min(lastAnchorPos.globalIndex, targetPos.globalIndex);
        var hiIdx = Math.max(lastAnchorPos.globalIndex, targetPos.globalIndex);
        if (!inflightDeleteIds.has(lastAnchorId)) selectedIds.add(lastAnchorId);
        selectedIds.add(aid);
        lastAnchorId = aid;
        lastAnchorPos = targetPos;
        fetchVirtualRange(loIdx, hiIdx);
        return;
      }

      if (idxAnchor !== -1 && idxTarget !== -1) {
        var lo = Math.min(idxAnchor, idxTarget);
        var hi = Math.max(idxAnchor, idxTarget);
        for (var j = lo; j <= hi; j++) {
          var rid = assetIdForCard(cards[j]);
          if (rid !== null && !inflightDeleteIds.has(rid)) selectedIds.add(rid);
        }
        lastAnchorId = aid;
        lastAnchorPos = targetPos;
        syncAllVisuals();
        return;
      }
    }

    if (selectedIds.has(aid)) {
      selectedIds.delete(aid);
    } else {
      selectedIds.add(aid);
    }
    lastAnchorId = aid;
    lastAnchorPos = targetPos;
    syncAllVisuals();
  }

  function enhanceCard(card) {
    if (!card || card.dataset.selEnhanced === '1') return;
    // Do not attach selection checkboxes inside the Jobs deletion review list itself.
    if (card.closest && card.closest('#card-delete')) return;
    var aid = assetIdForCard(card);
    if (aid === null) return;

    card.dataset.selEnhanced = '1';
    card.classList.add('sel-card');

    var btn = document.createElement('button');
    btn.type = 'button';
    btn.className = 'sel-check';
    btn.setAttribute('aria-label', 'Select photo');
    btn.setAttribute('aria-pressed', 'false');
    btn.title = 'Select photo (Shift+click for range)';
    btn.addEventListener('mousedown', function (e) {
      e.stopPropagation();
    });
    btn.addEventListener('click', function (e) {
      handleCheckboxClick(e, card, aid);
    });
    card.insertBefore(btn, card.firstChild);
    syncCardVisual(card);
  }

  function scanRoot(root) {
    if (!root || !root.querySelectorAll) return;
    if (root.matches && root.matches(CARD_SELECTOR)) {
      enhanceCard(root);
    }
    root.querySelectorAll(CARD_SELECTOR).forEach(enhanceCard);
  }

  function setToolbarBusy(busy) {
    if (!toolbarEl) return;
    toolbarEl.querySelectorAll('button:not(.sel-btn-ghost)').forEach(function (b) {
      b.disabled = !!busy;
    });
  }

  function updateCardFavBadges(ids, favorited) {
    var idSet = new Set(ids);
    document.querySelectorAll('.sel-card').forEach(function (card) {
      var aid = assetIdForCard(card);
      if (!idSet.has(aid)) return;
      var body = card.querySelector('.card-body, .member-body');
      if (!body) return;
      var existing = body.querySelector('.fav-badge');
      if (favorited) {
        if (!existing) {
          var badge = document.createElement('span');
          badge.className = 'fav-badge';
          badge.textContent = '\u2b50';
          body.insertBefore(badge, body.firstChild);
        }
      } else if (existing) {
        existing.remove();
      }
    });
  }

  function applyFavoriteButtonState(btn, favorited) {
    var fav = !!favorited;
    btn.setAttribute('aria-pressed', fav ? 'true' : 'false');
    btn.classList.toggle('is-favorited', fav);
    var label = fav ? 'Remove from favorites' : 'Add to favorites';
    btn.title = label;
    btn.setAttribute('aria-label', label);
    btn.textContent = fav ? '\u2605' : '\u2606';
  }

  function syncFavoriteButtons(ids, favorited) {
    var idSet = new Set(ids);
    document.querySelectorAll('[data-favorite-asset-id]').forEach(function (btn) {
      var aid = parseInt(btn.dataset.favoriteAssetId, 10);
      if (!idSet.has(aid)) return;
      applyFavoriteButtonState(btn, favorited);
    });
  }

  function applyDeleteButtonState(btn, queued, inflight) {
    var isInflight = !!inflight;
    var isQueued = !isInflight && !!queued;
    btn.setAttribute('aria-pressed', isQueued ? 'true' : 'false');
    btn.classList.toggle('is-queued-delete', isQueued);
    btn.classList.toggle('is-inflight-delete', isInflight);
    btn.disabled = isInflight;
    var title = isInflight
      ? 'Queued in active deletion batch'
      : (isQueued ? 'In deletion queue \u2014 click to remove' : 'Add to deletion queue');
    var label = isInflight
      ? 'Queued in active deletion batch'
      : (isQueued ? 'Remove from deletion queue' : 'Add to deletion queue');
    btn.title = title;
    btn.setAttribute('aria-label', label);
    btn.textContent = '\ud83d\uddd1';
  }

  function syncAllDeleteButtons() {
    document.querySelectorAll('[data-delete-asset-id]').forEach(function (btn) {
      var aid = parseInt(btn.dataset.deleteAssetId, 10);
      if (!Number.isFinite(aid)) return;
      applyDeleteButtonState(btn, queuedDeleteIds.has(aid), inflightDeleteIds.has(aid));
    });
  }

  function ensureLightboxActionButtons() {
    var closeBtn = document.getElementById('lb-close');
    if (!closeBtn || !closeBtn.parentNode) return null;
    var delBtn = document.getElementById('lb-del');
    if (!delBtn) {
      delBtn = document.createElement('button');
      delBtn.type = 'button';
      delBtn.id = 'lb-del';
      delBtn.className = 'lb-del';
      delBtn.style.display = 'none';
      applyDeleteButtonState(delBtn, false, false);
      closeBtn.parentNode.insertBefore(delBtn, closeBtn);
    }
    var favBtn = document.getElementById('lb-fav');
    if (!favBtn) {
      favBtn = document.createElement('button');
      favBtn.type = 'button';
      favBtn.id = 'lb-fav';
      favBtn.className = 'lb-fav';
      favBtn.style.display = 'none';
      applyFavoriteButtonState(favBtn, false);
      closeBtn.parentNode.insertBefore(favBtn, closeBtn);
    }
    return { favBtn: favBtn, delBtn: delBtn };
  }

  function syncLightboxFavFromDom() {
    var lbDetails = document.getElementById('lb-details');
    if (!lbDetails) return;
    var btns = ensureLightboxActionButtons();
    if (!btns) return;
    var inner = lbDetails.querySelector('.lb-detail-inner[data-asset-id]');
    if (!inner) {
      delete btns.favBtn.dataset.favoriteAssetId;
      btns.favBtn.style.display = 'none';
      delete btns.delBtn.dataset.deleteAssetId;
      btns.delBtn.style.display = 'none';
      return;
    }
    var aid = parseInt(inner.dataset.assetId, 10);
    btns.favBtn.dataset.favoriteAssetId = inner.dataset.assetId;
    applyFavoriteButtonState(btns.favBtn, inner.dataset.favorited === '1');
    btns.favBtn.style.display = '';

    var isInflight = inner.dataset.inflightDelete === '1' || (Number.isFinite(aid) && inflightDeleteIds.has(aid));
    var isQueued = !isInflight && (
      inner.dataset.queuedDelete === '1' || (Number.isFinite(aid) && queuedDeleteIds.has(aid))
    );
    if (Number.isFinite(aid)) {
      if (isInflight) inflightDeleteIds.add(aid);
      if (isQueued) queuedDeleteIds.add(aid);
    }
    btns.delBtn.dataset.deleteAssetId = inner.dataset.assetId;
    applyDeleteButtonState(btns.delBtn, isQueued, isInflight);
    btns.delBtn.style.display = '';
  }

  function runFavorite(favorited) {
    var ids = Array.from(selectedIds);
    if (!ids.length) return;
    setToolbarBusy(true);
    fetch('/api/selection/favorite', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ asset_ids: ids, favorited: favorited }),
    })
      .then(function (r) {
        if (!r.ok) {
          return r.json().then(function (d) {
            throw new Error(d.detail || r.statusText);
          });
        }
        return r.json();
      })
      .then(function (data) {
        updateCardFavBadges(ids, favorited);
        syncFavoriteButtons(ids, favorited);
        showToast(
          favorited
            ? 'Favorited ' + data.updated + ' photo' + (data.updated === 1 ? '' : 's') + '.'
            : 'Removed favorite from ' + data.updated + ' photo' + (data.updated === 1 ? '' : 's') + '.'
        );
      })
      .catch(function (err) {
        if (typeof global.showError === 'function') global.showError(err.message);
      })
      .finally(function () {
        setToolbarBusy(false);
      });
  }

  function toggleSingleFavorite(btn) {
    var aid = parseInt(btn.dataset.favoriteAssetId, 10);
    if (!Number.isFinite(aid)) return;
    var nextFav = btn.getAttribute('aria-pressed') !== 'true';
    btn.disabled = true;
    fetch('/api/selection/favorite', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ asset_ids: [aid], favorited: nextFav }),
    })
      .then(function (r) {
        if (!r.ok) {
          return r.json().then(function (d) {
            throw new Error(d.detail || r.statusText);
          });
        }
        return r.json();
      })
      .then(function () {
        syncFavoriteButtons([aid], nextFav);
        updateCardFavBadges([aid], nextFav);
        var inner = document.querySelector('#lb-details .lb-detail-inner[data-asset-id="' + aid + '"]');
        if (inner) inner.dataset.favorited = nextFav ? '1' : '0';
      })
      .catch(function (err) {
        if (typeof global.showError === 'function') global.showError(err.message);
      })
      .finally(function () {
        btn.disabled = false;
      });
  }

  function toggleSingleDelete(btn) {
    var aid = parseInt(btn.dataset.deleteAssetId, 10);
    if (!Number.isFinite(aid) || inflightDeleteIds.has(aid)) return;
    var wasQueued = btn.getAttribute('aria-pressed') === 'true';
    btn.disabled = true;
    var req = wasQueued
      ? fetch('/api/deletion-candidates/' + aid, { method: 'DELETE' })
      : fetch('/api/deletion-candidates', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ asset_ids: [aid] }),
      });
    req
      .then(function (r) {
        if (!r.ok) {
          return r.json().then(function (d) {
            throw new Error(d.detail || r.statusText);
          });
        }
        return r.json();
      })
      .then(function (data) {
        var nowQueued = !wasQueued;
        if (nowQueued) {
          queuedDeleteIds.add(aid);
        } else {
          queuedDeleteIds.delete(aid);
        }
        deleteStateSynced = true;
        queuedDeleteLoadedCount = typeof data.count === 'number' ? data.count : queuedDeleteIds.size;
        if (typeof global.updateDeletionCandidatesBadge === 'function' && typeof data.count === 'number') {
          global.updateDeletionCandidatesBadge(data.count);
        }
        var inner = document.querySelector('#lb-details .lb-detail-inner[data-asset-id="' + aid + '"]');
        if (inner) inner.dataset.queuedDelete = nowQueued ? '1' : '0';
        syncAllVisuals();
      })
      .catch(function (err) {
        if (typeof global.showError === 'function') global.showError(err.message);
      })
      .finally(function () {
        if (!inflightDeleteIds.has(aid)) btn.disabled = false;
      });
  }

  function runQueueDelete() {
    var ids = Array.from(selectedIds);
    if (!ids.length) return;
    setToolbarBusy(true);
    fetch('/api/deletion-candidates', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ asset_ids: ids }),
    })
      .then(function (r) {
        if (!r.ok) {
          return r.json().then(function (d) {
            throw new Error(d.detail || r.statusText);
          });
        }
        return r.json();
      })
      .then(function (data) {
        ids.forEach(function (id) { queuedDeleteIds.add(id); });
        queuedDeleteLoadedCount = data.count;
        if (typeof global.updateDeletionCandidatesBadge === 'function') {
          global.updateDeletionCandidatesBadge(data.count);
        }
        clearSelection();
        showToast(
          'Queued ' + data.added + ' photo' + (data.added === 1 ? '' : 's')
            + ' for deletion (' + data.count + ' in queue).',
          '/jobs#card-delete',
          'Review in Jobs \u2192'
        );
      })
      .catch(function (err) {
        if (typeof global.showError === 'function') global.showError(err.message);
      })
      .finally(function () {
        setToolbarBusy(false);
      });
  }

  function buildAlbumModal() {
    modalEl = document.createElement('div');
    modalEl.id = 'sel-album-modal';
    modalEl.setAttribute('role', 'dialog');
    modalEl.setAttribute('aria-modal', 'true');
    modalEl.setAttribute('aria-label', 'Add selected photos to album');
    modalEl.innerHTML =
      '<div class="sel-modal-card">' +
      '  <h3>\ud83d\udcda Add to album</h3>' +
      '  <div class="sel-modal-field">' +
      '    <label for="sel-album-select">Existing album</label>' +
      '    <select id="sel-album-select"><option value="">Loading albums\u2026</option></select>' +
      '  </div>' +
      '  <div class="sel-modal-or">\u2014 or create a new album \u2014</div>' +
      '  <div class="sel-modal-field">' +
      '    <label for="sel-album-new">New album name</label>' +
      '    <input type="text" id="sel-album-new" placeholder="e.g. Best of Summer" maxlength="200">' +
      '  </div>' +
      '  <div class="sel-modal-error" id="sel-album-error"></div>' +
      '  <div class="sel-modal-actions">' +
      '    <button type="button" class="btn" id="sel-album-cancel">Cancel</button>' +
      '    <button type="button" class="btn btn-primary" id="sel-album-submit">Add</button>' +
      '  </div>' +
      '</div>';
    document.body.appendChild(modalEl);

    modalEl.addEventListener('click', function (e) {
      if (e.target === modalEl) closeAlbumModal();
    });
    document.getElementById('sel-album-cancel').addEventListener('click', closeAlbumModal);
    document.getElementById('sel-album-submit').addEventListener('click', submitAlbumModal);
    document.getElementById('sel-album-new').addEventListener('keydown', function (e) {
      if (e.key === 'Enter') submitAlbumModal();
    });
  }

  function closeAlbumModal() {
    if (modalEl) modalEl.classList.remove('open');
  }

  function openAlbumModal() {
    if (!selectedIds.size) return;
    if (!modalEl) buildAlbumModal();
    var sel = document.getElementById('sel-album-select');
    var inp = document.getElementById('sel-album-new');
    var errEl = document.getElementById('sel-album-error');
    inp.value = '';
    errEl.textContent = '';
    sel.innerHTML = '<option value="">Loading albums\u2026</option>';
    modalEl.classList.add('open');

    fetch('/api/albums')
      .then(function (r) { return r.json(); })
      .then(function (data) {
        sel.innerHTML = '<option value="">\u2014 select an album \u2014</option>';
        (data.albums || []).forEach(function (a) {
          var opt = document.createElement('option');
          opt.value = String(a.id);
          var count = a.photo_count != null ? a.photo_count : 0;
          opt.textContent = a.name + ' (' + count + ')';
          sel.appendChild(opt);
        });
      })
      .catch(function () {
        sel.innerHTML = '<option value="">\u2014 could not load albums \u2014</option>';
      });
  }

  function submitAlbumModal() {
    var ids = Array.from(selectedIds);
    if (!ids.length) return;
    var sel = document.getElementById('sel-album-select');
    var inp = document.getElementById('sel-album-new');
    var errEl = document.getElementById('sel-album-error');
    var submitBtn = document.getElementById('sel-album-submit');
    var newName = (inp.value || '').trim();
    var albumId = sel.value ? parseInt(sel.value, 10) : null;

    if (!newName && !albumId) {
      errEl.textContent = 'Select an existing album or enter a new album name.';
      return;
    }

    errEl.textContent = '';
    submitBtn.disabled = true;
    var payload = { asset_ids: ids };
    if (newName) payload.new_album_name = newName;
    else payload.album_id = albumId;

    fetch('/api/selection/album', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    })
      .then(function (r) {
        if (!r.ok) {
          return r.json().then(function (d) {
            throw new Error(d.detail || r.statusText);
          });
        }
        return r.json();
      })
      .then(function (data) {
        closeAlbumModal();
        showToast(
          'Added ' + data.added + ' photo' + (data.added === 1 ? '' : 's')
            + ' to "' + data.album_name + '".',
          '/albums/' + data.album_id,
          'Open album \u2192'
        );
      })
      .catch(function (err) {
        errEl.textContent = err.message;
      })
      .finally(function () {
        submitBtn.disabled = false;
      });
  }

  function buildToolbar() {
    toolbarEl = document.createElement('div');
    toolbarEl.id = 'sel-toolbar';
    toolbarEl.setAttribute('role', 'region');
    toolbarEl.setAttribute('aria-label', 'Photo selection actions');

    countEl = document.createElement('span');
    countEl.className = 'sel-count';
    countEl.textContent = '0 selected';

    var btnAlbum = document.createElement('button');
    btnAlbum.type = 'button';
    btnAlbum.className = 'sel-btn';
    btnAlbum.textContent = '\ud83d\udcda Add to album';
    btnAlbum.addEventListener('click', openAlbumModal);

    var btnFav = document.createElement('button');
    btnFav.type = 'button';
    btnFav.className = 'sel-btn';
    btnFav.textContent = '\u2b50 Favorite';
    btnFav.addEventListener('click', function () { runFavorite(true); });

    var btnUnfav = document.createElement('button');
    btnUnfav.type = 'button';
    btnUnfav.className = 'sel-btn';
    btnUnfav.textContent = '\u2606 Unfavorite';
    btnUnfav.addEventListener('click', function () { runFavorite(false); });

    var btnDel = document.createElement('button');
    btnDel.type = 'button';
    btnDel.className = 'sel-btn sel-btn-danger';
    btnDel.textContent = '\ud83d\uddd1 Delete';
    btnDel.title = 'Queue selected photos for deletion';
    btnDel.addEventListener('click', runQueueDelete);

    var btnClear = document.createElement('button');
    btnClear.type = 'button';
    btnClear.className = 'sel-btn sel-btn-ghost';
    btnClear.textContent = '\u2715 Clear';
    btnClear.title = 'Clear selection (Esc)';
    btnClear.addEventListener('click', clearSelection);

    toolbarEl.appendChild(countEl);
    toolbarEl.appendChild(btnAlbum);
    toolbarEl.appendChild(btnFav);
    toolbarEl.appendChild(btnUnfav);
    toolbarEl.appendChild(btnDel);
    toolbarEl.appendChild(btnClear);
    document.body.appendChild(toolbarEl);
  }

  function init() {
    buildToolbar();
    scanRoot(document.body);
    syncLightboxFavFromDom();
    if (typeof global._deletionCandidatesCount === 'number' || global._deletionJobRunning) {
      refreshQueuedDeleteIds(global._deletionCandidatesCount || 0, !!global._deletionJobRunning);
    }

    var observer = new MutationObserver(function (mutations) {
      var lbDetails = document.getElementById('lb-details');
      var lbTouched = false;
      mutations.forEach(function (m) {
        if (lbDetails && (m.target === lbDetails || lbDetails.contains(m.target))) {
          lbTouched = true;
        }
        m.addedNodes.forEach(function (node) {
          if (node.nodeType === 1) scanRoot(node);
        });
      });
      if (lbTouched) syncLightboxFavFromDom();
    });
    observer.observe(document.body, { childList: true, subtree: true });

    document.addEventListener('click', function (e) {
      var favBtn = e.target && e.target.closest ? e.target.closest('[data-favorite-asset-id]') : null;
      if (favBtn) {
        e.preventDefault();
        toggleSingleFavorite(favBtn);
        return;
      }
      var delBtn = e.target && e.target.closest ? e.target.closest('[data-delete-asset-id]') : null;
      if (delBtn) {
        e.preventDefault();
        toggleSingleDelete(delBtn);
      }
    });

    document.addEventListener('keydown', function (e) {
      if (e.key !== 'Escape' || e.defaultPrevented) return;
      if (modalEl && modalEl.classList.contains('open')) {
        closeAlbumModal();
        return;
      }
      var lb = document.getElementById('lightbox');
      if (
        lb &&
        (lb.classList.contains('open') ||
          lb.style.display === 'flex' ||
          lb.getAttribute('aria-hidden') === 'false')
      ) {
        return;
      }
      if (selectedIds.size > 0) {
        clearSelection();
      }
    });
  }

  global.SelectionMode = {
    clear: clearSelection,
    getSelectedIds: function () { return Array.from(selectedIds); },
    onDeletionQueueCount: refreshQueuedDeleteIds,
  };

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', init);
  } else {
    init();
  }
}(window));
