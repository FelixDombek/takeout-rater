/**
 * Unified Lightbox & Detail Viewer for takeout-rater.
 *
 * Used by:
 *   - Standalone /assets/{id} (detail.html) via SharedLightbox.init({ standalone: { ... } })
 *   - Browse (browse.html) via SharedLightbox.init({ gridEl, cardSelector, stepCard, formatCounter, onOpen, onClose })
 *   - Albums, Smart Albums, Clusters, Face Clusters, Trips, and Map via SharedLightbox.init({ gridEl, cardSelector })
 *
 * Expects the #lightbox markup from _lightbox.html.
 */
window.SharedLightbox = (function () {
  'use strict';

  var COMPACT_HERO_H = 78;
  var SIMILAR_BATCH_SIZE = 120;

  function clamp01(x) { return Math.max(0, Math.min(1, x)); }
  function lerp(a, b, t) { return a + (b - a) * t; }

  function highlightJson(pre) {
    var text = pre.textContent;
    var html = text.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
    html = html.replace(
      /("(?:\\.|[^"\\])*")(\s*:)|("(?:\\.|[^"\\])*")|(-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)|(\btrue\b|\bfalse\b)|(\bnull\b)/g,
      function (m, key, colon, str, num, bool, nil) {
        if (key && colon) return '<span class="json-key">' + key + '</span>' + colon;
        if (str)  return '<span class="json-string">' + str + '</span>';
        if (num)  return '<span class="json-number">' + num + '</span>';
        if (bool) return '<span class="json-bool">' + bool + '</span>';
        if (nil)  return '<span class="json-null">' + nil + '</span>';
        return m;
      }
    );
    pre.innerHTML = html;
  }

  function formatDate(ts) {
    if (!ts) return '';
    var d = new Date(ts * 1000);
    return d.getFullYear() + '-'
      + String(d.getMonth() + 1).padStart(2, '0') + '-'
      + String(d.getDate()).padStart(2, '0');
  }

  function formatBytes(n) {
    if (!n) return '\u2014';
    if (n < 1024) return n + ' B';
    if (n < 1024 * 1024) return (n / 1024).toFixed(0) + ' KB';
    return (n / (1024 * 1024)).toFixed(1) + ' MB';
  }

  function buildParsedParamsTable(rows) {
    var tbl = document.createElement('table');
    tbl.className = 'lb-detail-table lb-pnginfo-table';
    (rows || []).forEach(function (row) {
      var tr = document.createElement('tr');
      if (row.key === 'Prompt' || row.key === 'Negative prompt') {
        tr.className = 'lb-pnginfo-prompt-row';
        var td = document.createElement('td');
        td.colSpan = 2;
        var lbl = document.createElement('div');
        lbl.className = 'lb-pnginfo-prompt-label';
        lbl.textContent = row.key;
        var val = document.createElement('div');
        val.className = 'lb-pnginfo-prompt-val';
        val.textContent = row.value;
        td.appendChild(lbl);
        td.appendChild(val);
        tr.appendChild(td);
      } else {
        var tdK = document.createElement('td');
        tdK.textContent = row.key;
        var tdV = document.createElement('td');
        tdV.textContent = row.value;
        tr.appendChild(tdK);
        tr.appendChild(tdV);
      }
      tbl.appendChild(tr);
    });
    return tbl;
  }

  function init(opts) {
    var options       = opts || {};
    var gridEl        = options.gridEl || null;
    var cardSelector  = options.cardSelector || '[data-lb-id]';
    var onNextPage    = options.onNextPage || null;
    var stepCard      = options.stepCard || null;
    var formatCounter = options.formatCounter || null;
    var onOpenCb      = options.onOpen || null;
    var onCloseCb     = options.onClose || null;
    var standaloneCfg = options.standalone || null;

    var lightbox       = document.getElementById('lightbox');
    var stageWrap      = document.getElementById('lb-stage-wrap');
    var scroller       = document.getElementById('lb-scroll');
    var heroSpacer     = document.getElementById('lb-hero-spacer');
    var heroOverlay    = document.getElementById('lb-hero-overlay');
    var heroArt        = document.getElementById('lb-hero-art');
    var heroCompact    = document.getElementById('lb-hero-compact');
    var heroFooter     = document.getElementById('lb-footer');
    var stackBar       = document.getElementById('lb-stack-bar');
    var lbImg          = document.getElementById('lb-img');
    var lbCounter      = document.getElementById('lb-counter');
    var lbDetails      = document.getElementById('lb-details');
    var lbPrevBtn      = document.getElementById('lb-prev');
    var lbNextBtn      = document.getElementById('lb-next');
    var lbCloseBtn     = document.getElementById('lb-close');
    var lbZoomPill     = document.getElementById('lb-zoom-pill');
    var lbExpandHero   = document.getElementById('lb-expand-hero');
    var lbOpenSimilar  = document.getElementById('lb-open-similar');

    var mltPanel       = document.getElementById('mlt-panel');
    var mltGrid        = document.getElementById('mlt-grid');
    var mltStatus      = document.getElementById('mlt-status');
    var mltClipOpts    = document.getElementById('mlt-clip-opts');
    var mltPhashOpts   = document.getElementById('mlt-phash-opts');
    var mltCosInp      = document.getElementById('mlt-clip-threshold');
    var mltAngInp      = document.getElementById('mlt-clip-angle');
    var mltPhashInp    = document.getElementById('mlt-phash-threshold');
    var mltGridLink    = document.getElementById('lb-similar-in-grid');

    if (!lightbox || !lbImg || !lbDetails) return {};

    var isStandalone = !!standaloneCfg || lightbox.classList.contains('lb-standalone');
    var isOpen = isStandalone;
    var stack = [];
    var lbActiveTab = 'scores';
    var lbDetailAbort = null;
    var similarAbort = null;
    var similarDebounce = null;

    var mltMethod = 'clip';
    var mltSort = 'score';
    var mltSortedResults = [];
    var mltRenderedCount = 0;

    // Stage layout metrics
    var stageW = 720;
    var stageH = 560;
    var lastProgress = 0;
    var suppressScrollSave = false;

    // Zoom & pan state
    var zoomed = false;
    var zoomScale = 1;
    var panX = 0;
    var panY = 0;
    var isPanning = false;
    var didDragPan = false;
    var panStartX = 0;
    var panStartY = 0;
    var panOriginX = 0;
    var panOriginY = 0;

    var faceOverlay = window.FaceOverlay ? window.FaceOverlay.attach(lbImg) : null;

    function getCards() {
      var root = gridEl || document;
      return Array.from(root.querySelectorAll(cardSelector));
    }

    function curFrame() {
      return stack.length ? stack[stack.length - 1] : null;
    }

    function isEmbeddingMethod(method) {
      return method === 'clip' || method === 'siglip2';
    }

    function currentThreshold() {
      if (mltMethod === 'phash') {
        return mltPhashInp ? (parseInt(mltPhashInp.value, 10) || 20) : 20;
      }
      var fallback = mltMethod === 'siglip2' ? 0.90 : 0.85;
      var v = mltCosInp ? parseFloat(mltCosInp.value) : NaN;
      return Number.isFinite(v) ? v : fallback;
    }

    function syncAngleFromCosine(cosVal) {
      if (!mltAngInp || !Number.isFinite(cosVal)) return;
      var clamped = Math.max(-1, Math.min(1, cosVal));
      mltAngInp.value = Math.acos(clamped).toFixed(3);
    }

    function syncCosineFromAngle(angleVal) {
      if (!mltCosInp || !Number.isFinite(angleVal)) return;
      var clamped = Math.max(0, Math.min(Math.PI, angleVal));
      mltCosInp.value = Math.cos(clamped).toFixed(3);
    }

    function applyEmbeddingDefaults(method) {
      var cosDefault = method === 'siglip2' ? 0.90 : 0.85;
      if (mltCosInp) mltCosInp.value = cosDefault.toFixed(2);
      syncAngleFromCosine(cosDefault);
    }

    function syncStageDimensions() {
      if (!stageWrap || !scroller || !heroSpacer || !heroOverlay) return;
      stageH = Math.max(280, stageWrap.clientHeight || 560);
      var scrollbarW = Math.max(0, scroller.offsetWidth - scroller.clientWidth);
      stageW = Math.max(240, scroller.clientWidth || 720);
      heroSpacer.style.height = stageH + 'px';
      heroOverlay.style.right = scrollbarW + 'px';
    }

    function getCollapseRange() {
      return Math.max(100, stageH - COMPACT_HERO_H);
    }

    function applyZoomTransform() {
      if (!zoomed) {
        lbImg.style.transform = '';
      } else {
        lbImg.style.transform =
          'translate(' + panX.toFixed(1) + 'px, ' + panY.toFixed(1) + 'px) scale(' + zoomScale.toFixed(3) + ')';
      }
      if (lbZoomPill) {
        lbZoomPill.hidden = !zoomed;
        if (zoomed) {
          lbZoomPill.textContent = 'Zoom ' + zoomScale.toFixed(1) + '\u00d7 \u00b7 Scroll to zoom \u00b7 Drag to pan \u00b7 Esc to reset';
        }
      }
    }

    function setZoomMode(active, initialScale) {
      zoomed = !!active;
      if (zoomed) {
        if (scroller && scroller.scrollTop > 0) scroller.scrollTop = 0;
        zoomScale = initialScale || 2.0;
        panX = 0;
        panY = 0;
      } else {
        zoomScale = 1;
        panX = 0;
        panY = 0;
        isPanning = false;
        if (heroArt) heroArt.classList.remove('grabbing');
      }
      if (scroller) scroller.classList.toggle('is-zoomed', zoomed);
      if (heroOverlay) heroOverlay.classList.toggle('is-zoomed', zoomed);
      if (heroArt) heroArt.classList.toggle('is-zoomed', zoomed);
      applyZoomTransform();
      updateScrollLayout();
    }

    function hasNavArrows() {
      var frame = curFrame();
      if (!frame || frame.externalFile) return false;
      if (stack.length > 1) {
        return !!(frame.siblings && frame.siblings.length > 1);
      }
      return !isStandalone && getCards().length > 1;
    }

    // ── Pure read-only scroll projection (NEVER mutates scroller scrollHeight) ─
    function updateScrollLayout() {
      if (!isOpen || !stageWrap || !scroller || !heroOverlay || !heroArt) return;
      var frame = curFrame();
      var st = zoomed ? 0 : scroller.scrollTop;
      if (frame && !suppressScrollSave) frame.scrollTop = st;

      var range = getCollapseRange();
      var p = zoomed ? 0 : clamp01(st / range);
      lastProgress = p;

      var heroH = zoomed ? stageH : Math.max(COMPACT_HERO_H, stageH - st);
      heroOverlay.style.height = heroH + 'px';
      heroOverlay.classList.toggle('is-compact', !zoomed && p >= 0.98);

      if (zoomed) {
        heroArt.style.left = '0px';
        heroArt.style.top = '0px';
        heroArt.style.width = stageW + 'px';
        heroArt.style.height = stageH + 'px';
        heroArt.classList.remove('is-scrolled');
      } else {
        var footerReserve = 52;
        var padX = hasNavArrows() ? 56 : 20;
        var padTop = 14;
        var availW = Math.max(120, stageW - padX * 2);
        var availH = Math.max(120, stageH - footerReserve - padTop);

        var natW = lbImg.naturalWidth || 0;
        var natH = lbImg.naturalHeight || 0;
        var fullW, fullH, endW, endH;
        var thumbSlot = 56;
        if (natW > 0 && natH > 0) {
          var fitScale = Math.min(availW / natW, availH / natH);
          // Match natural sizing for small images while filling stage for normal photos
          if (natW < availW && natH < availH) {
            fitScale = Math.min(1, fitScale);
          }
          fullW = Math.max(48, natW * fitScale);
          fullH = Math.max(48, natH * fitScale);
          var cScale = Math.min(thumbSlot / natW, thumbSlot / natH);
          endW = Math.max(24, natW * cScale);
          endH = Math.max(24, natH * cScale);
        } else {
          fullW = availW;
          fullH = availH;
          endW = thumbSlot;
          endH = thumbSlot;
        }

        var startX = (stageW - fullW) / 2;
        var startY = padTop + (availH - fullH) / 2;
        var endX = 14 + (thumbSlot - endW) / 2;
        var endY = (COMPACT_HERO_H - endH) / 2;

        heroArt.style.width = lerp(fullW, endW, p).toFixed(1) + 'px';
        heroArt.style.height = lerp(fullH, endH, p).toFixed(1) + 'px';
        heroArt.style.left = lerp(startX, endX, p).toFixed(1) + 'px';
        heroArt.style.top = lerp(startY, endY, p).toFixed(1) + 'px';
        heroArt.classList.toggle('is-scrolled', p > 0.15);
      }

      if (heroFooter) {
        var footerOp = zoomed ? 0 : clamp01(1 - p / 0.28);
        heroFooter.style.opacity = footerOp.toFixed(2);
        heroFooter.style.visibility = footerOp < 0.02 ? 'hidden' : 'visible';
      }

      var showNav = hasNavArrows() && !zoomed;
      var navOp = showNav ? clamp01(1 - p / 0.22) : 0;
      if (lbPrevBtn) {
        lbPrevBtn.style.display = showNav ? '' : 'none';
        lbPrevBtn.style.opacity = navOp.toFixed(2);
        lbPrevBtn.style.visibility = navOp < 0.02 ? 'hidden' : 'visible';
      }
      if (lbNextBtn) {
        lbNextBtn.style.display = showNav ? '' : 'none';
        lbNextBtn.style.opacity = navOp.toFixed(2);
        lbNextBtn.style.visibility = navOp < 0.02 ? 'hidden' : 'visible';
      }

      if (heroCompact) {
        var compactOp = zoomed ? 0 : clamp01((p - 0.8) / 0.2);
        heroCompact.style.opacity = compactOp.toFixed(2);
        heroCompact.style.pointerEvents = compactOp > 0.35 ? 'auto' : 'none';
      }

      // Keep face overlay cleanly aligned when at top & unzoomed; hide while shrunk/zoomed.
      if (faceOverlay) {
        if (zoomed || p > 0.05) {
          faceOverlay.setVisible(false);
        } else if (lbActiveTab === 'faces') {
          faceOverlay.setVisible(true);
          if (typeof faceOverlay.sync === 'function') faceOverlay.sync();
        }
      }

      // Lazy-trigger Similar load on first scroll down
      if (frame && !frame.similarRequested && st > 12) {
        loadSimilarForCurrentFrame();
      }

      // Progressive chunked append when scrolling deep into hundreds of similar matches
      if (mltRenderedCount < mltSortedResults.length) {
        var remaining = scroller.scrollHeight - (scroller.scrollTop + scroller.clientHeight);
        if (remaining < 700) {
          appendMoreSimilarCards();
        }
      }
    }

    // ── Stack / Breadcrumb Bar ────────────────────────────────────────────
    function renderStackBar() {
      if (!stackBar) return;
      stackBar.innerHTML = '';
      var showBack = stack.length > 1 || isStandalone;
      if (showBack) {
        var backBtn = document.createElement('button');
        backBtn.type = 'button';
        backBtn.className = 'lb-stack-back';
        backBtn.textContent = '\u2190 Back';
        backBtn.onclick = function () {
          if (stack.length > 1) {
            popStack();
          } else {
            lbClose();
          }
        };
        stackBar.appendChild(backBtn);
      }

      stack.forEach(function (entry, idx) {
        if (idx > 0 || showBack) {
          var sep = document.createElement('span');
          sep.className = 'lb-stack-sep';
          sep.textContent = idx === 0 ? '' : '\u203a';
          if (idx > 0) stackBar.appendChild(sep);
        }
        var isLast = idx === stack.length - 1;
        var crumb = document.createElement('button');
        crumb.type = 'button';
        crumb.className = 'lb-stack-crumb' + (isLast ? ' lb-stack-crumb--current' : '');
        crumb.textContent = entry.title || (entry.assetId ? ('Asset #' + entry.assetId) : 'Uploaded image');
        crumb.title = crumb.textContent;
        if (!isLast) {
          crumb.onclick = function () {
            if (stack.length <= idx + 1) return;
            stack = stack.slice(0, idx + 1);
            activateCurrentFrame(true);
          };
        }
        stackBar.appendChild(crumb);
      });
    }

    // ── Similar ("More like this") Panel ──────────────────────────────────
    function updateSimilarGridLink() {
      if (!mltGridLink) return;
      var frame = curFrame();
      if (!frame || !frame.assetId || frame.externalFile) {
        mltGridLink.style.display = 'none';
        return;
      }
      var thr = currentThreshold();
      mltGridLink.href = '/assets?similar_to=' + encodeURIComponent(frame.assetId)
        + '&similar_method=' + encodeURIComponent(mltMethod)
        + '&similar_threshold=' + encodeURIComponent(thr);
      mltGridLink.style.display = '';
    }

    function scoreBadgeText(item, method) {
      if (method === 'phash') return item.score + ' bits';
      return 'sim=' + Number(item.score).toFixed(3);
    }

    function createSimilarCard(item, idxInSorted) {
      var card = document.createElement('a');
      card.className = 'mlt-card';
      card.href = '/assets/' + item.asset_id;
      card.dataset.lbId = String(item.asset_id);

      var thumbWrap = document.createElement('div');
      thumbWrap.className = 'mlt-thumb-wrap';

      var img = document.createElement('img');
      img.className = 'mlt-thumb';
      img.src = '/thumbs/' + item.asset_id;
      img.alt = item.filename || '';
      img.loading = 'lazy';
      img.decoding = 'async';

      var placeholder = document.createElement('div');
      placeholder.className = 'mlt-thumb-placeholder';
      placeholder.style.display = 'none';
      placeholder.textContent = '\ud83d\uddbc';
      img.onerror = function () {
        img.style.display = 'none';
        placeholder.style.display = 'flex';
      };

      var scoreBadge = document.createElement('span');
      scoreBadge.className = 'mlt-score';
      scoreBadge.title = mltMethod === 'phash' ? 'Hamming distance (bits)' : 'Cosine similarity';
      scoreBadge.textContent = scoreBadgeText(item, mltMethod);

      thumbWrap.appendChild(img);
      thumbWrap.appendChild(placeholder);
      thumbWrap.appendChild(scoreBadge);

      var body = document.createElement('div');
      body.className = 'mlt-body';
      var dateStr = formatDate(item.taken_at);
      body.title = item.filename || '';
      body.textContent = dateStr ? (dateStr + ' \u00b7 ' + (item.filename || '')) : (item.filename || '');

      card.appendChild(thumbWrap);
      card.appendChild(body);

      card.addEventListener('click', function (e) {
        // Allow Ctrl/Cmd/middle click to open in new tab normally
        if (e.ctrlKey || e.metaKey || e.shiftKey || e.button === 1) return;
        e.preventDefault();
        pushSimilarFrame(item, idxInSorted);
      });

      return card;
    }

    function appendMoreSimilarCards() {
      if (!mltGrid) return;
      var end = Math.min(mltSortedResults.length, mltRenderedCount + SIMILAR_BATCH_SIZE);
      if (end <= mltRenderedCount) return;
      var frag = document.createDocumentFragment();
      for (var i = mltRenderedCount; i < end; i++) {
        frag.appendChild(createSimilarCard(mltSortedResults[i], i));
      }
      mltGrid.appendChild(frag);
      mltRenderedCount = end;
    }

    function renderSimilarResults(rawResults, statusText, isError) {
      if (!mltGrid || !mltStatus) return;
      mltGrid.innerHTML = '';
      mltRenderedCount = 0;
      mltSortedResults = [];

      if (statusText != null) {
        mltStatus.textContent = statusText;
        mltStatus.className = 'mlt-status' + (isError ? ' mlt-error' : '');
      }

      if (!rawResults || !rawResults.length) {
        if (statusText == null) {
          mltStatus.textContent = 'No similar photos found at this threshold. Try relaxing it.';
          mltStatus.className = 'mlt-status';
        }
        return;
      }

      var sorted = rawResults.slice();
      if (mltSort === 'time') {
        sorted.sort(function (a, b) {
          var ta = a.taken_at != null ? a.taken_at : 0;
          var tb = b.taken_at != null ? b.taken_at : 0;
          return tb - ta;
        });
      }
      mltSortedResults = sorted;
      mltStatus.textContent = sorted.length.toLocaleString() + ' similar photo'
        + (sorted.length === 1 ? '' : 's') + ' found.';
      mltStatus.className = 'mlt-status';
      appendMoreSimilarCards();
    }

    function syncSimilarControlUi() {
      if (!mltPanel) return;
      mltPanel.querySelectorAll('.mlt-tab-btn[data-role="method"]').forEach(function (b) {
        b.classList.toggle('active', b.dataset.value === mltMethod);
      });
      mltPanel.querySelectorAll('.mlt-tab-btn[data-role="sort"]').forEach(function (b) {
        b.classList.toggle('active', b.dataset.value === mltSort);
      });
      if (mltPhashOpts) mltPhashOpts.style.display = mltMethod === 'phash' ? '' : 'none';
      if (mltClipOpts) mltClipOpts.style.display = isEmbeddingMethod(mltMethod) ? '' : 'none';
      updateSimilarGridLink();
    }

    function loadSimilarForCurrentFrame(forceReload) {
      var frame = curFrame();
      if (!frame || !mltPanel || !mltStatus || !mltGrid) return;

      var cacheKey = mltMethod + '|' + currentThreshold();
      if (!forceReload && frame.similarCache && frame.similarCache.key === cacheKey) {
        frame.similarRequested = true;
        renderSimilarResults(
          frame.similarCache.results,
          frame.similarCache.statusText,
          frame.similarCache.isError
        );
        updateSimilarGridLink();
        return;
      }

      if (similarAbort) { similarAbort.abort(); similarAbort = null; }
      frame.similarRequested = true;
      updateSimilarGridLink();

      mltStatus.textContent = 'Loading similar photos\u2026';
      mltStatus.className = 'mlt-status';
      mltGrid.innerHTML = '';
      mltSortedResults = [];
      mltRenderedCount = 0;

      similarAbort = new AbortController();
      var signal = similarAbort.signal;
      var reqFrame = frame;
      var reqMethod = mltMethod;
      var thr = currentThreshold();
      var qs = '?method=' + encodeURIComponent(reqMethod)
        + '&metric=cosine'
        + '&threshold=' + encodeURIComponent(thr);

      var promise;
      if (frame.externalFile) {
        var fd = new FormData();
        fd.append('file', frame.externalFile);
        promise = fetch('/api/search-by-image' + qs, { method: 'POST', body: fd, signal: signal });
      } else {
        promise = fetch('/api/assets/' + frame.assetId + '/similar' + qs, { signal: signal });
      }

      promise
        .then(function (r) {
          if (!r.ok) throw new Error('HTTP ' + r.status);
          return r.json();
        })
        .then(function (data) {
          if (curFrame() !== reqFrame) return;
          var statusText = null;
          var isError = false;
          var results = [];
          if (data.error === 'no_embedding') {
            statusText = reqMethod === 'siglip2'
              ? 'No SigLIP 2 embedding found. Run Rescan on the Jobs page first.'
              : 'No CLIP embedding found. Run indexing or Rescan first.';
          } else if (data.error === 'no_phash') {
            statusText = 'No perceptual hash found. Run the Index job first.';
          } else if (data.error) {
            statusText = data.error;
            isError = true;
          } else {
            results = data.results || [];
          }
          reqFrame.similarCache = {
            key: cacheKey,
            results: results,
            statusText: statusText,
            isError: isError,
          };
          renderSimilarResults(results, statusText, isError);
        })
        .catch(function (err) {
          if (err && err.name === 'AbortError') return;
          if (curFrame() !== reqFrame) return;
          renderSimilarResults([], 'Failed to load similar photos.', true);
        });
    }

    function scheduleSimilarLoad() {
      clearTimeout(similarDebounce);
      similarDebounce = setTimeout(function () {
        loadSimilarForCurrentFrame(true);
      }, 350);
    }

    // ── Detail Sidebar Hydration ──────────────────────────────────────────
    function lbLoadClipWords(panel) {
      if (window.FaceOverlay && window.FaceOverlay.loadTagClouds) {
        window.FaceOverlay.loadTagClouds(panel, lbDetailAbort ? lbDetailAbort.signal : null);
      }
    }

    var SCORE_TREE_STORAGE_KEY = 'takeout-rater-score-tree-v1';

    function loadScoreTreeState() {
      try {
        var raw = localStorage.getItem(SCORE_TREE_STORAGE_KEY);
        if (raw) {
          var parsed = JSON.parse(raw);
          if (parsed && typeof parsed === 'object') return parsed;
        }
      } catch (e) { /* ignore storage errors */ }
      return {};
    }

    function saveScoreTreeState(state) {
      try {
        localStorage.setItem(SCORE_TREE_STORAGE_KEY, JSON.stringify(state));
      } catch (e) { /* ignore storage errors */ }
    }

    function initScoreTree(container) {
      var panel = container.querySelector('[data-panel="scores"]');
      if (!panel) return;
      var branches = Array.prototype.slice.call(panel.querySelectorAll('details.st-branch[data-node-key]'));
      if (!branches.length) return;

      var state = loadScoreTreeState();

      branches.forEach(function (det) {
        var key = det.dataset.nodeKey;
        var wantOpen = Object.prototype.hasOwnProperty.call(state, key)
          ? !!state[key]
          : (det.dataset.defaultOpen === '1');
        det.open = wantOpen;
        det._stLastOpen = wantOpen;

        det.addEventListener('toggle', function () {
          var isOpenNow = !!det.open;
          if (isOpenNow === det._stLastOpen) return;
          det._stLastOpen = isOpenNow;
          var cur = loadScoreTreeState();
          cur[key] = isOpenNow;
          saveScoreTreeState(cur);
        });
      });

      panel.querySelectorAll('[data-st-action]').forEach(function (btn) {
        btn.addEventListener('click', function () {
          var action = btn.dataset.stAction;
          var cur = loadScoreTreeState();
          branches.forEach(function (det) {
            var isUnscored = det.classList.contains('st-branch--unscored');
            if (action === 'expand-all') {
              if (!isUnscored) {
                det.open = true;
                det._stLastOpen = true;
                cur[det.dataset.nodeKey] = true;
              }
            } else if (action === 'collapse-all') {
              det.open = false;
              det._stLastOpen = false;
              cur[det.dataset.nodeKey] = false;
            }
          });
          saveScoreTreeState(cur);
        });
      });
    }

    function hydrateDetailDom(skipTabReset) {
      initScoreTree(lbDetails);
      lbDetails.querySelectorAll('.json-highlight').forEach(highlightJson);

      lbDetails.querySelectorAll('.lb-phash-canvas[data-phash]').forEach(function (canvas) {
        if (window.FaceOverlay) window.FaceOverlay.drawPhashCanvas(canvas);
      });

      if (window.FaceOverlay) {
        window.FaceOverlay.loadEmbedCanvas(lbDetails, lbDetailAbort ? lbDetailAbort.signal : null);
      }

      if (faceOverlay) {
        faceOverlay.bindPanel(lbDetails.querySelector('[data-panel="faces"]'));
      }

      function activateTab(tabName) {
        if (!lbDetails.querySelector('.lb-tab-btn[data-tab="' + tabName + '"]')) {
          tabName = 'scores';
        }
        lbActiveTab = tabName;
        lbDetails.querySelectorAll('.lb-tab-btn').forEach(function (b) {
          var active = b.dataset.tab === tabName;
          b.classList.toggle('active', active);
          b.setAttribute('aria-selected', active ? 'true' : 'false');
        });
        lbDetails.querySelectorAll('.lb-tab-panel').forEach(function (p) {
          p.classList.toggle('active', p.dataset.panel === tabName);
        });
        if (faceOverlay) {
          faceOverlay.setVisible(tabName === 'faces' && !zoomed && lastProgress <= 0.05);
        }
        if (tabName === 'clip') {
          var panel = lbDetails.querySelector('[data-panel="clip"]');
          if (panel && !panel.dataset.loaded && !panel.dataset.loading) {
            lbLoadClipWords(panel);
          }
        }
      }

      lbDetails.querySelectorAll('.lb-tab-btn').forEach(function (btn) {
        btn.addEventListener('click', function () {
          activateTab(btn.dataset.tab);
        });
      });

      if (!skipTabReset) {
        activateTab(lbActiveTab);
      }
    }

    function loadDetails(assetId) {
      if (lbDetailAbort) lbDetailAbort.abort();
      if (faceOverlay) faceOverlay.clear();
      lbDetailAbort = new AbortController();
      lbDetails.innerHTML = '<div class="lb-details-loading">Loading\u2026</div>';
      fetch('/assets/' + assetId + '?partial=1', { signal: lbDetailAbort.signal })
        .then(function (r) {
          if (!r.ok) throw new Error('HTTP ' + r.status);
          return r.text();
        })
        .then(function (html) {
          lbDetails.innerHTML = html;
          hydrateDetailDom(false);
        })
        .catch(function (err) {
          if (err && err.name !== 'AbortError') {
            lbDetails.innerHTML = '<div class="lb-details-loading">Could not load details.</div>';
          }
        });
    }

    function renderExternalDetails(file, data) {
      var inner = document.createElement('div');
      inner.className = 'lb-detail-inner';

      var h2 = document.createElement('h2');
      h2.className = 'lb-detail-title';
      h2.textContent = file.name || 'Uploaded image';
      inner.appendChild(h2);

      var tbl = document.createElement('table');
      tbl.className = 'lb-detail-table';
      var rows = [
        ['Source', 'External upload (not saved to library)'],
        ['Type', file.type || '\u2014'],
        ['Size', formatBytes(file.size)],
      ];
      rows.forEach(function (r) {
        var tr = document.createElement('tr');
        var td1 = document.createElement('td'); td1.textContent = r[0];
        var td2 = document.createElement('td'); td2.textContent = r[1];
        tr.appendChild(td1); tr.appendChild(td2);
        tbl.appendChild(tr);
      });
      if (data.phash) {
        var trP = document.createElement('tr');
        var tdPk = document.createElement('td'); tdPk.textContent = 'pHash';
        var tdPv = document.createElement('td');
        var wrap = document.createElement('div'); wrap.className = 'lb-phash-inline';
        var canvas = document.createElement('canvas');
        canvas.className = 'lb-phash-canvas';
        canvas.width = 48; canvas.height = 48;
        canvas.dataset.phash = data.phash;
        var hexEl = document.createElement('div');
        hexEl.className = 'lb-phash-hex';
        hexEl.textContent = window.FaceOverlay ? window.FaceOverlay.formatPhashLines(data.phash) : data.phash;
        wrap.appendChild(canvas);
        wrap.appendChild(hexEl);
        tdPv.appendChild(wrap);
        trP.appendChild(tdPk); trP.appendChild(tdPv);
        tbl.appendChild(trP);
      }
      inner.appendChild(tbl);

      // Tabs: EXIF (if present), PNGInfo (if present), Tags (CLIP)
      var tabsWrap = document.createElement('div');
      tabsWrap.className = 'lb-info-tabs';
      var tabBar = document.createElement('div');
      tabBar.className = 'lb-tab-bar';
      tabBar.setAttribute('role', 'tablist');
      tabsWrap.appendChild(tabBar);

      var firstTab = null;
      function addTab(key, label, panelEl) {
        if (!firstTab) firstTab = key;
        var btn = document.createElement('button');
        btn.type = 'button';
        btn.className = 'lb-tab-btn';
        btn.setAttribute('role', 'tab');
        btn.dataset.tab = key;
        btn.textContent = label;
        tabBar.appendChild(btn);
        panelEl.className = 'lb-tab-panel';
        panelEl.dataset.panel = key;
        tabsWrap.appendChild(panelEl);
      }

      if (data.exif) {
        var exifPanel = document.createElement('div');
        var pre = document.createElement('pre');
        pre.className = 'lb-sidecar-pre lb-exif-pre json-highlight';
        pre.textContent = data.exif;
        exifPanel.appendChild(pre);
        if (data.exif_parsed_params && data.exif_parsed_params.length) {
          exifPanel.classList.add('has-parsed-params');
          data.exif_parsed_params.forEach(function (entry) {
            var ew = document.createElement('div');
            ew.className = 'lb-pnginfo-entry';
            ew.style.marginTop = '0.65rem';
            var eh = document.createElement('div');
            eh.className = 'lb-pnginfo-head';
            var ek = document.createElement('div');
            ek.className = 'lb-pnginfo-key';
            ek.textContent = entry.source;
            eh.appendChild(ek);
            ew.appendChild(eh);
            ew.appendChild(buildParsedParamsTable(entry.rows));
            exifPanel.appendChild(ew);
          });
        }
        addTab('exif', 'EXIF', exifPanel);
      }

      if (data.pnginfo && data.pnginfo.length) {
        var pngPanel = document.createElement('div');
        data.pnginfo.forEach(function (entry, idx) {
          var pw = document.createElement('div');
          pw.className = 'lb-pnginfo-entry';
          if (idx > 0) pw.style.marginTop = '0.65rem';
          var ph = document.createElement('div');
          ph.className = 'lb-pnginfo-head';
          var pk = document.createElement('div');
          pk.className = 'lb-pnginfo-key';
          pk.textContent = entry.key;
          ph.appendChild(pk);
          if (entry.parsed_params && entry.parsed_params.length) {
            var rawBtn = document.createElement('button');
            rawBtn.type = 'button';
            rawBtn.className = 'lb-pnginfo-raw-toggle';
            rawBtn.setAttribute('data-pnginfo-raw-toggle', '');
            rawBtn.setAttribute('aria-expanded', 'false');
            rawBtn.textContent = 'Raw';
            ph.appendChild(rawBtn);
            pw.appendChild(ph);
            pw.appendChild(buildParsedParamsTable(entry.parsed_params));
            var rawPre = document.createElement('pre');
            rawPre.className = 'lb-sidecar-pre lb-exif-pre lb-pnginfo-raw';
            rawPre.hidden = true;
            rawPre.textContent = entry.value;
            pw.appendChild(rawPre);
          } else {
            pw.appendChild(ph);
            var pPre = document.createElement('pre');
            pPre.className = 'lb-sidecar-pre lb-exif-pre' + (entry.is_json ? ' json-highlight' : '');
            pPre.textContent = entry.value;
            pw.appendChild(pPre);
          }
          pngPanel.appendChild(pw);
        });
        addTab('pnginfo', 'PNGInfo', pngPanel);
      }

      var clipPanel = document.createElement('div');
      clipPanel.dataset.loaded = '1';
      if (data.clip_embedding && data.clip_embedding.length) {
        var embWrap = document.createElement('div');
        embWrap.className = 'lb-embed-wrap';
        var embLabel = document.createElement('div');
        embLabel.className = 'lb-embed-label';
        embLabel.textContent = 'CLIP image embedding';
        var embCanvas = document.createElement('canvas');
        embCanvas.className = 'lb-embed-canvas';
        embCanvas.width = 128; embCanvas.height = 96;
        embWrap.appendChild(embLabel);
        embWrap.appendChild(embCanvas);
        clipPanel.appendChild(embWrap);
        if (window.FaceOverlay) {
          window.FaceOverlay.drawEmbedCanvas(embCanvas, data.clip_embedding, data.clip_embedding_raw);
        }
      }
      if (data.clip_words && data.clip_words.length) {
        var maxScore = data.clip_words[0].score || 1;
        var cloud = document.createElement('div');
        cloud.className = 'lb-clip-cloud';
        data.clip_words.forEach(function (w) {
          var tag = document.createElement('span');
          tag.className = 'lb-clip-tag' + (w.user_tag ? ' lb-clip-tag--user' : '');
          var rel = w.score / maxScore;
          tag.style.opacity = (0.4 + 0.6 * rel).toFixed(2);
          tag.style.fontSize = (0.65 + 0.3 * rel).toFixed(2) + 'rem';
          tag.title = (w.user_tag ? 'custom tag \u2014 ' : '') + 'score: ' + w.score.toFixed(4);
          tag.textContent = w.word;
          cloud.appendChild(tag);
        });
        clipPanel.appendChild(cloud);
      } else {
        var note = document.createElement('p');
        note.className = 'lb-empty-note';
        note.textContent = data.clip_words === null ? 'CLIP model not available.' : 'No CLIP tags found.';
        clipPanel.appendChild(note);
      }
      addTab('clip', 'Tags', clipPanel);

      inner.appendChild(tabsWrap);
      lbDetails.innerHTML = '';
      lbDetails.appendChild(inner);
      lbActiveTab = firstTab || 'clip';
      hydrateDetailDom(false);
    }

    function loadExternalDetails(file) {
      if (lbDetailAbort) lbDetailAbort.abort();
      if (faceOverlay) faceOverlay.clear();
      lbDetailAbort = new AbortController();
      lbDetails.innerHTML = '<div class="lb-details-loading">Analyzing uploaded image\u2026</div>';
      var fd = new FormData();
      fd.append('file', file);
      fetch('/api/upload/analyze?top_k=30', {
        method: 'POST',
        body: fd,
        signal: lbDetailAbort.signal,
      })
        .then(function (r) {
          if (!r.ok) throw new Error('HTTP ' + r.status);
          return r.json();
        })
        .then(function (data) {
          renderExternalDetails(file, data);
        })
        .catch(function (err) {
          if (err && err.name !== 'AbortError') {
            lbDetails.innerHTML = '<div class="lb-details-loading">Could not analyze image.</div>';
          }
        });
    }

    // ── Frame Activation & Stack Navigation ──────────────────────────────
    function activateCurrentFrame(restoreScroll, skipDetailFetch) {
      var frame = curFrame();
      if (!frame) return;

      var targetScrollTop = restoreScroll ? (frame.scrollTop || 0) : 0;
      suppressScrollSave = true;
      setZoomMode(false);
      renderStackBar();

      lbImg.src = frame.src || '';
      lbImg.alt = frame.title || '';

      if (lbCounter) {
        if (frame.externalFile) {
          lbCounter.textContent = 'Uploaded image';
        } else if (stack.length > 1 && frame.siblings && frame.siblings.length) {
          lbCounter.textContent = (frame.siblingIdx + 1) + ' / ' + frame.siblings.length + ' similar';
        } else if (frame.card) {
          var cards = getCards();
          var idx = cards.indexOf(frame.card);
          lbCounter.textContent = formatCounter
            ? formatCounter(frame.card, idx, cards.length)
            : ((idx + 1) + ' / ' + cards.length);
        } else {
          lbCounter.textContent = '';
        }
      }

      if (mltPanel) mltPanel.dataset.assetId = frame.assetId ? String(frame.assetId) : '';
      syncSimilarControlUi();

      if (frame.externalFile) {
        loadExternalDetails(frame.externalFile);
      } else if (!skipDetailFetch) {
        loadDetails(frame.assetId);
      }

      // Restore or reset Similar UI
      var cacheKey = mltMethod + '|' + currentThreshold();
      if (frame.similarCache && frame.similarCache.key === cacheKey) {
        renderSimilarResults(
          frame.similarCache.results,
          frame.similarCache.statusText,
          frame.similarCache.isError
        );
      } else {
        if (mltGrid) mltGrid.innerHTML = '';
        mltSortedResults = [];
        mltRenderedCount = 0;
        if (mltStatus) {
          mltStatus.textContent = 'Scroll down to find similar photos\u2026';
          mltStatus.className = 'mlt-status';
        }
        frame.similarRequested = false;
      }

      syncStageDimensions();
      if (scroller) {
        scroller.scrollTop = targetScrollTop;
      }
      suppressScrollSave = false;
      updateScrollLayout();

      // Eagerly load similar on standalone /assets/{id}, external image, or when restored scrolled down
      if (isStandalone || frame.externalFile || (restoreScroll && targetScrollTop > 12)) {
        loadSimilarForCurrentFrame(false);
      }
    }

    function pushSimilarFrame(item, idxInSorted) {
      var parent = curFrame();
      if (parent && scroller) {
        parent.scrollTop = scroller.scrollTop;
      }
      var siblings = mltSortedResults.slice();
      stack.push({
        assetId: item.asset_id,
        title: item.filename || ('Asset #' + item.asset_id),
        src: '/image/' + item.asset_id,
        card: null,
        scrollTop: 0,
        similarRequested: false,
        similarCache: null,
        siblings: siblings,
        siblingIdx: idxInSorted,
      });
      activateCurrentFrame(false);
    }

    function popStack() {
      if (stack.length <= 1) return false;
      stack.pop();
      activateCurrentFrame(true);
      return true;
    }

    // ── Open / Close / Step ──────────────────────────────────────────────
    function openCard(card) {
      if (!card) return;
      var prev = document.querySelector('.card--active');
      if (prev) prev.classList.remove('card--active');
      card.classList.add('card--active');

      stack = [{
        assetId: parseInt(card.dataset.lbId, 10),
        title: card.dataset.lbTitle || '',
        src: card.dataset.lbSrc || ('/image/' + card.dataset.lbId),
        card: card,
        scrollTop: 0,
        similarRequested: false,
        similarCache: null,
      }];

      isOpen = true;
      lightbox.style.display = 'flex';
      lightbox.classList.add('open');
      lightbox.setAttribute('aria-hidden', 'false');
      document.body.style.overflow = 'hidden';

      if (onOpenCb) onOpenCb(card);
      activateCurrentFrame(false);
      lbImg.focus();
    }

    function openByIndex(index) {
      var cards = getCards();
      if (!cards.length) return;
      var idx = Math.max(0, Math.min(index, cards.length - 1));
      openCard(cards[idx]);
    }

    function openExternal(file, dataUrl) {
      if (!file || !dataUrl) return;
      stack = [{
        assetId: null,
        title: file.name || 'Uploaded image',
        src: dataUrl,
        card: null,
        externalFile: file,
        scrollTop: 0,
        similarRequested: false,
        similarCache: null,
      }];

      isOpen = true;
      lightbox.style.display = 'flex';
      lightbox.classList.add('open');
      lightbox.setAttribute('aria-hidden', 'false');
      document.body.style.overflow = 'hidden';
      activateCurrentFrame(false);
      lbImg.focus();
    }

    function lbClose() {
      if (isStandalone) {
        if (window.history.length > 1) {
          window.history.back();
        } else {
          window.location.href = '/assets';
        }
        return;
      }
      if (lbDetailAbort) { lbDetailAbort.abort(); lbDetailAbort = null; }
      if (similarAbort) { similarAbort.abort(); similarAbort = null; }
      if (faceOverlay) faceOverlay.clear();
      setZoomMode(false);
      var active = document.querySelector('.card--active');
      if (active) active.classList.remove('card--active');
      stack = [];
      isOpen = false;
      lightbox.style.display = 'none';
      lightbox.classList.remove('open');
      lightbox.setAttribute('aria-hidden', 'true');
      document.body.style.overflow = '';
      lbImg.src = '';
      lbDetails.innerHTML = '<div class="lb-details-loading">Loading\u2026</div>';
      if (mltGrid) mltGrid.innerHTML = '';
      if (onCloseCb) onCloseCb();
    }

    function stepDirection(dir) {
      var frame = curFrame();
      if (!frame || frame.externalFile) return;

      // Inside a pushed Similar photo: step through the parent's Similar matches
      if (stack.length > 1 && frame.siblings && frame.siblings.length > 1) {
        var nextIdx = frame.siblingIdx + dir;
        if (nextIdx < 0 || nextIdx >= frame.siblings.length) return;
        var item = frame.siblings[nextIdx];
        stack[stack.length - 1] = {
          assetId: item.asset_id,
          title: item.filename || ('Asset #' + item.asset_id),
          src: '/image/' + item.asset_id,
          card: null,
          scrollTop: 0,
          similarRequested: false,
          similarCache: null,
          siblings: frame.siblings,
          siblingIdx: nextIdx,
        };
        activateCurrentFrame(false);
        return;
      }

      if (isStandalone || !frame.card) return;

      if (stepCard) {
        stepCard(frame.card, dir, openCard);
        return;
      }

      var cards = getCards();
      var idx = cards.indexOf(frame.card);
      if (idx < 0) return;
      if (dir < 0 && idx > 0) {
        openCard(cards[idx - 1]);
      } else if (dir > 0) {
        if (idx < cards.length - 1) {
          openCard(cards[idx + 1]);
        } else if (onNextPage) {
          var prevCount = cards.length;
          onNextPage(function () {
            var updated = getCards();
            if (updated.length > prevCount) openCard(updated[prevCount]);
          });
        }
      }
    }

    // ── Event Wiring ─────────────────────────────────────────────────────
    if (lbCloseBtn) {
      lbCloseBtn.addEventListener('click', function () {
        if (zoomed) { setZoomMode(false); return; }
        lbClose();
      });
    }
    if (lbPrevBtn) lbPrevBtn.addEventListener('click', function () { stepDirection(-1); });
    if (lbNextBtn) lbNextBtn.addEventListener('click', function () { stepDirection(1); });

    if (lbOpenSimilar) {
      lbOpenSimilar.addEventListener('click', function () {
        if (zoomed) setZoomMode(false);
        loadSimilarForCurrentFrame(false);
        if (scroller) scroller.scrollTo({ top: getCollapseRange(), behavior: 'smooth' });
      });
    }
    if (lbExpandHero) {
      lbExpandHero.addEventListener('click', function () {
        if (scroller) scroller.scrollTo({ top: 0, behavior: 'smooth' });
      });
    }

    // Scroll listener (rAF-throttled, passive)
    var scrollRaf = 0;
    if (scroller) {
      scroller.addEventListener('scroll', function () {
        if (scrollRaf) return;
        scrollRaf = requestAnimationFrame(function () {
          scrollRaf = 0;
          updateScrollLayout();
        });
      }, { passive: true });
    }

    // Wheel over floating hero overlay: scrolls Similar when unzoomed, zooms when zoomed
    if (heroOverlay) {
      heroOverlay.addEventListener('wheel', function (e) {
        if (!isOpen) return;
        if (!zoomed) {
          if (!scroller) return;
          var unit = e.deltaMode === 1 ? 33 : (e.deltaMode === 2 ? stageH : 1);
          scroller.scrollTop += e.deltaY * unit;
          e.preventDefault();
          return;
        }
        e.preventDefault();
        var rect = lbImg.getBoundingClientRect();
        var mouseX = e.clientX - rect.left - rect.width / 2;
        var mouseY = e.clientY - rect.top - rect.height / 2;
        var factor = e.deltaY < 0 ? 1.15 : 1 / 1.15;
        var nextScale = Math.max(0.5, Math.min(20, zoomScale * factor));
        if (nextScale <= 1.02 && e.deltaY > 0) {
          setZoomMode(false);
          return;
        }
        panX = panX + mouseX * (1 - nextScale / zoomScale);
        panY = panY + mouseY * (1 - nextScale / zoomScale);
        zoomScale = nextScale;
        applyZoomTransform();
      }, { passive: false });
    }

    // Click / drag-pan / touch-pinch on heroArt
    if (heroArt) {
      heroArt.addEventListener('mousedown', function (e) {
        if (!zoomed || e.button !== 0) return;
        isPanning = true;
        didDragPan = false;
        panStartX = e.clientX;
        panStartY = e.clientY;
        panOriginX = panX;
        panOriginY = panY;
        heroArt.classList.add('grabbing');
        e.preventDefault();
      });

      document.addEventListener('mousemove', function (e) {
        if (!isPanning) return;
        var dx = e.clientX - panStartX;
        var dy = e.clientY - panStartY;
        if (Math.abs(dx) > 4 || Math.abs(dy) > 4) didDragPan = true;
        panX = panOriginX + dx;
        panY = panOriginY + dy;
        applyZoomTransform();
      });

      document.addEventListener('mouseup', function () {
        if (!isPanning) return;
        isPanning = false;
        heroArt.classList.remove('grabbing');
      });

      heroArt.addEventListener('click', function (e) {
        if (e.target && e.target.closest && e.target.closest('.face-box')) return;
        if (didDragPan) { didDragPan = false; return; }
        if (scroller && scroller.scrollTop > 40) {
          scroller.scrollTo({ top: 0, behavior: 'smooth' });
          return;
        }
        setZoomMode(!zoomed);
      });

      // Touch pinch-to-zoom + drag while in zoom mode
      var touches = [];
      var touchStartScale = 1;
      var touchStartPanX = 0;
      var touchStartPanY = 0;
      var touchStartMidX = 0;
      var touchStartMidY = 0;

      heroArt.addEventListener('touchstart', function (e) {
        if (!zoomed) return;
        touches = Array.from(e.touches);
        touchStartScale = zoomScale;
        touchStartPanX = panX;
        touchStartPanY = panY;
        if (touches.length === 2) {
          touchStartMidX = (touches[0].clientX + touches[1].clientX) / 2;
          touchStartMidY = (touches[0].clientY + touches[1].clientY) / 2;
        } else if (touches.length === 1) {
          panStartX = touches[0].clientX;
          panStartY = touches[0].clientY;
        }
        e.preventDefault();
      }, { passive: false });

      heroArt.addEventListener('touchmove', function (e) {
        if (!zoomed) return;
        var cur = Array.from(e.touches);
        if (cur.length === 2 && touches.length === 2) {
          var startDist = Math.hypot(
            touches[1].clientX - touches[0].clientX,
            touches[1].clientY - touches[0].clientY
          );
          var curDist = Math.hypot(
            cur[1].clientX - cur[0].clientX,
            cur[1].clientY - cur[0].clientY
          );
          if (startDist > 0) {
            zoomScale = Math.max(0.5, Math.min(20, touchStartScale * (curDist / startDist)));
            var midX = (cur[0].clientX + cur[1].clientX) / 2;
            var midY = (cur[0].clientY + cur[1].clientY) / 2;
            panX = touchStartPanX + (midX - touchStartMidX);
            panY = touchStartPanY + (midY - touchStartMidY);
            applyZoomTransform();
          }
        } else if (cur.length === 1) {
          panX = touchStartPanX + (cur[0].clientX - panStartX);
          panY = touchStartPanY + (cur[0].clientY - panStartY);
          applyZoomTransform();
        }
        e.preventDefault();
      }, { passive: false });
    }

    // Recompute exact aspect-fitted hero rect once image finishes loading
    lbImg.addEventListener('load', function () {
      updateScrollLayout();
    });

    if (typeof ResizeObserver !== 'undefined' && stageWrap) {
      var ro = new ResizeObserver(function () {
        if (!isOpen) return;
        syncStageDimensions();
        updateScrollLayout();
      });
      ro.observe(stageWrap);
    } else {
      window.addEventListener('resize', function () {
        if (!isOpen) return;
        syncStageDimensions();
        updateScrollLayout();
      }, { passive: true });
    }

    // Wire Similar panel controls
    if (mltPanel) {
      mltPanel.querySelectorAll('.mlt-tab-btn[data-role="method"]').forEach(function (btn) {
        btn.addEventListener('click', function () {
          mltMethod = btn.dataset.value || 'clip';
          if (isEmbeddingMethod(mltMethod)) applyEmbeddingDefaults(mltMethod);
          syncSimilarControlUi();
          loadSimilarForCurrentFrame(true);
        });
      });

      mltPanel.querySelectorAll('.mlt-tab-btn[data-role="sort"]').forEach(function (btn) {
        btn.addEventListener('click', function () {
          mltSort = btn.dataset.value || 'score';
          syncSimilarControlUi();
          var frame = curFrame();
          if (frame && frame.similarCache) {
            renderSimilarResults(
              frame.similarCache.results,
              frame.similarCache.statusText,
              frame.similarCache.isError
            );
          }
        });
      });
    }

    if (mltPhashInp) {
      mltPhashInp.addEventListener('input', function () {
        updateSimilarGridLink();
        scheduleSimilarLoad();
      });
    }
    if (mltCosInp) {
      mltCosInp.addEventListener('input', function () {
        syncAngleFromCosine(parseFloat(mltCosInp.value));
        updateSimilarGridLink();
        scheduleSimilarLoad();
      });
    }
    if (mltAngInp) {
      mltAngInp.addEventListener('input', function () {
        syncCosineFromAngle(parseFloat(mltAngInp.value));
        updateSimilarGridLink();
        scheduleSimilarLoad();
      });
    }

    // Grid click delegation
    if (gridEl) {
      gridEl.addEventListener('click', function (e) {
        var card = e.target.closest(cardSelector);
        if (!card) return;
        if (e.ctrlKey || e.metaKey || e.shiftKey || e.button === 1) return;
        e.preventDefault();
        openCard(card);
      });
    }

    // Keyboard shortcuts
    document.addEventListener('keydown', function (e) {
      if (!isOpen) return;
      var tag = e.target && e.target.tagName ? e.target.tagName.toUpperCase() : '';
      var inInput = tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT';

      if (e.key === 'Escape') {
        e.preventDefault();
        e.stopImmediatePropagation();
        if (zoomed) {
          setZoomMode(false);
        } else if (stack.length > 1) {
          popStack();
        } else {
          lbClose();
        }
        return;
      }

      if (inInput) return;

      if (e.key === 'ArrowLeft' && (!scroller || scroller.scrollTop < 40) && !zoomed) {
        e.preventDefault();
        stepDirection(-1);
      } else if (e.key === 'ArrowRight' && (!scroller || scroller.scrollTop < 40) && !zoomed) {
        e.preventDefault();
        stepDirection(1);
      } else if ((e.key === 'z' || e.key === 'Z') && !e.ctrlKey && !e.metaKey && !e.altKey) {
        e.preventDefault();
        setZoomMode(!zoomed);
      }
    });

    // Boot standalone mode (/assets/{id}) immediately using SSR detail_partial.html
    if (isStandalone) {
      var assetId = standaloneCfg && standaloneCfg.assetId
        ? standaloneCfg.assetId
        : parseInt(lightbox.dataset.standaloneAssetId || '0', 10);
      var title = (standaloneCfg && standaloneCfg.title) || lbImg.getAttribute('alt') || '';
      var src = (standaloneCfg && standaloneCfg.src) || lbImg.getAttribute('src') || ('/image/' + assetId);
      stack = [{
        assetId: assetId,
        title: title,
        src: src,
        card: null,
        scrollTop: 0,
        similarRequested: false,
        similarCache: null,
      }];
      hydrateDetailDom(false);
      activateCurrentFrame(false, true);
    }

    return {
      open: openByIndex,
      openCard: openCard,
      openExternal: openExternal,
      close: lbClose,
      isOpen: function () { return isOpen; },
    };
  }

  return { init: init };
})();
