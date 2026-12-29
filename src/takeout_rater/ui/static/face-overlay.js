/**
 * Shared face bounding-box overlay, pHash canvas, and CLIP embedding helpers
 * for both the full-page detail view (detail.html) and all lightbox views
 * (lightbox.js and browse.html).
 */
window.FaceOverlay = (function () {
  'use strict';

  var _styleInjected = false;

  function ensureStyles() {
    if (_styleInjected) return;
    _styleInjected = true;
    var style = document.createElement('style');
    style.id = 'face-overlay-styles';
    style.textContent = [
      '.face-overlay {',
      '  position: absolute;',
      '  pointer-events: none;',
      '  z-index: 3;',
      '  display: none;',
      '  overflow: visible;',
      '}',
      '.face-overlay.face-overlay--visible { display: block; }',
      '.face-box {',
      '  position: absolute;',
      '  box-sizing: border-box;',
      '  border: 2.5px solid #fde047;',
      '  border-radius: 2px;',
      '  pointer-events: auto;',
      '  box-shadow: 0 0 0 1px rgba(0, 0, 0, 0.55);',
      '  transition: box-shadow 0.08s ease;',
      '}',
      '.face-box.face-box--active {',
      '  z-index: 10;',
      '  box-shadow: 0 0 0 2px rgba(0, 0, 0, 0.85), 0 0 0 5px #ffffff, 0 0 12px rgba(0, 0, 0, 0.75);',
      '}',
      '.face-box-badge {',
      '  position: absolute;',
      '  top: -2px;',
      '  left: -2px;',
      '  padding: 0 4px;',
      '  min-width: 15px;',
      '  height: 15px;',
      '  line-height: 15px;',
      '  font-size: 10px;',
      '  font-weight: 700;',
      '  text-align: center;',
      '  color: #18181b;',
      '  border-radius: 2px 0 3px 0;',
      '  font-family: system-ui, -apple-system, sans-serif;',
      '  user-select: none;',
      '  pointer-events: none;',
      '}',
      '.lb-embed-tooltip {',
      '  position: fixed;',
      '  z-index: 10000;',
      '  pointer-events: none;',
      '  display: none;',
      '  padding: 2px 6px;',
      '  border-radius: 3px;',
      '  background: rgba(18, 18, 22, 0.94);',
      '  color: #f3f4f6;',
      '  border: 1px solid rgba(255, 255, 255, 0.18);',
      '  font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;',
      '  font-size: 11px;',
      '  line-height: 1.3;',
      '  white-space: nowrap;',
      '  box-shadow: 0 2px 8px rgba(0, 0, 0, 0.4);',
      '}',
      '.lb-embed-canvas { cursor: crosshair; }',
    ].join('\n');
    document.head.appendChild(style);
  }

  var _embedTooltip = null;
  function getEmbedTooltip() {
    ensureStyles();
    if (!_embedTooltip) {
      _embedTooltip = document.createElement('div');
      _embedTooltip.className = 'lb-embed-tooltip';
      document.body.appendChild(_embedTooltip);
    }
    return _embedTooltip;
  }

  function formatPhashLines(hex) {
    if (!hex) return '';
    var chunk = Math.max(1, Math.ceil(hex.length / 4));
    var lines = [];
    for (var i = 0; i < hex.length; i += chunk) {
      lines.push(hex.slice(i, i + chunk));
    }
    return lines.join('\n');
  }

  function drawPhashCanvas(canvas, hex) {
    if (!canvas) return;
    var h = hex != null ? hex : canvas.dataset.phash;
    if (!h) return;
    var BITS = 256;
    var SIDE = 16;
    var block = canvas.width / SIDE;
    var ctx = canvas.getContext('2d');
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    var bigInt = BigInt('0x' + h);
    for (var idx = 0; idx < BITS; idx++) {
      var bit = Number((bigInt >> BigInt(idx)) & 1n);
      var row = Math.floor(idx / SIDE);
      var col = idx % SIDE;
      ctx.fillStyle = bit ? '#ffffff' : '#1a1a2e';
      ctx.fillRect(col * block, row * block, block, block);
    }
  }

  function embedGridForLength(n) {
    if (n === 768) return { cols: 32, rows: 24 };
    if (n === 1152) return { cols: 36, rows: 32 };
    if (!n || n < 1) return null;
    var cols = Math.ceil(Math.sqrt(n));
    var rows = Math.ceil(n / cols);
    return { cols: cols, rows: rows };
  }

  function drawEmbedCanvas(canvas, values, rawValues) {
    if (!canvas || !values || !values.length) return false;
    var grid = embedGridForLength(values.length);
    if (!grid) return false;
    var COLS = grid.cols, ROWS = grid.rows, BLOCK = 4;
    ensureStyles();
    if (canvas.width !== COLS * BLOCK) canvas.width = COLS * BLOCK;
    if (canvas.height !== ROWS * BLOCK) canvas.height = ROWS * BLOCK;
    var ctx = canvas.getContext('2d');
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    for (var i = 0; i < values.length; i++) {
      var gray = Math.round(values[i] * 255);
      var col = i % COLS;
      var row = Math.floor(i / COLS);
      ctx.fillStyle = 'rgb(' + gray + ',' + gray + ',' + gray + ')';
      ctx.fillRect(col * BLOCK, row * BLOCK, BLOCK, BLOCK);
    }
    canvas._embedCols = COLS;
    canvas._embedRows = ROWS;
    canvas._embedNormValues = values;
    canvas._embedRawValues = (rawValues && rawValues.length === values.length) ? rawValues : null;
    if (!canvas._embedHoverWired) {
      canvas._embedHoverWired = true;
      canvas.addEventListener('mousemove', function (e) {
        var norm = canvas._embedNormValues;
        if (!norm) return;
        var cols = canvas._embedCols || 32;
        var rows = canvas._embedRows || 24;
        var rect = canvas.getBoundingClientRect();
        if (!rect.width || !rect.height) return;
        var col = Math.floor(((e.clientX - rect.left) / rect.width) * cols);
        var row = Math.floor(((e.clientY - rect.top) / rect.height) * rows);
        col = Math.max(0, Math.min(cols - 1, col));
        row = Math.max(0, Math.min(rows - 1, row));
        var idx = row * cols + col;
        if (idx >= norm.length) return;
        var raw = canvas._embedRawValues;
        var valStr = raw ? Number(raw[idx]).toFixed(5) : Number(norm[idx]).toFixed(4);
        var tip = getEmbedTooltip();
        tip.textContent = 'dim ' + idx + ': ' + valStr;
        tip.style.display = 'block';
        var tx = e.clientX + 12;
        var ty = e.clientY - 26;
        if (tx + tip.offsetWidth > window.innerWidth - 8) {
          tx = e.clientX - tip.offsetWidth - 12;
        }
        if (ty < 8) ty = e.clientY + 14;
        tip.style.left = tx + 'px';
        tip.style.top = ty + 'px';
      });
      canvas.addEventListener('mouseleave', function () {
        if (_embedTooltip) _embedTooltip.style.display = 'none';
      });
    }
    return true;
  }

  function loadEmbedCanvas(container, signal, modelOverride) {
    if (!container) return;
    container.querySelectorAll('.lb-embed-wrap[data-asset-id]').forEach(function (wrap) {
      var assetId = wrap.dataset.assetId;
      var canvas = wrap.querySelector('.lb-embed-canvas');
      if (!assetId || !canvas) return;
      var model = modelOverride || wrap.dataset.model || 'clip';
      var query = '?model=' + encodeURIComponent(model);
      var opts = signal ? { signal: signal } : {};
      fetch('/api/assets/' + assetId + '/clip-embedding' + query, opts)
        .then(function (r) { return r.json(); })
        .then(function (data) {
          if (!wrap.isConnected) return;
          if (drawEmbedCanvas(canvas, data.values, data.raw_values)) {
            var labelEl = wrap.querySelector('.lb-embed-label');
            if (labelEl) {
              var grid = embedGridForLength(data.values.length);
              var name = data.model === 'siglip2' ? 'SigLIP 2' : 'CLIP';
              labelEl.textContent = name + ' image embedding \u2013 ' + data.values.length
                + ' values arranged as a ' + grid.cols + '\u00d7' + grid.rows
                + ' grid of 4\u00d74 px cells, min-max normalised to grayscale.';
            }
            wrap.style.display = '';
          } else {
            wrap.style.display = 'none';
          }
        })
        .catch(function () {});
    });
  }

  function getRenderedImageRect(img) {
    var parent = img.parentElement;
    if (!parent) return null;
    var parentRect = parent.getBoundingClientRect();
    var imgRect = img.getBoundingClientRect();
    if (!imgRect.width || !imgRect.height) return null;

    var left = imgRect.left - parentRect.left;
    var top = imgRect.top - parentRect.top;
    var width = imgRect.width;
    var height = imgRect.height;

    var natW = img.naturalWidth;
    var natH = img.naturalHeight;
    if (natW > 0 && natH > 0) {
      var imgAspect = natW / natH;
      var boxAspect = width / height;
      if (Math.abs(imgAspect - boxAspect) > 0.002) {
        if (imgAspect > boxAspect) {
          var renderedH = width / imgAspect;
          top += (height - renderedH) / 2;
          height = renderedH;
        } else {
          var renderedW = height * imgAspect;
          left += (width - renderedW) / 2;
          width = renderedW;
        }
      }
    }
    return { left: left, top: top, width: width, height: height };
  }

  function attach(imgEl, options) {
    ensureStyles();
    if (!imgEl || !imgEl.parentElement) {
      return {
        bindPanel: function () {},
        setVisible: function () {},
        clear: function () {},
      };
    }

    var opts = options || {};
    var forwardClickToImg = !!opts.forwardClickToImg;
    var parent = imgEl.parentElement;
    if (window.getComputedStyle(parent).position === 'static') {
      parent.style.position = 'relative';
    }

    var overlay = parent.querySelector('.face-overlay');
    if (!overlay) {
      overlay = document.createElement('div');
      overlay.className = 'face-overlay';
      parent.appendChild(overlay);
    }

    var currentPanel = null;
    var currentFaces = [];
    var isVisible = false;
    var activeIndex = null;

    function syncPosition() {
      if (!isVisible || !currentFaces.length) return;
      var rect = getRenderedImageRect(imgEl);
      if (!rect) return;
      overlay.style.left = rect.left + 'px';
      overlay.style.top = rect.top + 'px';
      overlay.style.width = rect.width + 'px';
      overlay.style.height = rect.height + 'px';
    }

    function setHighlight(idx) {
      activeIndex = idx;
      overlay.querySelectorAll('.face-box').forEach(function (box) {
        var match = idx != null && String(box.dataset.faceIndex) === String(idx);
        box.classList.toggle('face-box--active', match);
      });
      if (currentPanel) {
        currentPanel.querySelectorAll('.lb-face-row').forEach(function (row) {
          var match = idx != null && String(row.dataset.faceIndex) === String(idx);
          row.classList.toggle('face-row--active', match);
        });
      }
    }

    function renderBoxes() {
      overlay.innerHTML = '';
      currentFaces.forEach(function (face) {
        var bbox = face.bbox;
        if (!bbox || bbox.length !== 4) return;
        var x1 = bbox[0], y1 = bbox[1], x2 = bbox[2], y2 = bbox[3];
        var box = document.createElement('div');
        box.className = 'face-box';
        box.dataset.faceIndex = String(face.index);
        box.style.left = (x1 * 100) + '%';
        box.style.top = (y1 * 100) + '%';
        box.style.width = (Math.max(0, x2 - x1) * 100) + '%';
        box.style.height = (Math.max(0, y2 - y1) * 100) + '%';
        box.style.borderColor = face.color;
        if (forwardClickToImg) {
          box.style.cursor = 'zoom-in';
        }

        var badge = document.createElement('span');
        badge.className = 'face-box-badge';
        badge.style.background = face.color;
        badge.textContent = String(face.index);
        box.appendChild(badge);

        box.addEventListener('mouseenter', function () {
          setHighlight(face.index);
        });
        box.addEventListener('mouseleave', function () {
          if (String(activeIndex) === String(face.index)) setHighlight(null);
        });
        if (forwardClickToImg) {
          box.addEventListener('click', function (e) {
            e.stopPropagation();
            imgEl.click();
          });
        }

        overlay.appendChild(box);
      });
      syncPosition();
    }

    function wirePanelRows(panel) {
      if (!panel) return;
      panel.querySelectorAll('.lb-face-row').forEach(function (row) {
        var idx = row.dataset.faceIndex;
        row.addEventListener('mouseenter', function () {
          setHighlight(idx);
        });
        row.addEventListener('mouseleave', function () {
          if (String(activeIndex) === String(idx)) setHighlight(null);
        });
      });
    }

    function setVisible(visible) {
      isVisible = !!visible && currentFaces.length > 0;
      overlay.classList.toggle('face-overlay--visible', isVisible);
      if (isVisible) {
        syncPosition();
      } else {
        setHighlight(null);
      }
    }

    function bindPanel(panel) {
      currentPanel = panel || null;
      currentFaces = [];
      activeIndex = null;
      if (panel && panel.dataset.faces) {
        try {
          var parsed = JSON.parse(panel.dataset.faces);
          if (Array.isArray(parsed)) currentFaces = parsed;
        } catch (_e) {
          currentFaces = [];
        }
      }
      renderBoxes();
      wirePanelRows(panel);
      setVisible(panel ? panel.classList.contains('active') : false);
    }

    function clear() {
      currentPanel = null;
      currentFaces = [];
      activeIndex = null;
      isVisible = false;
      overlay.innerHTML = '';
      overlay.classList.remove('face-overlay--visible');
    }

    imgEl.addEventListener('load', syncPosition);
    window.addEventListener('resize', syncPosition);
    if (typeof ResizeObserver !== 'undefined') {
      var ro = new ResizeObserver(syncPosition);
      ro.observe(imgEl);
    }

    return {
      bindPanel: bindPanel,
      setVisible: setVisible,
      clear: clear,
      sync: syncPosition,
    };
  }

  function renderTagCloudInto(section, words, mode, minOpacity, opacitySpan, minFontRem, fontSpanRem) {
    var maxScore = words[0].score || 1;
    var cloud = document.createElement('div');
    cloud.className = 'lb-clip-cloud';
    words.forEach(function (w) {
      var tag = document.createElement('span');
      var cls = 'lb-clip-tag';
      if (w.user_tag) cls += ' lb-clip-tag--user';
      if (w.category === 'character') cls += ' lb-clip-tag--char';
      tag.className = cls;
      var rel = maxScore > 0 ? Math.max(0, Math.min(1, w.score / maxScore)) : 0.5;
      tag.style.opacity = (minOpacity + opacitySpan * rel).toFixed(2);
      tag.style.fontSize = (minFontRem + fontSpanRem * rel).toFixed(2) + 'rem';
      if (mode === 'tagger') {
        var pct = (w.score * 100).toFixed(1) + '%';
        tag.title = (w.category === 'character' ? 'character \u2014 ' : '') + 'confidence: ' + pct;
      } else if (mode === 'caption') {
        tag.title = 'from ' + (w.source || 'caption');
      } else {
        tag.title = (w.user_tag ? 'custom tag \u2014 ' : '') + 'score: ' + w.score.toFixed(4);
      }
      tag.textContent = w.word;
      cloud.appendChild(tag);
    });
    section.appendChild(cloud);
  }

  function loadTagClouds(panel, signal, opts) {
    if (!panel || panel.dataset.loaded === '1' || panel.dataset.loading === '1') return;
    panel.dataset.loading = '1';
    var assetId = panel.dataset.assetId;
    var cfg = opts || {};
    var minOpacity = cfg.minOpacity != null ? cfg.minOpacity : 0.4;
    var opacitySpan = cfg.opacitySpan != null ? cfg.opacitySpan : 0.6;
    var minFontRem = cfg.minFontRem != null ? cfg.minFontRem : 0.65;
    var fontSpanRem = cfg.fontSpanRem != null ? cfg.fontSpanRem : 0.3;
    var fetchOpts = signal ? { signal: signal } : {};
    var sections = Array.from(panel.querySelectorAll('.lb-tags-section[data-model]'));
    if (!sections.length) {
      delete panel.dataset.loading;
      return;
    }

    sections.forEach(function (sec) {
      sec.style.display = '';
      var loadingEl = sec.querySelector('.lb-clip-loading');
      var emptyEl = sec.querySelector('.lb-clip-empty');
      if (loadingEl) loadingEl.style.display = '';
      if (emptyEl) emptyEl.style.display = 'none';
      sec.querySelectorAll('.lb-clip-cloud').forEach(function (el) { el.remove(); });
    });

    function fillSection(section, data, fallbackLabel) {
      if (!section.isConnected) return;
      var loadingEl = section.querySelector('.lb-clip-loading');
      var emptyEl = section.querySelector('.lb-clip-empty');
      var headingEl = section.querySelector('.lb-tags-heading');
      if (loadingEl) loadingEl.style.display = 'none';
      if (headingEl && data && data.mode_label) {
        if (data.mode === 'tagger' || data.mode === 'caption') {
          var icon = data.mode === 'tagger' ? '\ud83c\udff7 ' : '\ud83d\udcac ';
          headingEl.textContent = icon + data.mode_label;
        } else if (fallbackLabel) {
          headingEl.textContent = fallbackLabel + ' \u00b7 ' + data.mode_label;
        }
      }
      if (!data || !data.words || data.words.length === 0) {
        if (emptyEl) {
          if (data && data.empty_hint) emptyEl.textContent = data.empty_hint;
          emptyEl.style.display = '';
        }
        return;
      }
      renderTagCloudInto(section, data.words, data.mode, minOpacity, opacitySpan, minFontRem, fontSpanRem);
    }

    var firstSec = sections[0];
    var firstModel = firstSec.dataset.model || 'clip';
    var firstLabel = firstModel === 'siglip2' ? '\u2728 SigLIP 2' : '\ud83e\ude9f CLIP';

    fetch('/api/assets/' + assetId + '/clip-words?top_k=30&model=' + encodeURIComponent(firstModel), fetchOpts)
      .then(function (r) { return r.json(); })
      .then(function (data) {
        if (!panel.isConnected) return;
        var singleSource = data && (data.mode === 'tagger' || data.mode === 'caption');
        if (singleSource) {
          // Single non-embedding tag source: show one clean section, hide duplicate backbone & embed canvas.
          var embedWrap = firstSec.querySelector('.lb-embed-wrap');
          if (embedWrap) embedWrap.style.display = 'none';
          sections.slice(1).forEach(function (sec) { sec.style.display = 'none'; });
          fillSection(firstSec, data, firstLabel);
          return;
        }

        fillSection(firstSec, data, firstLabel);

        // Dual-backbone embedding mode: also fetch remaining sections (e.g. SigLIP 2).
        return Promise.all(
          sections.slice(1).map(function (section) {
            var model = section.dataset.model || 'siglip2';
            var label = model === 'siglip2' ? '\u2728 SigLIP 2' : '\ud83e\ude9f CLIP';
            return fetch(
              '/api/assets/' + assetId + '/clip-words?top_k=30&model=' + encodeURIComponent(model),
              fetchOpts
            )
              .then(function (r) { return r.json(); })
              .then(function (d2) { fillSection(section, d2, label); })
              .catch(function (err) {
                if (err && err.name === 'AbortError') return;
                fillSection(section, null, label);
              });
          })
        );
      })
      .catch(function (err) {
        if (err && err.name === 'AbortError') return;
        sections.forEach(function (sec) { fillSection(sec, null, null); });
      })
      .finally(function () {
        delete panel.dataset.loading;
        if (panel.isConnected) panel.dataset.loaded = '1';
      });
  }

  // Delegated toggle for parsed PNGInfo table <-> raw text (works in both
  // full detail view and dynamically injected lightbox panels).
  document.addEventListener('click', function (e) {
    var btn = e.target && e.target.closest ? e.target.closest('[data-pnginfo-raw-toggle]') : null;
    if (!btn) return;
    var entry = btn.closest('.lb-pnginfo-entry');
    if (!entry) return;
    var tbl = entry.querySelector('.lb-pnginfo-table');
    var pre = entry.querySelector('.lb-pnginfo-raw');
    if (!tbl || !pre) return;
    var showRaw = pre.hidden;
    pre.hidden = !showRaw;
    tbl.hidden = showRaw;
    btn.setAttribute('aria-expanded', showRaw ? 'true' : 'false');
    btn.textContent = showRaw ? 'Table' : 'Raw';
  });

  return {
    attach: attach,
    drawEmbedCanvas: drawEmbedCanvas,
    drawPhashCanvas: drawPhashCanvas,
    formatPhashLines: formatPhashLines,
    loadEmbedCanvas: loadEmbedCanvas,
    loadTagClouds: loadTagClouds,
  };
})();
