/**
 * jobs-shared.js – shared progress-bar and throughput/ETA helpers.
 *
 * Exposes two globals:
 *
 *   formatJobEta(seconds)
 *     Format a remaining-time estimate as a short human-readable string
 *     (e.g. "1m 23s", "45s").
 *
 *   appendJobEtaToMessage(msg, processed, total, stats)
 *     Given a base status message and an ETA tracking object
 *     {startTime, startProcessed}, appends a "N/s · ETA Xs" suffix when
 *     there is enough data.  Returns the (possibly extended) message string.
 *
 *   updateJobEtaStats(stats, processed)
 *     Return a new (or updated) stats object anchored to now.  Pass null for
 *     stats to create a fresh anchor.  Re-anchors automatically when processed
 *     has not advanced beyond the previous anchor.
 *
 *   setProgressBar(wrapId, barId, pct)
 *     Show/hide a progress bar identified by element IDs.  Pass null for pct
 *     to hide the bar.
 */
(function (global) {
  'use strict';

  function formatJobEta(seconds) {
    if (seconds < 60) return seconds + 's';
    var m = Math.floor(seconds / 60);
    var s = seconds % 60;
    return m + 'm\u202f' + (s < 10 ? '0' : '') + s + 's';
  }

  /**
   * Append throughput and ETA information to a status message.
   *
   * @param {string} msg - Base message.
   * @param {number} processed - Items processed so far.
   * @param {number} total - Total items (0 if unknown).
   * @param {object|null} stats - Anchor object {startTime, startProcessed}.
   * @returns {string} Message with optional " · N/s · ETA Xs" suffix.
   */
  function appendJobEtaToMessage(msg, processed, total, stats) {
    if (!stats || total <= 0) return msg;
    var elapsed = (Date.now() - stats.startTime) / 1000;
    var done = processed - stats.startProcessed;
    if (elapsed >= 0.5 && done > 0) {
      var rate = done / elapsed;
      var eta = Math.round((total - processed) / rate);
      msg += '\u2002\u00b7\u2002' + rate.toFixed(1) + '/s';
      if (eta > 0) msg += '\u2002\u00b7\u2002ETA\u202f' + formatJobEta(eta);
    }
    return msg;
  }

  /**
   * Update (or create) a throughput anchor object.
   *
   * When *timing* supplies server timing (a status payload with
   * ``elapsed_seconds`` / ``phase_started_at`` / ``started_at``, or a Unix
   * timestamp in seconds), anchors to the server's true start time so
   * reloading a page mid-job immediately shows accurate throughput and ETA.
   * Otherwise falls back to a client-side anchor that re-anchors when
   * processed has not advanced beyond the previous anchor.
   *
   * @param {object|null} stats - Existing anchor, or null for a fresh one.
   * @param {number} processed - Current processed count.
   * @param {object|number|null} [timing] - Server status object or start timestamp (seconds).
   * @returns {object} Updated anchor {startTime, startProcessed}.
   */
  function updateJobEtaStats(stats, processed, timing) {
    if (timing && typeof timing === 'object') {
      if (typeof timing.elapsed_seconds === 'number' && timing.elapsed_seconds >= 0 && (timing.phase_started_at || timing.started_at)) {
        return { startTime: Date.now() - timing.elapsed_seconds * 1000, startProcessed: 0 };
      }
      var ts = timing.phase_started_at || timing.started_at;
      if (typeof ts === 'number' && ts > 0) {
        return { startTime: ts * 1000, startProcessed: 0 };
      }
    } else if (typeof timing === 'number' && timing > 0) {
      return { startTime: timing * 1000, startProcessed: 0 };
    }
    if (!stats || processed <= stats.startProcessed) {
      return { startTime: Date.now(), startProcessed: processed };
    }
    return stats;
  }

  /**
   * Update a progress bar by element IDs.
   *
   * @param {string} wrapId - ID of the wrapper element.
   * @param {string} barId  - ID of the inner bar element.
   * @param {number|null} pct - Percentage (0–100) or null to hide.
   */
  function setProgressBar(wrapId, barId, pct) {
    var wrap = document.getElementById(wrapId);
    var bar  = document.getElementById(barId);
    if (!wrap || !bar) return;
    if (pct === null || pct === undefined) {
      wrap.className = 'progress-bar-wrap';
    } else {
      wrap.className = 'progress-bar-wrap visible';
      bar.style.width = Math.min(100, Math.max(0, pct)) + '%';
    }
  }

  /**
   * Job-card UI helpers.  The element-ID conventions match the job card
   * component used across /jobs, /clusterings, /faces and /scoring:
   *   status-{jobType}        — status text element (.job-status)
   *   prog-wrap-{jobType}     — progress-bar wrapper
   *   prog-bar-{jobType}      — progress-bar fill
   *   current-item-{jobType}  — current-item text (.job-current-item)
   *   badge-{jobType}         — running badge
   *   btn-{jobType}           — action button
   */

  function setJobStatus(jobType, msg, cls) {
    var el = document.getElementById('status-' + jobType);
    if (!el) return;
    el.textContent = msg;
    el.className = 'job-status' + (cls ? ' ' + cls : '');
  }

  function setJobProgress(jobType, pct) {
    setProgressBar('prog-wrap-' + jobType, 'prog-bar-' + jobType, pct);
  }

  function setJobCurrentItem(jobType, text) {
    var el = document.getElementById('current-item-' + jobType);
    if (!el) return;
    el.textContent = text || '';
  }

  function setJobBadge(jobType, show) {
    var badge = document.getElementById('badge-' + jobType);
    if (!badge) return;
    badge.style.display = show ? 'inline-block' : 'none';
  }

  function setJobBtn(jobType, disabled) {
    var btn = document.getElementById('btn-' + jobType);
    if (!btn) return;
    btn.disabled = disabled;
  }

  global.formatJobEta          = formatJobEta;
  global.appendJobEtaToMessage = appendJobEtaToMessage;
  global.updateJobEtaStats     = updateJobEtaStats;
  global.setProgressBar        = setProgressBar;
  global.setJobStatus          = setJobStatus;
  global.setJobProgress        = setJobProgress;
  global.setJobCurrentItem     = setJobCurrentItem;
  global.setJobBadge           = setJobBadge;
  global.setJobBtn             = setJobBtn;

  // ── Top-level nav tab job progress indicators ─────────────────────────────
  var NAV_JOB_MAP = {
    index: '/jobs',
    rescan: '/jobs',
    export: '/jobs',
    score: '/scoring',
    send_immich_scores: '/scoring',
    cluster: '/clusterings',
    detect_faces: '/faces',
    cluster_faces: '/faces',
    import_immich_faces: '/faces',
    embed: '/jobs',
    ocr: '/jobs',
    caption: '/jobs',
    embedding_map: '/semantics',
    geocode: '/map',
    trips: '/trips',
    smart_albums: '/albums',
  };

  function _computeJobProgressPct(job) {
    var processed = Number(job.processed || 0);
    var total = Number(job.total || 0);
    var diag = job.diagnostics || {};
    if (job.job_type === 'score') {
      var passesTotal = Number(diag.score_passes_total || 0);
      var passesDone = Number(diag.score_passes_completed || 0);
      if (passesTotal > 1) {
        var passFrac = total > 0 ? Math.min(1, Math.max(0, processed / total)) : 0;
        return Math.min(100, Math.max(0, ((passesDone + passFrac) / passesTotal) * 100));
      }
    }
    if (total > 0) {
      return Math.min(100, Math.max(0, (processed / total) * 100));
    }
    return 0;
  }

  function _initNavJobProgress() {
    var header = document.querySelector('header');
    if (!header) return;

    var linksByHref = {};
    header.querySelectorAll('a[href]').forEach(function (a) {
      var href = a.getAttribute('href');
      if (href) {
        linksByHref[href] = a;
        if (!('origTitle' in a.dataset)) {
          a.dataset.origTitle = a.getAttribute('title') || '';
        }
      }
    });

    var timer = null;
    var inFlight = false;

    function applyStatuses(statuses) {
      if (!Array.isArray(statuses)) return false;
      var byHref = {};
      var anyRunning = false;
      var deleteJob = null;

      statuses.forEach(function (job) {
        if (!job) return;
        if (job.job_type === 'delete') deleteJob = job;
        if (!job.running) return;
        anyRunning = true;
        var href = NAV_JOB_MAP[job.job_type] || '/jobs';
        var pct = _computeJobProgressPct(job);
        if (!byHref[href]) {
          byHref[href] = { sumPct: 0, count: 0, msgs: [] };
        }
        byHref[href].sumPct += pct;
        byHref[href].count += 1;
        if (job.message) {
          byHref[href].msgs.push(job.message);
        }
      });

      Object.keys(linksByHref).forEach(function (href) {
        var link = linksByHref[href];
        var info = byHref[href];
        if (info && info.count > 0) {
          var avgPct = info.sumPct / info.count;
          link.classList.add('nav-job-running');
          link.style.setProperty('--job-progress', avgPct.toFixed(1) + '%');
          var tip = info.msgs.join(' · ') || ('Running (' + Math.round(avgPct) + '%)');
          link.setAttribute('title', tip);
        } else {
          link.classList.remove('nav-job-running');
          link.style.removeProperty('--job-progress');
          var orig = link.dataset.origTitle || '';
          if (orig) {
            link.setAttribute('title', orig);
          } else {
            link.removeAttribute('title');
          }
        }
      });

      if (typeof global.onDeleteJobStatus === 'function') {
        global.onDeleteJobStatus(deleteJob);
      }

      return anyRunning;
    }

    function scheduleNext(anyRunning) {
      clearTimeout(timer);
      if (document.hidden) return;
      timer = setTimeout(poll, anyRunning ? 1500 : 4000);
    }

    function poll() {
      if (inFlight || document.hidden) return;
      inFlight = true;
      fetch('/api/jobs/status')
        .then(function (r) { return r.ok ? r.json() : null; })
        .then(function (data) {
          inFlight = false;
          var anyRunning = data ? applyStatuses(data) : false;
          scheduleNext(anyRunning);
        })
        .catch(function () {
          inFlight = false;
          scheduleNext(false);
        });
    }

    document.addEventListener('visibilitychange', function () {
      if (!document.hidden) {
        clearTimeout(timer);
        poll();
      } else {
        clearTimeout(timer);
      }
    });

    global.refreshNavJobProgress = poll;
    poll();
  }

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', _initNavJobProgress);
  } else {
    _initNavJobProgress();
  }
}(window));
