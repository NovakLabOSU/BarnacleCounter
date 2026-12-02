/* BarnacleCounter — Alpine.js application */

function app() {
  return {
    page: 'images',

    // Images list
    images: [],
    loading: false,
    filterStatus: '',
    uploading: false,
    uploadMsg: '',
    uploadWarnings: [],
    uploadQueue: [],
    dragOver: false,

    // Annotate page
    annotateImages: [],

    // Export subsample
    subsampleFraction: 0.3,

    // Review
    currentImage: null,
    annotations: [],
    settings: null,
    activeSpecies: [],
    selectedSpecies: '',

    // Review canvas
    canvas: null,
    ctx: null,
    viewX: 0,
    viewY: 0,
    viewScale: 1,
    panning: false,
    panStart: { x: 0, y: 0 },
    nativeW: 0,
    nativeH: 0,
    selectedAnnotation: null,
    hoverAnnotation: null,

    // Uncertain confirmation
    uncertainAnnotations: [],
    uncertainIdx: 0,
    showUncertainPanel: false,
    currentUncertain: null,

    // Export filters
    exportTreatment: '',
    exportStatus: 'reviewed',

    // Settings
    settingsSaved: false,

    // Training
    trainStatus: { reviewed_images: 0, training_running: false, model_exists: false },
    trainMetrics: null,
    trainPollTimer: null,
    trainProgress: null,
    trainProgressTimer: null,
    trainMetricsBefore: null,

    // Quality / OCR
    qualityChecks: null,
    ocrResult: null,

    // Barnacle grid
    barnacleGrid: { total: 0, limit: 100, items: [] },
    barnacleFilter: { species_id: '', uncertain: '', image_id: '' },
    barnacleSort: 'uncertain_first',
    barnacleGridOffset: 0,
    barnacleGridLoading: false,
    selectedBarnacle: null,

    // Training artifacts
    trainArtifacts: [],
    artifactZoom: null,
    artifactScale: 1,
    artifactTransX: 0,
    artifactTransY: 0,
    _artifactDrag: null,

    // Tile cache for multi-resolution canvas zoom
    _tileCache: {},        // key: 'imageId/z/x/y' → HTMLImageElement
    _loadingTiles: new Set(),

    // Undo stack — 20-action history for annotation add/delete/update
    undoStack: [],

    // Blind review mode
    blindMode: false,
    blindReviewerId: '',
    blindModeOriginalIds: null, // Set of annotation IDs present before blind mode was activated

    // Detection
    detectRunning: false,
    detectMsg: '',

    async init() {
      await Promise.all([this.loadImages(), this.loadSettings(), this.loadTrainStatus()]);
      window.addEventListener('keydown', e => this._handleKey(e));
    },

    _handleKey(e) {
      if (e.target.tagName === 'INPUT' || e.target.tagName === 'TEXTAREA') return;
      // Escape closes artifact lightbox
      if (e.code === 'Escape' && this.artifactZoom) {
        this.closeArtifact();
        return;
      }
      // Undo works on any page
      if ((e.ctrlKey || e.metaKey) && e.code === 'KeyZ') {
        e.preventDefault();
        this.undo();
        return;
      }
      if (this.page === 'review') {
        if (e.code === 'Space') {
          e.preventDefault();
          const idx = this.images.findIndex(i => i.id === this.currentImage?.id);
          if (idx >= 0 && idx < this.images.length - 1) this.openImage(this.images[idx + 1]);
        } else if (e.code === 'Backspace' || e.code === 'Delete') {
          if (this.selectedAnnotation) {
            this.deleteAnnotation(this.selectedAnnotation.id);
          }
        } else if (e.key >= '1' && e.key <= '9') {
          const sp = this.activeSpecies[parseInt(e.key) - 1];
          if (sp) this.selectedSpecies = sp.id;
        } else if (e.code === 'Escape') {
          this.selectedAnnotation = null;
          this.drawCanvas();
        } else if (e.key === '+' || e.key === '=' || e.code === 'Equal') {
          e.preventDefault();
          this.zoomStep(1.25);
        } else if (e.key === '-' || e.code === 'Minus') {
          e.preventDefault();
          this.zoomStep(1 / 1.25);
        } else if (e.key === '0') {
          e.preventDefault();
          this.zoomReset();
        } else if (e.key === 'ArrowLeft')  { e.preventDefault(); this.viewX += 80; this.drawCanvas(); }
          else if (e.key === 'ArrowRight') { e.preventDefault(); this.viewX -= 80; this.drawCanvas(); }
          else if (e.key === 'ArrowUp')    { e.preventDefault(); this.viewY += 80; this.drawCanvas(); }
          else if (e.key === 'ArrowDown')  { e.preventDefault(); this.viewY -= 80; this.drawCanvas(); }
      }
    },

    // ──────────────────────────────────────────────────────
    // Images
    // ──────────────────────────────────────────────────────

    async loadImages() {
      this.loading = true;
      try {
        const url = '/api/images' + (this.filterStatus ? `?status=${this.filterStatus}` : '');
        const r = await fetch(url);
        this.images = await r.json();
      } finally {
        this.loading = false;
      }
    },

    async loadAnnotateImages() {
      this.loading = true;
      try {
        // Show unprocessed images that have no annotations yet
        const r = await fetch('/api/images?status=unprocessed');
        const imgs = await r.json();
        this.annotateImages = imgs.filter(img => img.annotation_count === 0);
      } finally {
        this.loading = false;
      }
    },

    async uploadFiles(event) {
      const fileList = event.target.files;
      event.target.value = '';
      await this._doUpload(fileList);
    },

    dropFiles(event) {
      this.dragOver = false;
      const files = event.dataTransfer.files;
      if (files && files.length) this._doUpload(files);
    },

    async _doUpload(fileList) {
      const files = [...fileList];
      if (!files.length) return;
      this.uploading = true;
      this.uploadWarnings = [];
      this.uploadQueue = files.map(f => ({ filename: f.name, status: 'pending', error: '' }));
      let done = 0;
      for (const file of files) {
        this.uploadMsg = `Uploading ${file.name} (${done + 1}/${files.length})…`;
        this.uploadQueue[done].status = 'uploading';
        const fd = new FormData();
        fd.append('file', file);
        try {
          const r = await fetch('/api/images/upload', { method: 'POST', body: fd });
          if (r.ok) {
            this.uploadQueue[done].status = 'done';
            const data = await r.json();
            // Fire quality-check and OCR in background — does not block next upload
            this._checkUploadedImage(data.id, file.name);
          } else {
            const err = await r.json().catch(() => ({}));
            this.uploadQueue[done].status = 'error';
            this.uploadQueue[done].error = err.detail || 'Upload failed';
            console.warn('Upload failed:', err.detail);
          }
        } catch (e) {
          this.uploadQueue[done].status = 'error';
          this.uploadQueue[done].error = e.message || 'Network error';
          console.error(e);
        }
        done++;
      }
      this.uploading = false;
      await this.loadImages();
    },

    async _checkUploadedImage(imageId, filename) {
      try {
        const [qr, orr] = await Promise.allSettled([
          fetch(`/api/predict/${imageId}/quality-check`).then(r => r.ok ? r.json() : null),
          fetch(`/api/predict/${imageId}/ocr`).then(r => r.ok ? r.json() : null),
        ]);
        const qChecks = qr.status === 'fulfilled' ? qr.value : null;
        const ocrRes = orr.status === 'fulfilled' ? orr.value : null;
        const flags = [];
        if (qChecks && !qChecks.all_ok) {
          const c = qChecks.checks;
          if (c.blur && !c.blur.ok) flags.push('blurry');
          if (c.exposure && !c.exposure.ok) flags.push('low exposure');
        }
        if (ocrRes && ocrRes.mismatch) flags.push('label mismatch');
        if (flags.length > 0) {
          this.uploadWarnings.push(`${filename}: ${flags.join(' / ')} — check before processing`);
        }
      } catch {}
    },

    async openImage(img) {
      this.currentImage = img;
      this.qualityChecks = null;
      this.ocrResult = null;
      this._tileCache = {};
      this._loadingTiles = new Set();
      this.page = 'review';
      // Fetch full image detail to get real width/height and geometry
      try {
        const detailResp = await fetch(`/api/images/${img.id}`);
        if (detailResp.ok) {
          this.currentImage = await detailResp.json();
        }
      } catch (e) {
        console.warn('Could not fetch image detail:', e);
      }
      await this.loadAnnotations(img.id);
      this.$nextTick(() => this.initCanvas());
      // Run quality check and OCR in parallel (non-blocking)
      this._loadQualityAndOCR(img.id);
    },

    async _loadQualityAndOCR(imageId) {
      const [qr, or_] = await Promise.allSettled([
        fetch(`/api/predict/${imageId}/quality-check`).then(r => r.ok ? r.json() : null),
        fetch(`/api/predict/${imageId}/ocr`).then(r => r.ok ? r.json() : null),
      ]);
      this.qualityChecks = qr.status === 'fulfilled' ? qr.value : null;
      this.ocrResult = or_.status === 'fulfilled' ? or_.value : null;
    },

    // ──────────────────────────────────────────────────────
    // Annotations
    // ──────────────────────────────────────────────────────

    async loadAnnotations(imageId) {
      const r = await fetch(`/api/annotations/image/${imageId}`);
      this.annotations = await r.json();
      this.uncertainAnnotations = this.annotations.filter(a => a.species_uncertain && !a.flagged);
      if (this.uncertainAnnotations.length > 0) {
        this.uncertainIdx = 0;
        this.currentUncertain = this.uncertainAnnotations[0];
        this.showUncertainPanel = true;
      } else {
        this.showUncertainPanel = false;
        this.currentUncertain = null;
      }
      this.drawCanvas();
    },

    async confirmSpecies(annotationId, speciesId) {
      await fetch(`/api/annotations/${annotationId}/confirm`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ species_id: speciesId }),
      });
      await this.loadAnnotations(this.currentImage.id);
    },

    nextUncertain() {
      this.uncertainIdx = (this.uncertainIdx + 1) % this.uncertainAnnotations.length;
      this.currentUncertain = this.uncertainAnnotations[this.uncertainIdx];
    },

    async deleteAnnotation(annotationId) {
      const ann = this.annotations.find(a => a.id === annotationId);
      if (ann) this._undoPush({ type: 'delete', annotation: { ...ann } });
      await fetch(`/api/annotations/${annotationId}`, { method: 'DELETE' });
      this.annotations = this.annotations.filter(a => a.id !== annotationId);
      this.selectedAnnotation = null;
      this.uncertainAnnotations = this.annotations.filter(a => a.species_uncertain && !a.flagged);
      this.drawCanvas();
    },

    async changeSpecies(annotationId, speciesId) {
      if (!annotationId) return;
      const ann = this.annotations.find(a => a.id === annotationId);
      if (ann) this._undoPush({ type: 'update', id: annotationId, old_species_id: ann.species_id });
      await fetch(`/api/annotations/${annotationId}`, {
        method: 'PUT',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ species_id: parseInt(speciesId) }),
      });
      if (ann) ann.species_id = parseInt(speciesId);
      this.drawCanvas();
    },

    // ──────────────────────────────────────────────────────
    // Detection
    // ──────────────────────────────────────────────────────

    async triggerDetection() {
      if (!this.currentImage || this.detectRunning) return;
      this.detectRunning = true;
      this.detectMsg = 'Starting…';
      try {
        const r = await fetch(`/api/predict/${this.currentImage.id}`, { method: 'POST' });
        if (!r.ok) {
          const err = await r.json();
          alert('Detection failed to start: ' + (err.detail || 'unknown error'));
          this.detectRunning = false;
          return;
        }
        // Poll status until complete
        this._pollDetection(this.currentImage.id);
      } catch (e) {
        this.detectRunning = false;
        alert('Detection error: ' + e.message);
      }
    },

    _pollDetection(imageId) {
      const poll = async () => {
        if (this.currentImage?.id !== imageId) { this.detectRunning = false; return; }
        try {
          const r = await fetch(`/api/predict/${imageId}/status`);
          if (!r.ok) { this.detectRunning = false; return; }
          const s = await r.json();
          if (s.processing_status === 'processing') {
            this.detectMsg = 'Processing…';
            setTimeout(poll, 3000);
          } else {
            this.detectRunning = false;
            this.detectMsg = '';
            if (s.processing_status === 'success' || s.annotation_count > 0) {
              await this.loadAnnotations(imageId);
              await this.loadImages();
            } else {
              alert('Detection finished with status: ' + s.processing_status);
            }
          }
        } catch { this.detectRunning = false; }
      };
      setTimeout(poll, 2000);
    },

    _undoPush(action) {
      this.undoStack.push(action);
      if (this.undoStack.length > 20) this.undoStack.shift();
    },

    async undo() {
      const action = this.undoStack.pop();
      if (!action) return;
      if (action.type === 'add') {
        // Reverse an add: delete the annotation
        await fetch(`/api/annotations/${action.id}`, { method: 'DELETE' });
        this.annotations = this.annotations.filter(a => a.id !== action.id);
      } else if (action.type === 'delete') {
        // Reverse a delete: recreate the annotation
        const a = action.annotation;
        const r = await fetch(`/api/annotations/image/${a.image_id}`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ x_px: a.x_px, y_px: a.y_px, species_id: a.species_id, source: a.source || 'manual' }),
        });
        if (r.ok) this.annotations.push(await r.json());
      } else if (action.type === 'update') {
        // Reverse a species change
        await fetch(`/api/annotations/${action.id}`, {
          method: 'PUT',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ species_id: action.old_species_id }),
        });
        const ann = this.annotations.find(a => a.id === action.id);
        if (ann) ann.species_id = action.old_species_id;
      }
      this.selectedAnnotation = null;
      this.uncertainAnnotations = this.annotations.filter(a => a.species_uncertain && !a.flagged);
      this.drawCanvas();
    },

    async flagAnnotation(annotationId) {
      await fetch(`/api/annotations/${annotationId}`, {
        method: 'PUT',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ flagged: true }),
      });
      await this.loadAnnotations(this.currentImage.id);
    },

    async markReviewed() {
      if (this.blindMode) {
        alert('Deactivate blind review mode before marking as reviewed.');
        return;
      }
      if (this.uncertainAnnotations.length > 0) {
        alert(`${this.uncertainAnnotations.length} barnacles still need species confirmation.`);
        return;
      }
      const r = await fetch(`/api/images/${this.currentImage.id}/status`, {
        method: 'PUT',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ status: 'reviewed' }),
      });
      if (r.ok) {
        this.currentImage.review_status = 'reviewed';
        await this.loadImages();
      } else {
        const err = await r.json();
        alert(err.detail);
      }
    },

    async markConfirmedZero() {
      if (!confirm('Mark this plate as having zero barnacles? This cannot be undone.')) return;
      await fetch(`/api/images/${this.currentImage.id}/status`, {
        method: 'PUT',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ status: 'confirmed_zero' }),
      });
      this.currentImage.review_status = 'confirmed_zero';
      await this.loadImages();
    },

    toggleBlindMode() {
      if (!this.blindMode) {
        const id = prompt('Enter reviewer name or ID for blind review:');
        if (!id || !id.trim()) return; // cancelled or empty
        this.blindReviewerId = id.trim();
        // Snapshot the IDs of annotations already on the canvas so they can be hidden
        this.blindModeOriginalIds = new Set(this.annotations.map(a => a.id));
        this.blindMode = true;
        this.drawCanvas();
      } else {
        this.blindMode = false;
        this.blindReviewerId = '';
        this.blindModeOriginalIds = null;
        // Reload annotations so both original and blind-review additions are visible
        if (this.currentImage) this.loadAnnotations(this.currentImage.id);
      }
    },

    // ──────────────────────────────────────────────────────
    // Review canvas
    // ──────────────────────────────────────────────────────

    initCanvas() {
      this.canvas = document.getElementById('review-canvas');
      if (!this.canvas) return;
      this.ctx = this.canvas.getContext('2d');
      this.canvas.width = this.canvas.offsetWidth;
      this.canvas.height = this.canvas.offsetHeight;

      // Use real image dimensions from the detail API (width/height fields).
      // Fall back to the original camera resolution only if the API did not return them.
      this.nativeW = this.currentImage?.width  || 5408;
      this.nativeH = this.currentImage?.height || 3600;
      // Fit image to canvas
      const scaleX = this.canvas.width / this.nativeW;
      const scaleY = this.canvas.height / this.nativeH;
      this.viewScale = Math.min(scaleX, scaleY);
      this.viewX = (this.canvas.width - this.nativeW * this.viewScale) / 2;
      this.viewY = (this.canvas.height - this.nativeH * this.viewScale) / 2;
      this.drawCanvas();
    },

    drawCanvas() {
      if (!this.ctx || !this.currentImage) return;
      const ctx = this.ctx;
      const W = this.canvas.width;
      const H = this.canvas.height;
      ctx.clearRect(0, 0, W, H);

      // Use /overview.jpg — returns a correctly-proportioned downscale (no padding squash).
      // drawImage with explicit dest size (nativeW × nativeH) maps overview pixel space
      // to full-image pixel space so annotation coordinates stay correct.
      const imgUrl = `/api/images/${this.currentImage.id}/overview.jpg`;
      const bg = new Image();
      bg.onload = () => {
        ctx.save();
        ctx.translate(this.viewX, this.viewY);
        ctx.scale(this.viewScale, this.viewScale);
        ctx.drawImage(bg, 0, 0, this.nativeW, this.nativeH);
        this._drawTiles(ctx);

        // Draw annotations
        const colorMap = this._buildColorMap();
        for (const ann of this.annotations) {
          if (ann.flagged) continue;
          // In blind mode, hide annotations that existed before blind mode was activated
          if (this.blindMode && this.blindModeOriginalIds && this.blindModeOriginalIds.has(ann.id)) continue;
          const color = ann.species_uncertain ? '#ff9500' : (colorMap[ann.species_id] || '#888888');
          this._drawAnnotation(ctx, ann, color);
        }
        ctx.restore();
      };
      bg.src = imgUrl;
    },

    // Returns the tile zoom level z such that one tile covers nativeW/2^z pixels.
    // We activate tile rendering at z >= 2 (overview is sharp enough below that).
    _targetZ() {
      return Math.max(0, Math.round(Math.log2(this.viewScale * this.nativeW / 256)));
    },

    // Returns array of {z, x, y, canvasX, canvasY} for all tiles visible in the viewport.
    _visibleTiles(z) {
      const tileNative = this.nativeW / Math.pow(2, z); // native pixels per tile
      const cols = Math.ceil(this.nativeW / tileNative);
      const rows = Math.ceil(this.nativeH / tileNative);
      const tiles = [];
      for (let tx = 0; tx < cols; tx++) {
        for (let ty = 0; ty < rows; ty++) {
          // Canvas coords of tile top-left corner
          const cx = this.viewX + tx * tileNative * this.viewScale;
          const cy = this.viewY + ty * tileNative * this.viewScale;
          const cw = tileNative * this.viewScale; // may be <256 at edges
          // Skip tiles entirely outside canvas
          if (cx + cw < 0 || cy + cw < 0 ||
              cx > this.canvas.width || cy > this.canvas.height) continue;
          tiles.push({ z, x: tx, y: ty, canvasX: cx, canvasY: cy });
        }
      }
      return tiles;
    },

    // Draws high-resolution tiles over the overview when zoomed in enough.
    _drawTiles(ctx) {
      const z = this._targetZ();
      if (z < 2) return; // overview already sharp enough
      const imgId = this.currentImage.id;
      for (const { z: tz, x, y, canvasX, canvasY } of this._visibleTiles(z)) {
        const key = `${imgId}/${tz}/${x}/${y}`;
        // Evict oldest entries if cache is full
        const keys = Object.keys(this._tileCache);
        if (keys.length >= 300) delete this._tileCache[keys[0]];

        if (this._tileCache[key]) {
          // Already loaded — draw it.
          // ctx is in native-image-pixel space (translate+scale already applied),
          // so draw at native tile origin with native tile size.
          const tileNative = this.nativeW / Math.pow(2, tz);
          ctx.drawImage(this._tileCache[key], x * tileNative, y * tileNative, tileNative, tileNative);
        } else if (!this._loadingTiles.has(key)) {
          // Start loading
          this._loadingTiles.add(key);
          const img = new Image();
          img.onload = () => {
            this._tileCache[key] = img;
            this._loadingTiles.delete(key);
            this.drawCanvas(); // redraw with newly loaded tile
          };
          img.onerror = () => this._loadingTiles.delete(key);
          img.src = `/api/images/${imgId}/tile/${tz}/${x}/${y}.jpg`;
        }
      }
    },

    _buildColorMap() {
      const m = {};
      for (const sp of (this.settings?.species || [])) {
        m[sp.id] = sp.display_color_hex;
      }
      return m;
    },

    _drawAnnotation(ctx, ann, color) {
      if (!ann.x_px || !ann.y_px) return;
      const isSelected = this.selectedAnnotation?.id === ann.id;

      // Draw mask polygon if present
      if (ann.mask_polygon_json) {
        try {
          const pts = JSON.parse(ann.mask_polygon_json);
          ctx.beginPath();
          ctx.moveTo(pts[0][0], pts[0][1]);
          for (let i = 1; i < pts.length; i++) ctx.lineTo(pts[i][0], pts[i][1]);
          ctx.closePath();
          ctx.fillStyle = color + '40';
          ctx.fill();
          ctx.strokeStyle = color;
          ctx.lineWidth = isSelected ? 3 : 1.5;
          ctx.stroke();
        } catch {}
      }

      // Dot at centroid
      ctx.beginPath();
      ctx.arc(ann.x_px, ann.y_px, isSelected ? 8 : 5, 0, Math.PI * 2);
      ctx.fillStyle = color;
      ctx.fill();
      if (ann.species_uncertain) {
        ctx.fillStyle = '#000';
        ctx.font = 'bold 8px sans-serif';
        ctx.textAlign = 'center';
        ctx.textBaseline = 'middle';
        ctx.fillText('?', ann.x_px, ann.y_px);
      }
    },

    canvasClick(event) {
      if (!this.canvas || !this.ctx) return;
      if (this._didDrag) { this._didDrag = false; return; } // was a drag, not a click
      const rect = this.canvas.getBoundingClientRect();
      const cx = event.clientX - rect.left;
      const cy = event.clientY - rect.top;
      // Convert to image coordinates
      const ix = (cx - this.viewX) / this.viewScale;
      const iy = (cy - this.viewY) / this.viewScale;

      // Check if click hits an existing annotation
      for (const ann of this.annotations) {
        if (!ann.x_px || !ann.y_px) continue;
        const dist = Math.hypot(ann.x_px - ix, ann.y_px - iy);
        if (dist < 15 / this.viewScale) {
          this.selectedAnnotation = (this.selectedAnnotation?.id === ann.id) ? null : ann;
          this.drawCanvas();
          return;
        }
      }

      // Add new annotation if species selected
      if (this.selectedSpecies) {
        this.addAnnotation(Math.round(ix), Math.round(iy), parseInt(this.selectedSpecies));
      }
    },

    async addAnnotation(x, y, speciesId) {
      const payload = { x_px: x, y_px: y, species_id: speciesId, source: 'manual' };
      if (this.blindMode && this.blindReviewerId) payload.reviewer_id = this.blindReviewerId;
      const r = await fetch(`/api/annotations/image/${this.currentImage.id}`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      });
      if (r.ok) {
        const ann = await r.json();
        this.annotations.push(ann);
        this._undoPush({ type: 'add', id: ann.id });
        this.drawCanvas();
      }
    },

    canvasMouseMove(event) {
      if (this.panning) {
        const dx = event.clientX - this.panStart.x;
        const dy = event.clientY - this.panStart.y;
        this.viewX += dx;
        this.viewY += dy;
        this.panStart = { x: event.clientX, y: event.clientY };
        this.drawCanvas();
      } else if (this._dragOrigin && event.buttons === 1) {
        // Upgrade a held click to a pan once it moves >5 px
        const dx = event.clientX - this._dragOrigin.x;
        const dy = event.clientY - this._dragOrigin.y;
        if (Math.hypot(dx, dy) > 5) {
          this.panning = true;
          this._didDrag = true;
          this.panStart = { x: event.clientX, y: event.clientY };
        }
      }
    },

    panStart(event) {
      // Track every left-click press so drag-to-pan can activate on mousemove.
      this._dragOrigin = { x: event.clientX, y: event.clientY };
      this._didDrag = false;
      // Middle-click or Alt+click starts panning immediately.
      if (event.button === 1 || event.altKey) {
        this.panning = true;
        this.panStart = { x: event.clientX, y: event.clientY };
      }
    },

    panEnd() {
      this.panning = false;
      this._dragOrigin = null;
    },

    canvasZoom(event) {
      if (!this.canvas) return;
      // ctrlKey=true means pinch gesture on trackpad (or Ctrl+scroll with mouse).
      // Otherwise treat as two-finger swipe → pan.
      if (event.ctrlKey || event.metaKey) {
        const rect = this.canvas.getBoundingClientRect();
        const mx = event.clientX - rect.left;
        const my = event.clientY - rect.top;
        const factor = event.deltaY < 0 ? 1.15 : 1 / 1.15;
        this.viewX = mx + (this.viewX - mx) * factor;
        this.viewY = my + (this.viewY - my) * factor;
        this.viewScale *= factor;
      } else {
        // Two-finger swipe: pan by delta
        this.viewX -= event.deltaX;
        this.viewY -= event.deltaY;
      }
      this.drawCanvas();
    },

    zoomStep(factor) {
      if (!this.canvas) return;
      const cx = this.canvas.width / 2;
      const cy = this.canvas.height / 2;
      this.viewX = cx + (this.viewX - cx) * factor;
      this.viewY = cy + (this.viewY - cy) * factor;
      this.viewScale *= factor;
      this.drawCanvas();
    },

    zoomReset() {
      if (!this.canvas || !this.nativeW) return;
      const scaleX = this.canvas.width / this.nativeW;
      const scaleY = this.canvas.height / this.nativeH;
      this.viewScale = Math.min(scaleX, scaleY);
      this.viewX = (this.canvas.width - this.nativeW * this.viewScale) / 2;
      this.viewY = (this.canvas.height - this.nativeH * this.viewScale) / 2;
      this.drawCanvas();
    },

    // ── Artifact lightbox zoom / pan ──────────────────────────────────────
    // Image is flex-centred; transform: translate(panX,panY) scale(scale)
    // with transform-origin:50% 50% (default). Pan values are in screen px
    // relative to the flex-centred position.
    openArtifact(url) {
      this.artifactZoom = url;
      this.artifactScale = 1;
      this.artifactTransX = 0;
      this.artifactTransY = 0;
      this._artifactDrag = null;
    },
    closeArtifact() {
      this.artifactZoom = null;
      this._artifactDrag = null;
    },
    artifactWheel(e) {
      const factor = e.deltaY < 0 ? 1.25 : 1 / 1.25;
      const newScale = Math.max(0.1, Math.min(10, this.artifactScale * factor));
      const ratio = newScale / this.artifactScale;
      // Cursor relative to overlay centre (the flex origin)
      const rect = e.currentTarget.getBoundingClientRect();
      const cx = e.clientX - rect.left - rect.width / 2;
      const cy = e.clientY - rect.top - rect.height / 2;
      // Keep the point under the cursor fixed: newPan = cursor - (cursor - pan)*ratio
      this.artifactTransX = cx - (cx - this.artifactTransX) * ratio;
      this.artifactTransY = cy - (cy - this.artifactTransY) * ratio;
      this.artifactScale = newScale;
    },
    artifactDragStart(e) {
      if (e.button !== 0 || !this.artifactZoom) return;
      e.preventDefault();
      this._artifactDrag = { x: e.clientX - this.artifactTransX, y: e.clientY - this.artifactTransY };
    },
    artifactDragMove(e) {
      if (!this._artifactDrag) return;
      this.artifactTransX = e.clientX - this._artifactDrag.x;
      this.artifactTransY = e.clientY - this._artifactDrag.y;
    },
    artifactDragEnd() { this._artifactDrag = null; },

    // ──────────────────────────────────────────────────────
    // Settings
    // ──────────────────────────────────────────────────────

    async loadSettings() {
      try {
        const r = await fetch('/api/settings');
        if (r.ok) {
          this.settings = await r.json();
          this.activeSpecies = (this.settings.species || [])
            .filter(s => s.active && !s.is_undifferentiated);
        }
      } catch {}
    },

    async saveSettings() {
      const r = await fetch('/api/settings', {
        method: 'PUT',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(this.settings),
      });
      if (r.ok) {
        this.settingsSaved = true;
        this.activeSpecies = (this.settings.species || [])
          .filter(s => s.active && !s.is_undifferentiated);
        setTimeout(() => { this.settingsSaved = false; }, 2500);
      }
    },

    async restoreBackup(event) {
      const file = event.target.files[0];
      if (!file) return;
      const fd = new FormData();
      fd.append('file', file);
      const r = await fetch('/api/settings/restore', { method: 'POST', body: fd });
      if (r.ok) {
        const result = await r.json();
        alert(`Restored successfully. Backup date: ${result.backup_date || 'unknown'}`);
        await this.loadSettings();
        await this.loadImages();
      } else {
        const err = await r.json();
        alert('Restore failed: ' + err.detail);
      }
      event.target.value = '';
    },

    // ──────────────────────────────────────────────────────
    // Training
    // ──────────────────────────────────────────────────────

    async loadTrainStatus() {
      try {
        const [statusRes, metricsRes, artifactsRes, progressRes, beforeRes] = await Promise.all([
          fetch('/api/train/status'),
          fetch('/api/train/metrics'),
          fetch('/api/train/artifacts'),
          fetch('/api/train/progress'),
          fetch('/api/train/metrics-before'),
        ]);
        if (statusRes.ok) this.trainStatus = await statusRes.json();
        if (metricsRes.ok) {
          const m = await metricsRes.json();
          if (m && !m.message) this.trainMetrics = m;
        }
        if (artifactsRes.ok) {
          const a = await artifactsRes.json();
          this.trainArtifacts = a.available || [];
        }
        if (progressRes.ok) {
          this.trainProgress = await progressRes.json();
        }
        if (beforeRes.ok) {
          const b = await beforeRes.json();
          this.trainMetricsBefore = Object.keys(b).length > 0 ? b : null;
        }
      } catch {}
    },

    // ──────────────────────────────────────────────────────
    // Barnacle grid
    // ──────────────────────────────────────────────────────

    async loadBarnacleGrid() {
      this.barnacleGridLoading = true;
      try {
        const params = new URLSearchParams({
          limit: 100,
          offset: this.barnacleGridOffset,
          sort: this.barnacleSort,
        });
        if (this.barnacleFilter.species_id !== '') params.set('species_id', this.barnacleFilter.species_id);
        if (this.barnacleFilter.uncertain !== '') params.set('uncertain', this.barnacleFilter.uncertain);
        if (this.barnacleFilter.image_id !== '') params.set('image_id', this.barnacleFilter.image_id);
        const r = await fetch('/api/annotations/browse?' + params);
        if (r.ok) this.barnacleGrid = await r.json();
      } finally {
        this.barnacleGridLoading = false;
      }
    },

    selectBarnacle(ann) {
      this.selectedBarnacle = ann;
    },

    async setBarnacleSpecies(annotationId, speciesId) {
      await fetch(`/api/annotations/${annotationId}`, {
        method: 'PUT',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ species_id: speciesId, species_uncertain: false, reviewer_confirmed: true }),
      });
      // Update in-place
      const ann = this.barnacleGrid.items.find(a => a.id === annotationId);
      if (ann) { ann.species_id = speciesId; ann.species_uncertain = false; ann.reviewer_confirmed = true; }
      if (this.selectedBarnacle?.id === annotationId) {
        this.selectedBarnacle = { ...this.selectedBarnacle, species_id: speciesId, species_uncertain: false };
      }
    },

    speciesName(speciesId) {
      const sp = (this.settings?.species || []).find(s => s.id === speciesId);
      return sp ? sp.name : (speciesId === null ? 'Unclassified' : `Species ${speciesId}`);
    },

    speciesColor(speciesId) {
      const sp = (this.settings?.species || []).find(s => s.id === speciesId);
      return sp ? sp.display_color_hex : '#888888';
    },

    async startTraining() {
      if (!confirm('Start YOLO model training? This may take several hours.')) return;
      const r = await fetch('/api/train/run', { method: 'POST' });
      if (r.ok) {
        this.trainStatus.training_running = true;
        this.trainProgress = { status: 'running', current_epoch: 0, total_epochs: null };
        this._pollTraining();
        this._pollTrainingProgress();
      } else {
        const err = await r.json();
        alert('Could not start training: ' + (err.detail || 'unknown error'));
      }
    },

    _pollTraining() {
      if (this.trainPollTimer) clearInterval(this.trainPollTimer);
      this.trainPollTimer = setInterval(async () => {
        await this.loadTrainStatus();
        if (!this.trainStatus.training_running) {
          clearInterval(this.trainPollTimer);
          this.trainPollTimer = null;
          // Also stop the faster progress poll
          if (this.trainProgressTimer) {
            clearInterval(this.trainProgressTimer);
            this.trainProgressTimer = null;
          }
        }
      }, 30000);
    },

    _pollTrainingProgress() {
      if (this.trainProgressTimer) clearInterval(this.trainProgressTimer);
      this.trainProgressTimer = setInterval(async () => {
        try {
          const r = await fetch('/api/train/progress');
          if (r.ok) {
            this.trainProgress = await r.json();
            const done = this.trainProgress.status === 'complete' ||
                         this.trainProgress.status === 'error';
            if (done) {
              clearInterval(this.trainProgressTimer);
              this.trainProgressTimer = null;
              // Refresh full status so metrics update too
              await this.loadTrainStatus();
            }
          }
        } catch {}
      }, 5000);
    },

    // Computed helper for the before/after comparison table rows
    get beforeAfterRows() {
      const before = this.trainMetricsBefore;
      const after  = this.trainMetrics?.live_metrics;
      if (!before || !after) return [];
      return [
        { label: 'mAP50 (box)',  before: before.mAP50_box,  after: after.mAP50_box },
        { label: 'mAP50 (mask)', before: before.mAP50_mask, after: after.mAP50_seg },
        { label: 'Precision',    before: before.precision,   after: after.precision },
        { label: 'Recall',       before: before.recall,      after: after.recall },
      ];
    },

    // Auto-poll metrics when training page is active and training is running
    get trainingPageActive() {
      return this.page === 'training';
    },
  };
}
