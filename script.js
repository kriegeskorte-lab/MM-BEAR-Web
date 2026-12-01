(() => {
  'use strict';

  /* 1. Cortical Rotation & Stimulus Clips (mobile-safe + respects prefers-reduced-motion) */
  const brainImages = Array.from(document.querySelectorAll('.brain-motion'));
  const stimulusGrid = document.querySelector('.stimulus-grid');
  const stimulusVideos = Array.from(document.querySelectorAll('.stimulus-tile video'));
  const reducedMotionQuery = window.matchMedia('(prefers-reduced-motion: reduce)');

  let stimuliInView = true;

  const tryPlayStimuli = () => {
    if (reducedMotionQuery.matches || !stimuliInView || document.hidden) return;
    stimulusVideos.forEach((video) => {
      video.muted = true;
      video.defaultMuted = true;
      video.playsInline = true;
      if (video.readyState === 0) {
        video.load();
      }
      if (video.paused) {
        video.play().catch(() => {});
      }
    });
  };

  const pauseStimuli = () => {
    stimulusVideos.forEach((video) => video.pause());
  };

  stimulusVideos.forEach((video) => {
    video.muted = true;
    video.defaultMuted = true;
    video.playsInline = true;
    video.setAttribute('playsinline', '');
    video.setAttribute('webkit-playsinline', '');
    video.addEventListener('canplay', () => {
      if (!reducedMotionQuery.matches && stimuliInView && !document.hidden && video.paused) {
        video.play().catch(() => {});
      }
    });
  });

  if ('IntersectionObserver' in window && stimulusGrid && stimulusVideos.length > 0) {
    const stimObserver = new IntersectionObserver(
      (entries) => {
        stimuliInView = entries.some((entry) => entry.isIntersecting);
        if (stimuliInView) {
          tryPlayStimuli();
        } else {
          pauseStimuli();
        }
      },
      { rootMargin: '240px 0px', threshold: 0.01 }
    );
    stimObserver.observe(stimulusGrid);
  }

  const unlockMobileVideos = () => {
    tryPlayStimuli();
  };
  window.addEventListener('touchstart', unlockMobileVideos, { passive: true, once: true });
  window.addEventListener('pointerdown', unlockMobileVideos, { passive: true, once: true });
  document.addEventListener('visibilitychange', () => {
    if (document.hidden) {
      pauseStimuli();
    } else {
      tryPlayStimuli();
    }
  });

  const syncMotion = () => {
    const brainSrc = reducedMotionQuery.matches ? 'assets/brain-poster.png' : 'assets/brain-rotation.webp';
    brainImages.forEach((img) => {
      img.src = brainSrc;
    });
    if (reducedMotionQuery.matches) {
      pauseStimuli();
    } else {
      tryPlayStimuli();
    }
  };

  reducedMotionQuery.addEventListener('change', syncMotion);
  syncMotion();

  /* 2. Attention Maps on Stimulus Space Gallery */
  const ATTN_CLIPS = [
    { id: 73, frames: [0, 5, 10, 15] },
    { id: 121, frames: [0, 5, 10, 15] },
    { id: 172, frames: [0, 5, 10, 15] },
    { id: 251, frames: [0, 5, 10, 15] },
    { id: 347, frames: [0, 5, 10, 15] },
    { id: 368, frames: [0, 5, 10, 15] },
    { id: 421, frames: [0, 5, 10, 15] },
    { id: 480, frames: [0, 5, 10, 15] },
    { id: 602, frames: [0, 5, 10, 15] },
    { id: 708, frames: [0, 5, 10, 15] },
  ];

  const framesGrid = document.querySelector('#attn-frames-grid');
  const thumbGrid = document.querySelector('#attn-thumb-grid');
  const clipCounter = document.querySelector('#attn-clip-counter');
  const prevBtn = document.querySelector('#attn-prev');
  const nextBtn = document.querySelector('#attn-next');
  const autoplayBtn = document.querySelector('#attn-autoplay');
  const viewerPanel = document.querySelector('#attn-viewer-panel');

  const AUTOPLAY_MS = 2000;
  let activeClipIndex = 0;
  let userPausedAutoplay = reducedMotionQuery.matches;
  let isPointerInsideGallery = false;
  let autoplayTimer = null;

  const pad2 = (n) => String(n).padStart(2, '0');
  const frameSrc = (clipId, frameId) => `assets/attn_map/video_${clipId}_${frameId}.png`;

  const renderActiveClip = (index) => {
    if (!framesGrid || !thumbGrid) return;
    activeClipIndex = (index + ATTN_CLIPS.length) % ATTN_CLIPS.length;
    const clip = ATTN_CLIPS[activeClipIndex];

    if (clipCounter) clipCounter.textContent = `Clip ${pad2(activeClipIndex + 1)} of ${ATTN_CLIPS.length}`;

    framesGrid.classList.toggle('is-five', clip.frames.length === 5);
    framesGrid.innerHTML = clip.frames
      .map(
        (f) => `
        <figure class="attn-frame">
          <img src="${frameSrc(clip.id, f)}" alt="Attention map overlay on video ${clip.id}, frame ${f}" width="384" height="160">
          <figcaption class="attn-frame-tag">Frame ${f}</figcaption>
        </figure>`
      )
      .join('');

    Array.from(thumbGrid.children).forEach((btn, idx) => {
      const selected = idx === activeClipIndex;
      btn.setAttribute('aria-selected', String(selected));
      btn.tabIndex = selected ? 0 : -1;
      if (selected && thumbGrid.scrollWidth > thumbGrid.clientWidth) {
        const targetLeft = btn.offsetLeft - (thumbGrid.clientWidth - btn.offsetWidth) / 2;
        thumbGrid.scrollTo({ left: Math.max(0, targetLeft), behavior: reducedMotionQuery.matches ? 'auto' : 'smooth' });
      }
    });
  };

  const stopAutoplay = () => {
    if (autoplayTimer !== null) {
      window.clearInterval(autoplayTimer);
      autoplayTimer = null;
    }
  };

  const syncAutoplayButton = () => {
    if (!autoplayBtn) return;
    autoplayBtn.setAttribute('aria-pressed', String(userPausedAutoplay));
    autoplayBtn.setAttribute(
      'aria-label',
      userPausedAutoplay ? 'Resume automatic clip switching' : 'Pause automatic clip switching'
    );
  };

  const syncAutoplay = () => {
    stopAutoplay();
    syncAutoplayButton();
    const shouldRun = thumbGrid && !userPausedAutoplay && !isPointerInsideGallery && !document.hidden;
    if (shouldRun) {
      autoplayTimer = window.setInterval(() => {
        renderActiveClip(activeClipIndex + 1);
      }, AUTOPLAY_MS);
    }
  };

  if (thumbGrid) {
    thumbGrid.innerHTML = ATTN_CLIPS.map(
      (clip, idx) => `
      <button class="attn-thumb" type="button" role="option" aria-selected="${idx === 0}" tabindex="${idx === 0 ? 0 : -1}"
        aria-label="Clip ${idx + 1}, Video ${clip.id}" data-clip-index="${idx}">
        <img src="${frameSrc(clip.id, clip.frames[0])}" alt="" width="384" height="160" loading="lazy">
        <span class="attn-thumb-num">${pad2(idx + 1)}</span>
      </button>`
    ).join('');

    thumbGrid.addEventListener('click', (event) => {
      const btn = event.target.closest('[data-clip-index]');
      if (!btn) return;
      renderActiveClip(Number(btn.dataset.clipIndex));
      syncAutoplay();
    });

    thumbGrid.addEventListener('keydown', (event) => {
      if (event.key === 'ArrowRight') {
        event.preventDefault();
        renderActiveClip(activeClipIndex + 1);
        thumbGrid.children[activeClipIndex]?.focus();
        syncAutoplay();
      } else if (event.key === 'ArrowLeft') {
        event.preventDefault();
        renderActiveClip(activeClipIndex - 1);
        thumbGrid.children[activeClipIndex]?.focus();
        syncAutoplay();
      }
    });

    renderActiveClip(0);
    syncAutoplay();
  }

  if (prevBtn) {
    prevBtn.addEventListener('click', () => {
      renderActiveClip(activeClipIndex - 1);
      syncAutoplay();
    });
  }
  if (nextBtn) {
    nextBtn.addEventListener('click', () => {
      renderActiveClip(activeClipIndex + 1);
      syncAutoplay();
    });
  }
  if (autoplayBtn) {
    autoplayBtn.addEventListener('click', () => {
      userPausedAutoplay = !userPausedAutoplay;
      syncAutoplay();
    });
  }
  if (viewerPanel) {
    viewerPanel.addEventListener('mouseenter', () => {
      isPointerInsideGallery = true;
      stopAutoplay();
    });
    viewerPanel.addEventListener('mouseleave', () => {
      isPointerInsideGallery = false;
      syncAutoplay();
    });
    viewerPanel.addEventListener('focusin', () => {
      isPointerInsideGallery = true;
      stopAutoplay();
    });
    viewerPanel.addEventListener('focusout', (event) => {
      if (!viewerPanel.contains(event.relatedTarget)) {
        isPointerInsideGallery = false;
        syncAutoplay();
      }
    });
  }

  document.addEventListener('visibilitychange', syncAutoplay);
  reducedMotionQuery.addEventListener('change', (event) => {
    userPausedAutoplay = event.matches;
    syncAutoplay();
  });

  /* 3. BibTeX Copy with Clear Inline Feedback */
  const copyBtn = document.querySelector('#copy-bibtex');
  const copyLabel = document.querySelector('#copy-label');
  const copyStatus = document.querySelector('#copy-status');
  const bibtexEl = document.querySelector('#bibtex');
  let resetTimer = null;

  if (copyBtn && copyLabel && bibtexEl) {
    copyBtn.addEventListener('click', async () => {
      try {
        await navigator.clipboard.writeText(bibtexEl.textContent.trim());
        copyBtn.classList.add('is-copied');
        copyLabel.textContent = 'Copied';
        if (copyStatus) copyStatus.textContent = 'BibTeX citation copied to clipboard.';
        clearTimeout(resetTimer);
        resetTimer = window.setTimeout(() => {
          copyBtn.classList.remove('is-copied');
          copyLabel.textContent = 'Copy BibTeX';
        }, 2200);
      } catch {
        if (copyStatus) {
          copyStatus.textContent = 'Unable to copy automatically. Select the BibTeX entry to copy it.';
        }
        copyLabel.textContent = 'Select text';
      }
    });
  }

  /* 3. Subtle Active Section Highlight in Floating Navigation */
  const navLinks = Array.from(document.querySelectorAll('.nav-links a[href^="#"]'));
  const trackedSections = navLinks
    .map((link) => ({
      link,
      section: document.querySelector(link.getAttribute('href')),
    }))
    .filter((item) => item.section);

  if ('IntersectionObserver' in window && trackedSections.length > 0) {
    const observer = new IntersectionObserver(
      (entries) => {
        entries.forEach((entry) => {
          if (!entry.isIntersecting) return;
          trackedSections.forEach(({ link, section }) => {
            link.classList.toggle('is-active', section === entry.target);
          });
        });
      },
      { rootMargin: '-28% 0px -60% 0px', threshold: 0 }
    );

    trackedSections.forEach(({ section }) => observer.observe(section));
  }
})();
