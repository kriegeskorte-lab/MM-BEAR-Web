(() => {
  'use strict';

  /* 1. Cortical Rotation & Stimulus Clips (respects prefers-reduced-motion) */
  const brainImages = Array.from(document.querySelectorAll('.brain-motion'));
  const stimulusVideos = Array.from(document.querySelectorAll('.stimulus-tile video'));
  const reducedMotionQuery = window.matchMedia('(prefers-reduced-motion: reduce)');

  const syncMotion = () => {
    const brainSrc = reducedMotionQuery.matches ? 'assets/brain-poster.png' : 'assets/brain-rotation.webp';
    brainImages.forEach((img) => {
      img.src = brainSrc;
    });
    stimulusVideos.forEach((video) => {
      if (reducedMotionQuery.matches) {
        video.pause();
      } else {
        video.play().catch(() => {});
      }
    });
  };

  reducedMotionQuery.addEventListener('change', syncMotion);
  syncMotion();

  /* 2. BibTeX Copy with Clear Inline Feedback */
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
