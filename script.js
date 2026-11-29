const copyButton = document.querySelector('#copy');
const status = document.querySelector('#copy-status');
copyButton.addEventListener('click', async () => {
  try {
    await navigator.clipboard.writeText(document.querySelector('#bibtex').textContent);
    status.textContent = 'Citation copied.';
  } catch {
    status.textContent = 'Could not copy automatically. Please select the citation and copy it.';
  }
});

const brainImage = document.querySelector('#brain-image');
const motionPreference = window.matchMedia('(prefers-reduced-motion: reduce)');
const updateBrainMotion = () => {
  brainImage.src = motionPreference.matches ? 'assets/brain-poster.png' : 'assets/brain-rotation.webp';
};
updateBrainMotion();
motionPreference.addEventListener('change', updateBrainMotion);
