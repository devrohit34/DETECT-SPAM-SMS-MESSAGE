/**
 * SpamGuard NB — Frontend Logic
 * ================================
 * Handles:
 *  - Character counter
 *  - Sample message injection
 *  - API call to /predict
 *  - Result rendering (verdict, confidence bar, preprocessing details)
 *  - Particle background generation
 *  - Toast notifications
 */

/* ── DOM References ─────────────────────────────────────────────────────── */
const textarea      = document.getElementById('smsInput');
const charCount     = document.getElementById('charCount');
const analyseBtn    = document.getElementById('analyseBtn');
const clearBtn      = document.getElementById('clearBtn');
const resultCard    = document.getElementById('resultCard');
const verdict       = document.getElementById('verdict');
const verdictIcon   = document.getElementById('verdictIcon');
const verdictLabel  = document.getElementById('verdictLabel');
const verdictSub    = document.getElementById('verdictSub');
const confValue     = document.getElementById('confValue');
const confBar       = document.getElementById('confBar');
const processedText = document.getElementById('processedText');
const detailsToggle = document.getElementById('detailsToggle');
const detailsPanel  = document.getElementById('detailsPanel');


/* ── Character Counter ───────────────────────────────────────────────────── */
textarea.addEventListener('input', () => {
  const len = textarea.value.length;
  charCount.textContent = len;
  // Warn user when approaching limit
  charCount.style.color = len > 450 ? '#e05c6a' : '';
});


/* ── Sample Message Injection ────────────────────────────────────────────── */
document.querySelectorAll('.sample-btn').forEach(btn => {
  btn.addEventListener('click', () => {
    const msg = btn.dataset.msg;
    textarea.value = msg;
    charCount.textContent = msg.length;
    textarea.focus();
  });
});


/* ── Clear Button ────────────────────────────────────────────────────────── */
clearBtn.addEventListener('click', () => {
  textarea.value     = '';
  charCount.textContent = '0';
  charCount.style.color = '';
  resultCard.hidden  = true;
  textarea.focus();
});


/* ── Analyse Button ──────────────────────────────────────────────────────── */
analyseBtn.addEventListener('click', analyseMessage);

// Allow Ctrl+Enter to trigger analysis
textarea.addEventListener('keydown', e => {
  if ((e.ctrlKey || e.metaKey) && e.key === 'Enter') analyseMessage();
});


/**
 * Send the SMS text to the Flask /predict endpoint and render results.
 */
async function analyseMessage() {
  const message = textarea.value.trim();

  // ── Client-side validation ───────────────────────────────────────────────
  if (!message) {
    showToast('Please enter an SMS message first.', 'error');
    textarea.focus();
    return;
  }
  if (message.length < 3) {
    showToast('Message is too short to classify.', 'error');
    return;
  }

  // ── Loading state ────────────────────────────────────────────────────────
  setLoading(true);

  try {
    // ── API call ─────────────────────────────────────────────────────────
    const response = await fetch('/predict', {
      method:  'POST',
      headers: { 'Content-Type': 'application/json' },
      body:    JSON.stringify({ message })
    });

    const data = await response.json();

    if (!response.ok) {
      throw new Error(data.error || 'Server error. Please try again.');
    }

    // ── Render result ─────────────────────────────────────────────────────
    renderResult(data);

  } catch (err) {
    showToast(err.message || 'Could not reach the server.', 'error');
    console.error('Predict error:', err);
  } finally {
    setLoading(false);
  }
}


/**
 * Render the prediction result into the result card.
 * @param {Object} data - Response from /predict endpoint
 */
function renderResult(data) {
  const { result, confidence, processed, is_spam } = data;

  // ── Show card ────────────────────────────────────────────────────────────
  resultCard.hidden = false;

  // Scroll into view smoothly
  resultCard.scrollIntoView({ behavior: 'smooth', block: 'nearest' });

  // ── Verdict ──────────────────────────────────────────────────────────────
  verdict.className = 'verdict ' + (is_spam ? 'spam' : 'ham');
  verdictIcon.textContent = is_spam ? '🚨' : '✅';
  verdictLabel.textContent = result;          // "Spam" or "Not Spam"
  verdictSub.textContent  = is_spam
    ? 'This message contains characteristics commonly found in spam.'
    : 'This message appears to be a legitimate SMS (ham).';

  // ── Confidence bar ───────────────────────────────────────────────────────
  confValue.textContent = `${confidence}%`;

  // Animate bar from 0 → confidence
  confBar.className = 'conf-bar-fill' + (is_spam ? ' spam' : '');
  confBar.style.width = '0%';
  // Small delay triggers CSS transition
  requestAnimationFrame(() => {
    requestAnimationFrame(() => {
      confBar.style.width = `${confidence}%`;
    });
  });

  // ── Preprocessing details ─────────────────────────────────────────────────
  processedText.textContent = processed || '(empty after preprocessing)';

  // Collapse details panel on each new result
  detailsPanel.hidden           = true;
  detailsToggle.setAttribute('aria-expanded', 'false');
}


/* ── Details Toggle ──────────────────────────────────────────────────────── */
detailsToggle.addEventListener('click', () => {
  const open = detailsToggle.getAttribute('aria-expanded') === 'true';
  detailsToggle.setAttribute('aria-expanded', String(!open));
  detailsPanel.hidden = open;
});


/* ── Loading State ────────────────────────────────────────────────────────── */
/**
 * Toggle the loading/disabled state of the analyse button.
 * @param {boolean} loading
 */
function setLoading(loading) {
  analyseBtn.disabled = loading;
  if (loading) {
    analyseBtn.classList.add('loading');
    analyseBtn.querySelector('.btn-text').textContent = 'Analysing';
  } else {
    analyseBtn.classList.remove('loading');
    analyseBtn.querySelector('.btn-text').textContent = 'Analyse Message';
  }
}


/* ── Toast Notifications ─────────────────────────────────────────────────── */
/**
 * Show a temporary toast notification.
 * @param {string} message  - Text to display
 * @param {'info'|'error'} type
 */
function showToast(message, type = 'info') {
  // Remove any existing toast
  document.querySelector('.toast')?.remove();

  const toast = document.createElement('div');
  toast.className = `toast${type === 'error' ? ' toast--error' : ''}`;
  toast.textContent = message;
  document.body.appendChild(toast);

  // Auto-remove after animation ends (3 seconds total)
  setTimeout(() => toast.remove(), 3100);
}


/* ── Particle Background ─────────────────────────────────────────────────── */
(function initParticles() {
  const container = document.getElementById('particles');
  const COUNT     = 28;

  for (let i = 0; i < COUNT; i++) {
    const p    = document.createElement('div');
    p.className = 'particle';

    // Random horizontal position
    p.style.left  = `${Math.random() * 100}%`;

    // Random size variation
    const size = Math.random() * 2 + 1;
    p.style.width  = `${size}px`;
    p.style.height = `${size}px`;

    // Random animation duration (6–14s) and delay (0–12s)
    p.style.setProperty('--dur',   `${6 + Math.random() * 8}s`);
    p.style.setProperty('--delay', `${Math.random() * 12}s`);

    // Alternate colour for a few particles
    if (Math.random() > 0.7) p.style.background = '#7ec8e3';
    if (Math.random() > 0.9) p.style.background = '#e05c6a';

    container.appendChild(p);
  }
})();
