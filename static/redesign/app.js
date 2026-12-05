/* Still Annotation Workbench - Client Interactions
 * Progressive enhancement: word/char counters, contrasting pair radio strip,
 * IME-safe keyboard submit, inline token attribution highlighting (XSS-safe),
 * table filtering/sorting, and shared-term cross-passage highlighting.
 */

(() => {
  const MAX_CHARS = 5000;

  /* ------------------------------------------------------------------------
   * 1. Sticky Header Scroll State
   * ------------------------------------------------------------------------ */
  const siteHeader = document.querySelector('.site-header');
  if (siteHeader) {
    const syncHeader = () => {
      siteHeader.classList.toggle('is-scrolled', window.scrollY > 8);
    };
    syncHeader();
    window.addEventListener('scroll', syncHeader, { passive: true });
  }

  /* ------------------------------------------------------------------------
   * 2. Passage Inputs, Word/Character Counters & Validation Clearing
   * ------------------------------------------------------------------------ */
  const form = document.getElementById('inspect-form');
  const textA = document.getElementById('text');
  const textB = document.getElementById('text_b');
  const counterA = document.getElementById('counter');
  const counterB = document.getElementById('counter-b');
  const wordA = document.getElementById('word-count-a');
  const wordB = document.getElementById('word-count-b');
  const presetRadios = Array.from(document.querySelectorAll('.preset-radio'));
  const presetNoteBar = document.getElementById('preset-note-bar');
  const presetNoteText = document.getElementById('preset-note');
  const submitBtn = document.getElementById('submit');
  const clearBtn = document.getElementById('clear');
  const swapBtn = document.getElementById('swap-passages');

  function countWords(value) {
    const trimmed = value.trim();
    return trimmed ? trimmed.split(/\s+/).length : 0;
  }

  function updateFieldMeta(input, counterEl, wordEl) {
    if (!input) return;
    const len = input.value.length;
    const words = countWords(input.value);
    if (counterEl) {
      counterEl.textContent = `${len.toLocaleString()} / ${MAX_CHARS.toLocaleString()}`;
    }
    if (wordEl) {
      if (words === 0) {
        wordEl.textContent = '0 words';
        wordEl.classList.remove('is-short');
      } else if (words < 10) {
        wordEl.textContent = `${words} ${words === 1 ? 'word' : 'words'} (short input)`;
        wordEl.classList.add('is-short');
      } else {
        wordEl.textContent = `${words.toLocaleString()} words`;
        wordEl.classList.remove('is-short');
      }
    }
  }

  function clearPresetSelection() {
    presetRadios.forEach((radio) => {
      radio.checked = false;
    });
    if (presetNoteBar) presetNoteBar.hidden = true;
    if (presetNoteText) presetNoteText.textContent = '';
  }

  function syncMatchingPresetOnLoad() {
    if (!textA || !textB) return;
    const currentA = textA.value.trim();
    const currentB = textB.value.trim();
    if (!currentA && !currentB) return;
    const match = presetRadios.find(
      (radio) =>
        (radio.dataset.textA || '').trim() === currentA &&
        (radio.dataset.textB || '').trim() === currentB
    );
    if (match) {
      match.checked = true;
      if (presetNoteText && presetNoteBar && match.dataset.note) {
        presetNoteText.textContent = match.dataset.note;
        presetNoteBar.hidden = false;
      }
    }
  }

  if (textA) {
    updateFieldMeta(textA, counterA, wordA);
    textA.addEventListener('input', () => {
      updateFieldMeta(textA, counterA, wordA);
      if (textA.getAttribute('aria-invalid') === 'true' && textA.value.trim()) {
        textA.removeAttribute('aria-invalid');
      }
      clearPresetSelection();
    });
  }

  if (textB) {
    updateFieldMeta(textB, counterB, wordB);
    textB.addEventListener('input', () => {
      updateFieldMeta(textB, counterB, wordB);
      if (textB.getAttribute('aria-invalid') === 'true') {
        textB.removeAttribute('aria-invalid');
      }
      clearPresetSelection();
    });
  }

  syncMatchingPresetOnLoad();

  /* Contrasting pair segmented radio strip */
  presetRadios.forEach((radio) => {
    radio.addEventListener('change', () => {
      if (!radio.checked || !textA || !textB) return;
      textA.value = radio.dataset.textA || '';
      textB.value = radio.dataset.textB || '';
      updateFieldMeta(textA, counterA, wordA);
      updateFieldMeta(textB, counterB, wordB);
      textA.removeAttribute('aria-invalid');
      textB.removeAttribute('aria-invalid');
      if (presetNoteText && presetNoteBar) {
        presetNoteText.textContent = radio.dataset.note || '';
        presetNoteBar.hidden = !radio.dataset.note;
      }
    });
  });

  /* IME-safe Ctrl+Enter / Cmd+Enter submit from textareas */
  [textA, textB].forEach((field) => {
    if (!field || !form) return;
    field.addEventListener('keydown', (event) => {
      if (event.isComposing) return;
      if ((event.ctrlKey || event.metaKey) && event.key === 'Enter') {
        event.preventDefault();
        form.requestSubmit();
      }
    });
  });

  if (swapBtn && textA && textB) {
    swapBtn.addEventListener('click', () => {
      const prevA = textA.value;
      textA.value = textB.value;
      textB.value = prevA;
      updateFieldMeta(textA, counterA, wordA);
      updateFieldMeta(textB, counterB, wordB);
      clearPresetSelection();
      textA.focus();
    });
  }

  if (clearBtn) {
    clearBtn.addEventListener('click', () => {
      window.location.assign('/');
    });
  }

  if (form && submitBtn) {
    form.addEventListener('submit', () => {
      submitBtn.disabled = true;
      submitBtn.textContent = 'Analyzing...';
    });

    window.addEventListener('pageshow', () => {
      submitBtn.disabled = false;
      submitBtn.textContent = 'Inspect language signals';
    });
  }

  /* ------------------------------------------------------------------------
   * 3. Inline Passage Token Highlighting & Bidirectional Table Sync (XSS-safe)
   * ------------------------------------------------------------------------ */
  function escapeRegex(value) {
    return value.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
  }

  const slotRegistry = [];
  const sharedTermButtons = Array.from(document.querySelectorAll('.shared-term-btn'));
  let pinnedSharedTerm = null;

  function clearSharedPin() {
    pinnedSharedTerm = null;
    sharedTermButtons.forEach((btn) => {
      btn.setAttribute('aria-pressed', 'false');
    });
  }

  document.querySelectorAll('.result-sheet[data-slot]').forEach((sheet) => {
    const slotId = sheet.dataset.slot;
    const passageEl = sheet.querySelector('.annotated-passage');
    const readoutEl = sheet.querySelector('.token-readout');
    const table = sheet.querySelector('table.contrib-table');
    const tbody = table ? table.querySelector('tbody') : null;
    if (!table || !tbody) return;

    const rows = Array.from(tbody.querySelectorAll('tr[data-term]'));
    const termMap = new Map();
    let pinnedSlotTerm = null;

    rows.forEach((row, index) => {
      row.dataset.origIndex = String(index);
      const term = (row.dataset.term || '').toLowerCase();
      if (!term) return;
      termMap.set(term, {
        term: row.dataset.term,
        direction: row.dataset.direction,
        contrib: row.dataset.contrib,
        row,
      });
    });

    /* Build inline token marks strictly with DOM text nodes + native button (never innerHTML) */
    const marksByTerm = new Map();
    if (passageEl && termMap.size > 0) {
      const rawText = passageEl.textContent || '';
      const sortedTerms = Array.from(termMap.keys()).sort((a, b) => b.length - a.length);
      const pattern = new RegExp(`\\b(${sortedTerms.map(escapeRegex).join('|')})\\b`, 'gi');

      const fragment = document.createDocumentFragment();
      let lastIndex = 0;
      let match;

      while ((match = pattern.exec(rawText)) !== null) {
        if (match.index > lastIndex) {
          fragment.appendChild(document.createTextNode(rawText.slice(lastIndex, match.index)));
        }
        const matchedText = match[0];
        const key = matchedText.toLowerCase();
        const info = termMap.get(key);

        if (info) {
          const mark = document.createElement('mark');
          mark.className = `token-mark ${info.direction === 'pos' ? 'is-pos' : 'is-neg'}`;
          mark.dataset.term = key;

          const btn = document.createElement('button');
          btn.type = 'button';
          btn.className = 'token-btn';
          btn.dataset.term = key;
          btn.setAttribute('aria-pressed', 'false');
          const dirLabel = info.direction === 'pos' ? 'toward Class 1' : 'toward Class 0';
          btn.setAttribute('aria-label', `${matchedText}, contribution ${info.contrib} ${dirLabel}`);
          btn.title = `${info.term}: ${info.contrib}`;
          btn.appendChild(document.createTextNode(matchedText));

          mark.appendChild(btn);
          fragment.appendChild(mark);

          if (!marksByTerm.has(key)) marksByTerm.set(key, []);
          marksByTerm.get(key).push(mark);
        } else {
          fragment.appendChild(document.createTextNode(matchedText));
        }
        lastIndex = pattern.lastIndex;
      }

      if (lastIndex < rawText.length) {
        fragment.appendChild(document.createTextNode(rawText.slice(lastIndex)));
      }

      passageEl.replaceChildren(fragment);
    }

    function setActiveTerm(key, isPinned = false) {
      rows.forEach((row) => {
        row.classList.toggle('is-highlighted', Boolean(key) && row.dataset.term.toLowerCase() === key);
      });
      marksByTerm.forEach((marks, termKey) => {
        const matched = Boolean(key) && termKey === key;
        marks.forEach((mark) => {
          mark.classList.toggle('is-active', matched);
          const btn = mark.querySelector('.token-btn');
          if (btn) {
            btn.setAttribute('aria-pressed', String(matched && isPinned));
          }
        });
      });

      if (readoutEl) {
        const info = key ? termMap.get(key) : null;
        if (info) {
          const dirLabel = info.direction === 'pos' ? 'Class 1' : 'Class 0';
          readoutEl.textContent = `${info.term}: ${info.contrib} (${dirLabel})`;
        } else {
          readoutEl.textContent = '';
        }
      }
    }

    function clearSlotPin() {
      pinnedSlotTerm = null;
      setActiveTerm(null, false);
    }

    function toggleSlotPin(termKey, scrollRowIntoView) {
      clearSharedPin();
      if (pinnedSlotTerm === termKey) {
        clearSlotPin();
        return;
      }
      pinnedSlotTerm = termKey;
      setActiveTerm(termKey, true);
      if (scrollRowIntoView) {
        const info = termMap.get(termKey);
        if (info && info.row && !info.row.hidden) {
          info.row.scrollIntoView({ block: 'nearest', inline: 'nearest' });
        }
      }
    }

    /* Hover / focus preview & click-to-pin from passage token buttons */
    marksByTerm.forEach((marks, termKey) => {
      marks.forEach((mark) => {
        const btn = mark.querySelector('.token-btn');
        mark.addEventListener('mouseenter', () => {
          if (!pinnedSlotTerm && !pinnedSharedTerm) setActiveTerm(termKey, false);
        });
        mark.addEventListener('mouseleave', () => {
          if (!pinnedSlotTerm && !pinnedSharedTerm) setActiveTerm(null, false);
        });
        if (btn) {
          btn.addEventListener('focus', () => {
            if (!pinnedSlotTerm && !pinnedSharedTerm) setActiveTerm(termKey, false);
          });
          btn.addEventListener('blur', () => {
            if (!pinnedSlotTerm && !pinnedSharedTerm) setActiveTerm(null, false);
          });
          btn.addEventListener('click', () => toggleSlotPin(termKey, true));
        }
      });
    });

    /* Hover preview & click-to-pin from table rows */
    rows.forEach((row) => {
      const termKey = (row.dataset.term || '').toLowerCase();
      row.addEventListener('mouseenter', () => {
        if (!pinnedSlotTerm && !pinnedSharedTerm) setActiveTerm(termKey, false);
      });
      row.addEventListener('mouseleave', () => {
        if (!pinnedSlotTerm && !pinnedSharedTerm) setActiveTerm(null, false);
      });
      row.addEventListener('click', () => toggleSlotPin(termKey, false));
    });

    /* Segmented filter & sort controls for the evidence table */
    const filterInputs = Array.from(sheet.querySelectorAll(`input[name="filter-${slotId}"]`));
    const sortInputs = Array.from(sheet.querySelectorAll(`input[name="sort-${slotId}"]`));

    function applyTableControls() {
      const selectedFilter =
        (filterInputs.find((input) => input.checked) || {}).value || 'all';
      const selectedSort =
        (sortInputs.find((input) => input.checked) || {}).value || 'direction';

      const ordered = [...rows];
      if (selectedSort === 'magnitude') {
        ordered.sort(
          (a, b) =>
            Math.abs(parseFloat(b.dataset.contrib || '0')) -
            Math.abs(parseFloat(a.dataset.contrib || '0'))
        );
      } else {
        ordered.sort(
          (a, b) => Number(a.dataset.origIndex) - Number(b.dataset.origIndex)
        );
      }

      ordered.forEach((row) => {
        const dir = row.dataset.direction;
        const visible = selectedFilter === 'all' || selectedFilter === dir;
        row.hidden = !visible;
        tbody.appendChild(row);
      });
    }

    filterInputs.forEach((input) => input.addEventListener('change', applyTableControls));
    sortInputs.forEach((input) => input.addEventListener('change', applyTableControls));

    slotRegistry.push({ setActiveTerm, clearSlotPin, termMap });
  });

  /* ------------------------------------------------------------------------
   * 4. Shared Top Term Cross-Highlighting Across Passage A & Passage B
   * ------------------------------------------------------------------------ */
  function applySharedTerm(key, isPinned = false) {
    sharedTermButtons.forEach((btn) => {
      const isSelected = Boolean(key) && isPinned && btn.dataset.sharedTerm === key;
      btn.setAttribute('aria-pressed', String(isSelected));
    });
    slotRegistry.forEach(({ setActiveTerm }) => setActiveTerm(key, isPinned));
  }

  sharedTermButtons.forEach((btn) => {
    const key = (btn.dataset.sharedTerm || '').toLowerCase();
    btn.addEventListener('mouseenter', () => {
      if (!pinnedSharedTerm) applySharedTerm(key, false);
    });
    btn.addEventListener('mouseleave', () => {
      if (!pinnedSharedTerm) applySharedTerm(null, false);
    });
    btn.addEventListener('click', () => {
      slotRegistry.forEach(({ clearSlotPin }) => clearSlotPin());
      pinnedSharedTerm = pinnedSharedTerm === key ? null : key;
      applySharedTerm(pinnedSharedTerm, Boolean(pinnedSharedTerm));
    });
  });
})();
