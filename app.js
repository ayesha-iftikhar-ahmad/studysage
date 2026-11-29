// StudySage — on-device AI study buddy.
// Summarisation: Xenova/distilbart-cnn-6-6 · Q&A: Xenova/distilbert-base-uncased-distilled-squad
// Quiz & flashcards: on-device NLP pipeline over the user's own notes.
// No data ever leaves the device. No API key. No server.
//
// `transformers` is vendored locally (vendor/transformers.min.js,
// @xenova/transformers 2.17.2, ES module build) — no CDN dependency.
import { pipeline, env } from './vendor/transformers.min.js';
// ONNX Runtime .wasm files live in the same vendor/ folder.
env.backends.onnx.wasm.wasmPaths = new URL('./vendor/', import.meta.url).href;
import { STOP, sentences, words, shuffle, chunkText, extractTerms, defSentence, buildQuiz, buildCards } from './nlp.js';

env.allowLocalModels = false;

const SUM_MODEL = 'Xenova/distilbart-cnn-6-6';
const QA_MODEL = 'Xenova/distilbert-base-uncased-distilled-squad';
const SUM_BEAMS = 1; // greedy: much faster on-device, quality stays good

const $ = (id) => document.getElementById(id);
const notesEl = $('notes'), wordCountEl = $('wordCount');
const loadBtn = $('loadBtn'), engineMeta = $('engineMeta'), engineStatus = $('engineStatus');
const loadProgress = $('loadProgress'), loadFill = $('loadFill'), loadLabel = $('loadLabel');
const analyzeBtn = $('analyzeBtn'), workProgress = $('workProgress'), workFill = $('workFill'), workLabel = $('workLabel');
const resultsCard = $('resultsCard');

let summarizer = null, qa = null, modelsLoading = false;
let state = { notes: '', summary: '', terms: [], quiz: [], cards: [], cardIdx: 0, score: 0, answered: 0 };

// ---------- samples ----------
const SAMPLES = {
  photosynthesis: `Photosynthesis is the process by which green plants convert sunlight, water and carbon dioxide into glucose and oxygen. It takes place mainly in the leaves, inside organelles called chloroplasts. Chlorophyll, the green pigment in chloroplasts, absorbs light energy, mostly in the blue and red parts of the spectrum. Photosynthesis has two main stages. The light-dependent reactions take place in the thylakoid membranes and produce ATP and NADPH. The Calvin cycle, or light-independent reactions, takes place in the stroma and uses ATP and NADPH to fix carbon dioxide into glucose. The overall equation is 6CO2 + 6H2O + light energy -> C6H12O6 + 6O2. Factors that affect the rate of photosynthesis include light intensity, carbon dioxide concentration and temperature. If any one of these is too low, it becomes the limiting factor and the rate cannot increase.`,
  python: `A function in Python is a reusable block of code that performs a specific task. You define a function with the def keyword, followed by the function name and parentheses. Parameters are the values a function accepts, written inside the parentheses when you define it. Arguments are the actual values you pass when you call the function. A function can return a value with the return statement. If there is no return statement, the function returns None. Variables created inside a function are local variables and cannot be used outside it. Variables created outside a function are global variables and can be read from inside a function. A lambda is a small anonymous function written with the lambda keyword, often used for short one-line operations. Functions help you avoid repeating code, and they make programs easier to read, test and fix.`,
  revolution: `The French Revolution began in 1789, when France was in deep financial crisis and the people were burdened by heavy taxes. French society was divided into three estates. The First Estate was the clergy, the Second Estate was the nobility, and the Third Estate was everyone else, including peasants, workers and the middle class. Although the Third Estate made up about 98 percent of the population, it had almost no political power. On 14 July 1789, a crowd in Paris stormed the Bastille prison, a symbol of royal power. In August 1789 the National Assembly adopted the Declaration of the Rights of Man and of the Citizen, which proclaimed that all men are born free and equal in rights. The Revolution abolished feudal privileges, ended the absolute monarchy, and eventually led to the rise of Napoleon Bonaparte. Its ideas of liberty, equality and fraternity spread across Europe and influenced revolutions around the world.`,
};

// ---------- helpers ----------
const esc = (s) => s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
const setWork = (pct, label) => { workProgress.classList.add('on'); workFill.style.width = pct + '%'; workLabel.textContent = label; };
const hideWork = () => workProgress.classList.remove('on');

// ---------- model loading ----------
function progressHandler(prefix) {
  return (data) => {
    if (data.status === 'progress' && data.total) {
      const pct = Math.round((data.loaded / data.total) * 100);
      loadProgress.classList.add('on');
      loadFill.style.width = pct + '%';
      loadLabel.textContent = `${prefix}: ${data.file} — ${pct}%`;
    }
  };
}
async function loadModels() {
  if (summarizer && qa) return true;
  if (modelsLoading) return false;
  modelsLoading = true;
  loadBtn.disabled = true;
  engineMeta.textContent = 'Loading AI engine… first load downloads the models, then they are cached.';
  try {
    if (!summarizer) summarizer = await pipeline('summarization', SUM_MODEL, { progress_callback: progressHandler('Summariser') });
    if (!qa) qa = await pipeline('question-answering', QA_MODEL, { progress_callback: progressHandler('Answerer') });
    loadProgress.classList.remove('on');
    engineStatus.classList.remove('hidden');
    engineStatus.classList.add('ready');
    engineStatus.textContent = '✅ AI engine ready — summariser + question answerer loaded on your device. Your notes never leave this page.';
    engineMeta.textContent = 'Ready.';
    return true;
  } catch (e) {
    loadProgress.classList.remove('on');
    engineMeta.textContent = 'Could not load the AI models — check your connection and try again. ' + (e.message || e);
    loadBtn.disabled = false;
    modelsLoading = false;
    return false;
  }
}
loadBtn.addEventListener('click', loadModels);

// ---------- summarisation (chunked, map-reduce) ----------
async function summarizeNotes(text) {
  const chunks = chunkText(text);
  const parts = [];
  for (let i = 0; i < chunks.length; i++) {
    setWork(15 + Math.round(55 * (i / chunks.length)), `Summarising part ${i + 1} of ${chunks.length}…`);
    const out = await summarizer(chunks[i], { max_new_tokens: 110, min_new_tokens: 30, num_beams: SUM_BEAMS });
    parts.push(out[0].summary_text.trim());
  }
  let summary = parts.join(' ');
  if (parts.length > 1) {
    setWork(72, 'Combining into one summary…');
    const out = await summarizer(summary, { max_new_tokens: 120, min_new_tokens: 40, num_beams: SUM_BEAMS });
    summary = out[0].summary_text.trim();
  }
  return summary;
}

// ---------- analysis ----------
analyzeBtn.addEventListener('click', async () => {
  const text = notesEl.value.trim();
  const wc = words(text).length;
  if (wc < 30) { alert('Please paste at least 30 words of notes first — or try a sample below.'); return; }
  analyzeBtn.disabled = true;
  try {
    setWork(5, 'Loading AI engine…');
    const ok = await loadModels();
    if (!ok) return;
    state.notes = text;
    setWork(10, 'Reading your notes…');
    const summary = await summarizeNotes(text);
    state.summary = summary;
    setWork(78, 'Building your quiz & flashcards…');
    state.terms = extractTerms(text);
    state.quiz = buildQuiz(text, state.terms);
    state.cards = buildCards(text, state.terms);
    state.cardIdx = 0; state.score = 0; state.answered = 0;
    renderAll();
    resultsCard.classList.remove('hidden');
    resultsCard.scrollIntoView({ behavior: 'smooth' });
  } finally {
    hideWork();
    analyzeBtn.disabled = false;
  }
});

// ---------- rendering ----------
function renderAll() {
  $('summaryText').textContent = state.summary;
  $('keyList').innerHTML = sentences(state.summary).slice(0, 5).map(s => `<li>${esc(s)}</li>`).join('') || '<li>No key points found.</li>';
  $('quizCount').textContent = state.quiz.length ? `(${state.quiz.length})` : '';
  $('cardCount').textContent = state.cards.length ? `(${state.cards.length})` : '';
  renderQuiz();
  renderCard();
}
function renderQuiz() {
  const box = $('quizBox');
  if (!state.quiz.length) { box.innerHTML = '<p class="empty">Not enough key terms found to build a quiz — try longer notes.</p>'; return; }
  box.innerHTML = '<div class="score hidden" id="quizScore"></div>' + state.quiz.map((q, i) => {
    if (q.type === 'mcq') {
      return `<div class="q" data-qi="${i}"><div class="qtext">${i + 1}. Which term fits here?</div>
        <div style="margin-bottom:10px">${esc(q.sentence)}</div>
        ${q.options.map(o => `<button class="opt" data-opt="${esc(o)}">${esc(o)}</button>`).join('')}</div>`;
    }
    const before = esc(q.before ?? ''), after = esc(q.after ?? '');
    return `<div class="q" data-qi="${i}"><div class="qtext">${i + 1}. Fill in the blank</div>
      <div>${before}<input class="blank-input" data-blank="${i}" placeholder="your answer"> ${after}</div>
      <div class="row"><button class="btn ghost small" data-check="${i}">Check</button></div>
      <div class="blank-result" id="blankRes${i}"></div></div>`;
  }).join('');
  box.querySelectorAll('.opt').forEach(btn => btn.addEventListener('click', () => {
    const qEl = btn.closest('.q'), qi = +qEl.dataset.qi, q = state.quiz[qi];
    if (qEl.dataset.done) return;
    qEl.dataset.done = '1';
    qEl.querySelectorAll('.opt').forEach(b => {
      b.disabled = true;
      if (b.dataset.opt === q.answer) b.classList.add('correct');
      else if (b === btn) b.classList.add('wrong');
    });
    state.answered++;
    if (btn.dataset.opt === q.answer) state.score++;
    maybeShowScore();
  }));
  box.querySelectorAll('[data-check]').forEach(btn => btn.addEventListener('click', () => {
    const i = +btn.dataset.check, q = state.quiz[i], qEl = btn.closest('.q');
    if (qEl.dataset.done) return;
    const input = qEl.querySelector('.blank-input');
    const res = $('blankRes' + i);
    qEl.dataset.done = '1';
    input.disabled = true; btn.disabled = true;
    const ok = input.value.trim().toLowerCase() === q.term.toLowerCase();
    res.textContent = ok ? '✅ Correct!' : `❌ The answer is: ${q.term}`;
    res.classList.add(ok ? 'ok' : 'no');
    state.answered++;
    if (ok) state.score++;
    maybeShowScore();
  }));
}
function maybeShowScore() {
  const total = state.quiz.length;
  if (state.answered >= total) {
    const el = $('quizScore');
    el.classList.remove('hidden');
    el.textContent = `Your score: ${state.score} / ${total} ${state.score === total ? '— perfect! 🎉' : state.score >= total * 0.7 ? '— great work!' : '— good try, review the summary and retry!'}`;
  }
}
$('retryQuiz').addEventListener('click', () => {
  state.quiz = buildQuiz(state.notes, state.terms);
  state.score = 0; state.answered = 0;
  renderQuiz();
});
function renderCard() {
  if (!state.cards.length) {
    $('cardFront').textContent = 'No flashcards yet';
    $('cardBack').textContent = 'Analyse longer notes to generate flashcards.';
    $('cardPos').textContent = '';
    return;
  }
  const c = state.cards[state.cardIdx];
  $('flashcard').classList.remove('flipped');
  $('cardFront').textContent = c.term;
  $('cardBack').textContent = c.def;
  $('cardPos').textContent = `${state.cardIdx + 1} / ${state.cards.length}`;
}
$('flashcard').addEventListener('click', () => $('flashcard').classList.toggle('flipped'));
$('prevCard').addEventListener('click', () => { state.cardIdx = (state.cardIdx - 1 + state.cards.length) % state.cards.length; renderCard(); });
$('nextCard').addEventListener('click', () => { state.cardIdx = (state.cardIdx + 1) % state.cards.length; renderCard(); });
$('shuffleCards').addEventListener('click', () => { state.cards = shuffle(state.cards); state.cardIdx = 0; renderCard(); });

// ---------- tabs ----------
document.querySelectorAll('.tab').forEach(tab => tab.addEventListener('click', () => {
  document.querySelectorAll('.tab').forEach(t => t.classList.remove('active'));
  document.querySelectorAll('.panel').forEach(p => p.classList.remove('active'));
  tab.classList.add('active');
  $('panel-' + tab.dataset.tab).classList.add('active');
}));

// ---------- ask your notes ----------
async function askQuestion() {
  const q = $('askInput').value.trim();
  if (!q) return;
  const out = $('askOut');
  if (!qa) { out.innerHTML = '<p class="empty">Load the AI engine first (Analyse your notes).</p>'; return; }
  out.innerHTML = '<p class="empty">Thinking…</p>';
  // retrieve the most relevant sentences as context (512-token limit)
  const qWords = new Set(words(q).filter(w => !STOP.has(w)));
  const scored = sentences(state.notes).map(s => {
    const sw = new Set(words(s));
    let n = 0; qWords.forEach(w => { if (sw.has(w)) n++; });
    return { s, n };
  }).filter(x => x.n > 0).sort((a, b) => b.n - a.n).slice(0, 8);
  const context = (scored.length ? scored.map(x => x.s) : sentences(state.notes).slice(0, 8)).join(' ');
  try {
    const ans = await qa(q, context.slice(0, 3000));
    out.innerHTML = `<div class="answer"><div class="a">${esc(ans.answer)}</div>
      <div class="src">From your notes: “${esc(context.slice(0, 220))}${context.length > 220 ? '…' : ''}”</div>
      <div class="conf">Confidence: ${Math.round(ans.score * 100)}%</div></div>`;
  } catch (e) {
    out.innerHTML = '<p class="empty">Could not answer that — try rephrasing the question.</p>';
  }
}
$('askBtn').addEventListener('click', askQuestion);
$('askInput').addEventListener('keydown', (e) => { if (e.key === 'Enter') askQuestion(); });

// ---------- input wiring ----------
notesEl.addEventListener('input', () => {
  wordCountEl.textContent = `${words(notesEl.value.trim()).length} words`;
});
document.querySelectorAll('.sample-chip').forEach(chip => chip.addEventListener('click', () => {
  notesEl.value = SAMPLES[chip.dataset.sample];
  notesEl.dispatchEvent(new Event('input'));
  notesEl.scrollIntoView({ behavior: 'smooth', block: 'center' });
}));
$('clearBtn').addEventListener('click', () => { notesEl.value = ''; notesEl.dispatchEvent(new Event('input')); });
$('fileInput').addEventListener('change', (e) => {
  const f = e.target.files[0];
  if (!f) return;
  const r = new FileReader();
  r.onload = () => { notesEl.value = r.result; notesEl.dispatchEvent(new Event('input')); };
  r.readAsText(f);
});
$('copySummary').addEventListener('click', async () => {
  try { await navigator.clipboard.writeText(state.summary); $('copySummary').textContent = 'Copied ✓'; setTimeout(() => $('copySummary').textContent = 'Copy summary', 1500); } catch (e) { /* clipboard unavailable */ }
});
