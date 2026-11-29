// StudySage NLP pipeline — pure functions, no DOM, no models.
// Extracts key terms from the user's notes and builds quiz questions
// and flashcards around them. Testable in Node: `node test-nlp.mjs`.

export const STOP = new Set(('a,an,the,and,or,but,if,then,else,when,while,of,at,by,for,with,about,into,through,after,over,between,out,against,during,without,before,under,around,among,is,are,was,were,be,been,being,have,has,had,do,does,did,will,would,shall,should,can,could,may,might,must,i,you,he,she,it,we,they,this,that,these,those,there,here,what,which,who,whom,how,why,not,no,yes,as,from,to,in,on,its,our,your,his,her,their,my,me,him,us,them,also,more,most,other,some,any,each,all,only,own,same,so,than,too,very,just,now,one,two,three,first,second,third,per,via,etc,eg,ie').split(','));

export const sentences = (t) => t.replace(/\s+/g, ' ').match(/[^.!?]+[.!?]+["')\]]*\s*/g)?.map(s => s.trim()).filter(s => s.length > 15) || [];
export const words = (t) => (t.toLowerCase().match(/[a-z][a-z\-]{2,}/g) || []);
export const shuffle = (a) => { for (let i = a.length - 1; i > 0; i--) { const j = Math.floor(Math.random() * (i + 1)); [a[i], a[j]] = [a[j], a[i]]; } return a; };
const escapeRegExp = (s) => s.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');

// Split notes into chunks of <= maxChars at sentence boundaries (for the summariser).
export function chunkText(text, maxChars = 900) {
  const sents = sentences(text);
  const chunks = []; let cur = '';
  for (const s of sents) {
    if ((cur + ' ' + s).length > maxChars && cur) { chunks.push(cur.trim()); cur = s; }
    else cur += ' ' + s;
  }
  if (cur.trim()) chunks.push(cur.trim());
  return chunks;
}

const DEF_RE = /\b(is|are|called|refers to|means|known as)\b/;

// Key terms: frequent meaningful words and two-word phrases, boosted when
// they appear in a definition-style sentence ("X is ...", "X, called ...").
export function extractTerms(text) {
  const sents = sentences(text);
  const freq = new Map();
  for (const w of words(text)) if (!STOP.has(w)) freq.set(w, (freq.get(w) || 0) + 1);
  const tokens = text.toLowerCase().match(/[a-z][a-z\-]{2,}/g) || [];
  const bigramFreq = new Map();
  for (let i = 0; i < tokens.length - 1; i++) {
    const a = tokens[i], b = tokens[i + 1];
    if (!STOP.has(a) && !STOP.has(b)) {
      const bi = a + ' ' + b;
      bigramFreq.set(bi, (bigramFreq.get(bi) || 0) + 1);
    }
  }
  const scored = [];
  const addTerm = (term, f) => {
    const inDef = sents.some(s => s.toLowerCase().includes(term) && DEF_RE.test(s.toLowerCase()));
    const score = f * (term.includes(' ') ? 2.2 : 1) + (inDef ? 1.5 : 0) + term.length * 0.02;
    scored.push({ term, score });
  };
  for (const [w, f] of freq) if (f >= 2 || sents.some(s => s.toLowerCase().includes(w) && DEF_RE.test(s.toLowerCase()))) addTerm(w, f);
  for (const [b, f] of bigramFreq) if (f >= 2) addTerm(b, f);
  scored.sort((a, b) => b.score - a.score);
  const picked = [];
  for (const t of scored) {
    if (picked.length >= 12) break;
    if (!t.term.includes(' ') && picked.some(p => p.term.endsWith(' ' + t.term) || p.term.startsWith(t.term + ' '))) continue;
    picked.push(t);
  }
  return picked.map(p => p.term);
}

export const defSentence = (text, term) => {
  const s = sentences(text).find(s => s.toLowerCase().includes(term.toLowerCase()));
  return s || '';
};

// Quiz: up to 4 multiple-choice ("which term fits this sentence?") and
// up to 4 fill-in-the-blank questions, shuffled.
export function buildQuiz(text, terms) {
  const termRe = (term) => new RegExp('\\b' + escapeRegExp(term) + 's?\\b', 'i');
  const pool = terms.filter(t => defSentence(text, t));
  const chosen = shuffle([...pool]).slice(0, 4);
  const quiz = [];
  for (const term of chosen) {
    const s = defSentence(text, term);
    const blanked = s.replace(termRe(term), '_____');
    if (blanked === s) continue;
    const others = shuffle(terms.filter(t => t !== term)).slice(0, 3);
    quiz.push({ type: 'mcq', term, sentence: blanked, options: shuffle([term, ...others]), answer: term });
  }
  const blanks = shuffle([...pool]).slice(0, 4);
  for (const term of blanks) {
    if (!quiz.some(q => q.term === term && q.type === 'mcq')) {
      const s = defSentence(text, term);
      const m = s.match(termRe(term));
      if (!m) continue;
      quiz.push({ type: 'blank', term, sentence: s, before: s.slice(0, m.index), after: s.slice(m.index + m[0].length) });
    }
  }
  return shuffle(quiz).slice(0, 8);
}

// Flashcards: term on the front, its defining sentence on the back.
export function buildCards(text, terms) {
  return terms.slice(0, 10).map(t => ({ term: t, def: defSentence(text, t) })).filter(c => c.def);
}
