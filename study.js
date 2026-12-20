/* Study curriculum UI: TOC, lesson flow, recall cards, local progress, print. */
(function () {
  const lessons = window.STUDY_LESSONS || [];
  const $ = (id) => document.getElementById(id);

  function studyState() {
    state.studyDone ??= {};
    state.studyQuiz ??= {};
    if (state.studyCurrent === undefined) state.studyCurrent = null;
    return state;
  }

  function lessonIndex(id) {
    return lessons.findIndex((l) => l.id === id);
  }

  function currentLesson() {
    studyState();
    return lessons[lessonIndex(state.studyCurrent)] || lessons[0];
  }

  function doneCount() {
    studyState();
    return lessons.filter((l) => state.studyDone[l.id]).length;
  }

  function parseHash() {
    const h = (location.hash || "").replace(/^#/, "");
    if (!h) return null;
    const [mode, id] = h.split("/");
    return { mode, id };
  }

  function writeHash(mode, id) {
    const next = id ? `#${mode}/${id}` : `#${mode}`;
    if (location.hash !== next) history.replaceState(null, "", next);
  }

  function renderToc() {
    studyState();
    const n = doneCount();
    let html =
      '<div class="tag">Study path</div>' +
      `<div class="study-progress-label"><span>${n}/${lessons.length} lessons</span><span>${Math.round((100 * n) / Math.max(1, lessons.length))}%</span></div>` +
      `<progress max="${lessons.length}" value="${n}"></progress>` +
      '<p class="print-hint print-hide"><button class="nav" onclick="Study.printLesson()">Print this lesson</button>' +
      '<button class="nav" onclick="Study.printAll()">Print full curriculum</button></p>' +
      '<button class="nav" onclick="Study.showHome()">Overview</button>' +
      '<div class="study-toc">';
    let last = "";
    lessons.forEach((l, i) => {
      if (l.moduleTitle !== last) {
        html += `<div class="study-mod">Module ${l.module}. ${l.moduleTitle}</div>`;
        last = l.moduleTitle;
      }
      const active = state.studyCurrent === l.id ? "active" : "";
      const mark = state.studyDone[l.id] ? "✓" : "○";
      html += `<button class="nav ${active}" onclick="Study.open('${l.id}')">${mark} ${i + 1}. ${l.title}</button>`;
    });
    html += "</div>";
    $("nav").innerHTML = html;
  }

  function quizHtml(lesson) {
    studyState();
    const saved = state.studyQuiz[lesson.id] || {};
    return (
      '<section class="recall"><h3>Check your understanding</h3>' +
      "<p>Answer from memory first, then reveal. These cards are for recall, not XP.</p>" +
      lesson.quiz
        .map((item, i) => {
          const open = saved[i] ? "open" : "";
          return `<div class="qa-card ${open}" id="qa-${lesson.id}-${i}">
            <p><b>Q${i + 1}.</b> ${item.q}</p>
            <div class="qa-actions print-hide">
              <button onclick="Study.reveal('${lesson.id}',${i})">${saved[i] ? "Hide answer" : "Reveal answer"}</button>
            </div>
            <div class="answer"><b>Answer.</b> ${item.a}</div>
          </div>`;
        })
        .join("") +
      "</section>"
    );
  }

  function lessonHtml(lesson, idx) {
    const prev = lessons[idx - 1];
    const next = lessons[idx + 1];
    const complete = !!state.studyDone[lesson.id];
    return `<div class="lesson-kicker"><div class="tag">Module ${lesson.module} · ${lesson.moduleTitle}</div>
      <span class="muted">${lesson.minutes} min read · lesson ${idx + 1} of ${lessons.length}</span></div>
      <h2>${lesson.title}</h2>
      <div class="study-body">${lesson.html}</div>
      ${quizHtml(lesson)}
      <div class="study-complete print-hide">
        <button class="primary" onclick="Study.toggleComplete('${lesson.id}')">${complete ? "Marked complete" : "Mark lesson complete"}</button>
        <span class="muted">${complete ? "Saved in this browser." : "Progress stays in localStorage on this device."}</span>
      </div>
      <div class="study-nav print-hide">
        <button ${prev ? `onclick="Study.open('${prev.id}')"` : "disabled"}>Previous lesson</button>
        <button class="primary" ${next ? `onclick="Study.open('${next.id}')"` : "disabled"}>${next ? "Next lesson" : "End of curriculum"}</button>
      </div>`;
  }

  function homeHtml() {
    const modules = [];
    lessons.forEach((l) => {
      let m = modules.find((x) => x.n === l.module);
      if (!m) {
        m = { n: l.module, title: l.moduleTitle, lessons: [] };
        modules.push(m);
      }
      m.lessons.push(l);
    });
    return `<div class="study-home"><div class="tag">From-scratch GPU study curriculum</div>
      <h2>Learn the machine, then the kernels, then the systems</h2>
      <p class="lede">Five modules, in order. Each lesson is written to be read on this page: diagrams, worked numbers, annotated code, pitfalls, and recall cards. Campaign missions stay on the Campaign tab.</p>
      <div class="grid">
        <div class="stat"><b>${lessons.length}</b>lessons</div>
        <div class="stat"><b>${doneCount()}</b>complete</div>
        <div class="stat"><b>5</b>modules</div>
      </div>
      ${modules
        .map(
          (m) => `<section class="mod-card"><h3>Module ${m.n}. ${m.title}</h3>
          <ol>${m.lessons.map((l) => `<li><a onclick="Study.open('${l.id}')">${l.title}</a>${state.studyDone[l.id] ? " · done" : ""}</li>`).join("")}</ol>
        </section>`
        )
        .join("")}
      <p><button class="primary" onclick="Study.open('${lessons[0].id}')">Start Module 1</button></p></div>`;
  }

  function showHome() {
    mode = "study";
    studyState();
    renderToc();
    $("content").innerHTML = homeHtml();
    writeHash("study");
    stats();
  }

  function open(id) {
    const idx = lessonIndex(id);
    if (idx < 0) return showHome();
    studyState();
    state.studyCurrent = id;
    save();
    mode = "study";
    renderToc();
    $("content").innerHTML = lessonHtml(lessons[idx], idx);
    writeHash("study", id);
    window.scrollTo(0, 0);
    stats();
  }

  function reveal(id, i) {
    studyState();
    state.studyQuiz[id] ??= {};
    state.studyQuiz[id][i] = !state.studyQuiz[id][i];
    save();
    const card = document.getElementById(`qa-${id}-${i}`);
    if (!card) return;
    card.classList.toggle("open", !!state.studyQuiz[id][i]);
    const btn = card.querySelector("button");
    if (btn) btn.textContent = state.studyQuiz[id][i] ? "Hide answer" : "Reveal answer";
  }

  function toggleComplete(id) {
    studyState();
    if (state.studyDone[id]) delete state.studyDone[id];
    else state.studyDone[id] = Date.now();
    save();
    open(id);
  }

  function printLesson() {
    document.body.classList.remove("study-print-all");
    window.print();
  }

  function printAll() {
    studyState();
    mode = "study";
    document.body.classList.add("study-print-all");
    $("content").innerHTML = lessons
      .map((lesson, idx) => `<article class="print-lesson">${lessonHtml(lesson, idx)}</article>`)
      .join("");
    window.print();
    document.body.classList.remove("study-print-all");
    if (state.studyCurrent) open(state.studyCurrent);
    else showHome();
  }

  function enterFromNav() {
    const parsed = parseHash();
    if (parsed && parsed.mode === "study" && parsed.id) open(parsed.id);
    else showHome();
  }

  window.Study = {
    lessons,
    showHome,
    open,
    reveal,
    toggleComplete,
    printLesson,
    printAll,
    enterFromNav,
    renderToc,
    parseHash,
  };

  window.addEventListener("hashchange", () => {
    const parsed = parseHash();
    if (!parsed) return;
    if (parsed.mode === "study") {
      if (parsed.id) open(parsed.id);
      else showHome();
    } else if (parsed.mode === "sim") show("sim");
    else if (parsed.mode === "review") show("review");
    else if (parsed.mode === "campaign" || parsed.mode === "lesson") show("lesson");
  });
})();
