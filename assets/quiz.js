// Quiz component. Markup:
// <div class="quiz" data-answer="1"><p class="q">Question</p>
//   <button>A</button><button>B</button>... <p class="why">Explanation</p></div>
// data-answer is the 0-based index of the correct button. Optional <p class="score" id="score"></p>.
document.querySelectorAll('.quiz').forEach((quiz) => {
  const answer = Number(quiz.dataset.answer);
  const buttons = [...quiz.querySelectorAll('button')];
  buttons.forEach((btn, i) => btn.addEventListener('click', () => {
    if (quiz.classList.contains('done')) return;
    quiz.classList.add('done');
    quiz.dataset.correct = i === answer ? '1' : '0';
    btn.classList.add(i === answer ? 'right' : 'wrong');
    buttons[answer].classList.add('right');
    const score = document.getElementById('score');
    if (score) {
      const all = document.querySelectorAll('.quiz');
      const done = document.querySelectorAll('.quiz.done');
      const right = document.querySelectorAll('.quiz[data-correct="1"]');
      score.textContent = `${right.length} / ${done.length} correct (${all.length} total)`;
    }
  }));
});
