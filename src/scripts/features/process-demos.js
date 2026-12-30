import { $, $$ } from "../core.js";

const stepTimeMs = 3800;

export function initProcessDemos() {
  for (const demo of $$("[data-process-demo]")) {
    const steps = $$("[data-process-step]", demo);
    const frames = $$("[data-process-frame]", demo);
    const prev = $("[data-process-prev]", demo);
    const next = $("[data-process-next]", demo);
    const play = $("[data-process-play]", demo);
    const playLabel = $("[data-play-label]", play);
    const pauseLabel = $("[data-pause-label]", play);
    const status = $("[data-process-status]", demo);
    const last = steps.length - 1;
    let current = 0;
    let timer = null;

    function show(index, announce = true) {
      current = index;
      demo.dataset.processState = String(index);
      for (const [position, step] of steps.entries()) {
        const selected = position === index;
        step.setAttribute("aria-pressed", String(selected));
        frames[position].hidden = !selected;
      }
      prev.setAttribute("aria-disabled", String(index === 0));
      next.setAttribute("aria-disabled", String(index === last));
      if (announce) status.textContent = `${steps[index].textContent.trim()} (${index + 1}/${steps.length})`;
    }

    function setPlaying(playing) {
      play.setAttribute("aria-pressed", String(playing));
      playLabel.hidden = playing;
      pauseLabel.hidden = !playing;
    }

    function stop() {
      if (timer === null) return;
      window.clearInterval(timer);
      timer = null;
      setPlaying(false);
    }

    function goTo(index) {
      if (index < 0 || index > last) return;
      stop();
      show(index);
    }

    steps.forEach((button, index) => button.addEventListener("click", () => goTo(index)));
    prev.addEventListener("click", () => goTo(current - 1));
    next.addEventListener("click", () => goTo(current + 1));
    play.addEventListener("click", () => {
      if (timer !== null) {
        stop();
        return;
      }
      if (current === last) show(0);
      setPlaying(true);
      timer = window.setInterval(() => {
        show(current + 1);
        if (current === last) stop();
      }, stepTimeMs);
    });
    document.addEventListener("visibilitychange", () => {
      if (document.hidden) stop();
    });
    window.addEventListener("pagehide", stop);

    show(0, false);
    for (const controls of $$("[data-process-controls]", demo)) controls.hidden = false;
    demo.dataset.processReady = "";
  }
}
