export const $ = (selector, root = document) => root.querySelector(selector);
export const $$ = (selector, root = document) => Array.from(root.querySelectorAll(selector));

export function initCore() {
  const root = document.documentElement;
  $(".wiki-language-switch")?.addEventListener("click", event => {
    const link = event.target.closest?.("a[data-wiki-language]");
    if (!link) return;
    const target = new URL(link.href);
    target.search = window.location.search;
    target.hash = window.location.hash || $("[data-toc-links] a[data-current]")?.hash || "";
    link.href = target.href;
  });
  if (Object.hasOwn(root.dataset, "galleryWiki")) return;

  const english = root.lang === "en";
  let savedTheme;
  try { savedTheme = localStorage.getItem("wiki-theme"); } catch { /* Storage can be disabled. */ }
  if (savedTheme === "dark" || savedTheme === "light") {
    root.dataset.theme = savedTheme;
  } else if (window.matchMedia("(prefers-color-scheme: dark)").matches) {
    root.dataset.theme = "dark";
  }

  const syncThemeLabel = () => {
    const label = $("[data-theme-label]");
    if (label) label.textContent = root.dataset.theme === "dark"
      ? (english ? "Light" : "浅色")
      : (english ? "Dark" : "深色");
  };

  syncThemeLabel();
  $("[data-theme-toggle]")?.addEventListener("click", () => {
    const next = root.dataset.theme === "dark" ? "light" : "dark";
    root.dataset.theme = next;
    try { localStorage.setItem("wiki-theme", next); } catch { /* The visible theme still changes. */ }
    syncThemeLabel();
  });
}
