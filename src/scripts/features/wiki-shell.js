import { $, $$ } from "../core.js";

function isPlainClick(event) {
  return !event.defaultPrevented && event.button === 0
    && !event.metaKey && !event.ctrlKey && !event.shiftKey && !event.altKey;
}

function openContainingDetails(target) {
  const nearest = target.closest("details:not([open])");
  for (let details = nearest; details; details = details.parentElement?.closest("details:not([open])")) {
    details.open = true;
  }
  return nearest !== null;
}

function revealFragment() {
  let id;
  try {
    id = decodeURIComponent(location.hash.slice(1));
  } catch {
    return;
  }
  const target = document.getElementById(id);
  if (target?.closest("main") && openContainingDetails(target)) target.scrollIntoView();
}

function initPageToc(english) {
  const toc = $("[data-wiki-toc]");
  const headings = $$("main h2[id]").filter(heading => !heading.closest("#page-evidence"));
  if (!toc || !headings.length) return;

  const label = node => node.textContent.replace(/\s+/g, " ").trim();
  const bodyLinks = [];
  const groups = new Map();
  const links = new Map();
  for (const heading of headings) {
    const link = document.createElement("a");
    link.href = `#${heading.id}`;
    link.textContent = label(heading);
    link.addEventListener("click", event => {
      if (!isPlainClick(event)) return;
      openContainingDetails(heading);
      heading.tabIndex = -1;
      toc.open = false;
    });
    links.set(heading, link);

    const disclosure = heading.closest("details.guide-resources");
    if (!disclosure) {
      bodyLinks.push(link);
      continue;
    }
    if (!groups.has(disclosure)) {
      const group = document.createElement("details");
      group.className = "wiki-toc-group";
      const summary = document.createElement("summary");
      summary.textContent = label($(":scope > summary", disclosure) ?? heading);
      const entries = document.createElement("div");
      entries.className = "wiki-toc-group-links";
      group.append(summary, entries);
      groups.set(disclosure, { group, entries });
    }
    groups.get(disclosure).entries.append(link);
  }

  $("[data-toc-count]", toc).textContent = bodyLinks.length
    ? (english ? String(bodyLinks.length) : `${bodyLinks.length} 节`)
    : "";
  $("[data-toc-links]", toc).replaceChildren(...bodyLinks, ...Array.from(groups.values(), item => item.group));
  toc.hidden = false;

  const observer = new IntersectionObserver(entries => {
    const current = entries.find(entry => entry.isIntersecting)?.target;
    if (!current) return;
    for (const [heading, link] of links) link.toggleAttribute("data-current", heading === current);
  }, { rootMargin: "-15% 0px -65% 0px" });
  headings.forEach(heading => observer.observe(heading));
}

export function initWikiShell(sectionTitles) {
  let findSearchResults;
  let loading = false;
  const english = document.documentElement.lang === "en";
  const searchDialog = $("[data-search-dialog]");
  const libraryDialog = $("[data-library-dialog]");
  const search = $("[data-global-search]");
  const status = $("[data-global-search-count]");
  const results = $("[data-global-search-results]");
  const renderMatches = () => {
    const matches = findSearchResults(search.value);
    const noun = search.value.trim() ? "result" : "topic";
    status.textContent = english
      ? `${matches.length} ${noun}${matches.length === 1 ? "" : "s"}`
      : search.value.trim() ? `${matches.length} 条相关结果` : `${matches.length} 篇专题`;
    results.replaceChildren(...matches.map(entry => {
      const link = document.createElement("a");
      link.href = entry.href;
      const title = document.createElement("strong");
      title.textContent = entry.title;
      const summary = document.createElement("span");
      summary.textContent = entry.summary;
      link.append(title, summary);
      return link;
    }));
    if (!matches.length) {
      const empty = document.createElement("p");
      empty.textContent = english ? "No matching results." : "没有匹配结果。";
      results.append(empty);
    }
  };
  const renderSearch = async () => {
    if (findSearchResults) {
      renderMatches();
      return;
    }
    if (loading) return;
    loading = true;
    status.textContent = english ? "Loading search…" : "正在加载搜索…";
    results.setAttribute("aria-busy", "true");
    try {
      const [{ searchIndex }, { createWikiSearch }] = await Promise.all([
        import("../data/search-index.js"), import("./section-search.js"),
      ]);
      findSearchResults = createWikiSearch(searchIndex, sectionTitles);
      renderMatches();
    } catch {
      status.textContent = english ? "Search could not load. Reload this page to try again." : "搜索加载失败，请刷新页面重试。";
    } finally {
      loading = false;
      results.removeAttribute("aria-busy");
    }
  };
  $("[data-open-search]").addEventListener("click", () => {
    renderSearch();
    searchDialog.showModal();
    search.focus();
  });
  $("[data-open-library]").addEventListener("click", () => libraryDialog.showModal());
  search.addEventListener("input", renderSearch);
  results.addEventListener("click", event => {
    if (event.target.closest?.("a") && isPlainClick(event)) searchDialog.close("navigate");
  });
  [searchDialog, libraryDialog].forEach(dialog => {
    $("[data-close-dialog]", dialog).addEventListener("click", () => dialog.close());
    dialog.addEventListener("keydown", event => {
      if (event.key === "Escape") {
        event.preventDefault();
        dialog.close();
      }
    });
    dialog.addEventListener("close", () => {
      if (dialog.returnValue === "navigate") {
        dialog.returnValue = "";
        return;
      }
      $(dialog === searchDialog ? "[data-open-search]" : "[data-open-library]").focus({ preventScroll: true });
    });
    dialog.addEventListener("click", event => {
      const bounds = dialog.getBoundingClientRect();
      if (event.target === dialog && (event.clientX < bounds.left || event.clientX > bounds.right || event.clientY < bounds.top || event.clientY > bounds.bottom)) dialog.close();
    });
  });

  const library = $(".wiki-library");
  const selectedPage = $("[aria-current=page]", library);
  if (selectedPage && library.clientHeight) {
    const relativeTop = selectedPage.getBoundingClientRect().top - library.getBoundingClientRect().top;
    if (relativeTop > library.clientHeight - 60) library.scrollTop = relativeTop - library.clientHeight / 2;
  }

  initPageToc(english);
  revealFragment();
  window.addEventListener("hashchange", revealFragment);

  const scrollRegions = new Set();
  // Some feature modules populate their table after the shared shell starts.
  // Observe the authored container even while it is still empty.
  $$(".math-display, main .compare-wrap, main pre:not([tabindex])").forEach(region => scrollRegions.add(region));
  $$("main table").forEach(table => {
    let container = table.parentElement;
    while (container && container.tagName !== "MAIN") {
      if (["auto", "scroll"].includes(getComputedStyle(container).overflowX)) {
        scrollRegions.add(container);
        break;
      }
      container = container.parentElement;
    }
  });
  const resizeObserver = new ResizeObserver(entries => {
    entries.forEach(({ target }) => {
      const overflowing = target.scrollWidth > target.clientWidth + 1;
      if (overflowing) {
        target.tabIndex = 0;
        target.setAttribute("role", "region");
        const heading = target.closest("section")?.querySelector("h2");
        const label = target.matches("pre") ? (english ? "Code" : "代码")
          : target.classList.contains("math-display") ? (english ? "Equation" : "公式")
          : (english ? "Table" : "表格");
        const topic = heading?.textContent.trim() || (english ? "Content" : "内容");
        target.setAttribute("aria-label", english ? `${topic}, ${label}` : `${topic}：${label}`);
      } else {
        target.removeAttribute("tabindex");
        target.removeAttribute("role");
        target.removeAttribute("aria-label");
      }
    });
  });
  scrollRegions.forEach(region => resizeObserver.observe(region));
}
