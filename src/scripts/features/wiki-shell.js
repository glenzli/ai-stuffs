import { $, $$ } from "../core.js";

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
  [searchDialog, libraryDialog].forEach(dialog => {
    $("[data-close-dialog]", dialog).addEventListener("click", () => dialog.close());
    dialog.addEventListener("keydown", event => {
      if (event.key === "Escape") {
        event.preventDefault();
        dialog.close();
      }
    });
    dialog.addEventListener("close", () => {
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

  const headings = $$("main h2[id]");
  const toc = $("[data-wiki-toc]");
  if (headings.length) {
    toc.hidden = false;
    $("[data-toc-count]").textContent = english ? String(headings.length) : `${headings.length} 节`;
    const links = headings.map(heading => {
      const link = document.createElement("a");
      link.href = `#${heading.id}`;
      link.textContent = heading.textContent.replace(/\s+/g, " ").trim();
      return link;
    });
    $("[data-toc-links]").replaceChildren(...links);
    const observer = new IntersectionObserver(entries => {
      const current = entries.find(entry => entry.isIntersecting)?.target;
      if (current) links.forEach(link => link.toggleAttribute("data-current", link.hash === `#${current.id}`));
    }, { rootMargin: "-15% 0px -65% 0px" });
    headings.forEach(heading => observer.observe(heading));
  }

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
