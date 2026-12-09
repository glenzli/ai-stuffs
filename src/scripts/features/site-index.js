import { $ } from "../core.js";
import { searchIndex } from "../data/search-index.js";

export function initSiteIndex() {
    const search = $("[data-site-search]");
    const results = $("[data-site-index-results]");
    if (!search || !results) return;
    const english = document.documentElement.lang === "en";

    const render = () => {
      const raw = search.value.trim().toLowerCase();
      const matches = raw
        ? searchIndex.filter((entry) =>
          `${entry.title} ${entry.summary} ${entry.terms}`.toLowerCase().includes(raw),
        ).sort((a, b) => b.priority - a.priority)
        : searchIndex.filter((entry) => entry.priority >= 8).sort((a, b) => b.priority - a.priority);
      $("[data-site-index-count]").textContent = raw
        ? (english ? `${matches.length} ${matches.length === 1 ? "result" : "results"}` : `找到 ${matches.length} 个页面`)
        : (english ? "Popular topics" : "常用入口");
      const links = matches.map(entry => {
        const link = document.createElement("a");
        link.href = entry.href;
        const title = document.createElement("strong");
        title.textContent = entry.title;
        const summary = document.createElement("span");
        summary.textContent = entry.summary;
        link.append(title, summary);
        return link;
      });
      if (!links.length) {
        const empty = document.createElement("p");
        empty.className = "site-index-empty";
        empty.textContent = english
          ? 'No results. Try "GQA", "OOM", "RLVR", or "tokenizer".'
          : "没有找到。试搜 “GQA”“OOM”“RLVR”“tokenizer” 或清空搜索。";
        links.push(empty);
      }
      results.replaceChildren(...links);
    };
    search.addEventListener("input", render);
    render();
}
