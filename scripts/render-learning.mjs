import { learningPath, learningBranches, learningAttachments } from "../src/learning.mjs";
import { pageLabel, wikiGroups } from "../src/wiki.mjs";

const contentsHref = "deep-dive.html";
const esc = value => String(value).replaceAll("&", "&amp;").replaceAll("<", "&lt;").replaceAll(">", "&gt;").replaceAll('"', "&quot;");
const links = items => items.map(([href, label]) => `<a href="${esc(href)}">${esc(label)}</a>`).join("");

export function renderLearningPath() {
  return `<ol class="learning-path">${learningPath.map(chapter => `<li id="learn-${esc(chapter.id)}">
    <h3><a href="${esc(chapter.href)}">${esc(chapter.title)}</a></h3>
    <p>${esc(chapter.description)}</p>
  </li>`).join("")}</ol>`;
}

export function renderChapterReferences() {
  return learningPath.map(chapter => `<details class="chapter-further" data-chapter-references="${esc(chapter.id)}">
    <summary>${esc(chapter.title)}</summary><div class="learning-path-further">${links(chapter.further)}</div>
  </details>`).join("");
}

export function renderLearningBranches() {
  return `<div class="learning-branches">${learningBranches.map(branch => `<article><h3><a href="${esc(branch.href)}">${esc(branch.title)}</a></h3><p>${esc(branch.description)}</p><div class="learning-path-further">${links(branch.links)}</div></article>`).join("")}</div>`;
}

export function renderReadingContext(slug) {
  const group = wikiGroups.find(item => item.pages.some(([id]) => id === slug));
  if (!group) throw new Error(`Missing reading topic: ${slug}`);
  const link = slug === "training-engineer-guide" || slug === "deep-dive"
    ? ""
    : `<a href="${contentsHref}">全书目录</a>`;
  return `<div class="reading-context" data-reading-topic="${esc(group.title)}">${link}</div>`;
}

function chapterLink(chapter, label, relation, position) {
  return `<a class="chapter-turn ${position}" href="${esc(chapter.href)}"${relation ? ` rel="${relation}"` : ""}><span>${label}</span><strong>${esc(chapter.title)}</strong></a>`;
}

export function renderLearningContinuation(slug) {
  const index = learningPath.findIndex(chapter => chapter.href === `${slug}.html`);
  if (index >= 0) {
    const previous = learningPath[index - 1] ?? { href: "training-engineer-guide.html", title: "序言" };
    const next = learningPath[index + 1];
    return `<nav class="learning-continuation" aria-label="前后章节" data-book-navigation="chapter">
      ${chapterLink(previous, index ? "上一章" : "书的开头", "prev", "chapter-prev")}
      <a class="chapter-contents" href="${contentsHref}">全书目录</a>
      ${next ? chapterLink(next, "下一章", "next", "chapter-next") : chapterLink({href: `${contentsHref}#learning-branches`, title: "按主题继续读"}, "延伸阅读", "", "chapter-next")}
    </nav>`;
  }
  const attachment = learningAttachments[slug];
  if (!attachment) return "";
  const chapter = learningPath.find(item => item.id === attachment.stage);
  return `<nav class="learning-continuation" aria-label="专题阅读" data-book-navigation="topic">
    ${chapterLink(chapter, "回到正文", "", "chapter-prev")}
    <a class="chapter-contents" href="${contentsHref}#learn-${esc(chapter.id)}">全书目录</a>
    ${attachment.next ? chapterLink({href: `${attachment.next}.html`, title: pageLabel(attachment.next)}, "相关专题", "", "chapter-next") : ""}
  </nav>`;
}

export function learningLinks() {
  return [
    ...learningPath.flatMap(chapter => [[chapter.href, chapter.title], [`${contentsHref}#learn-${chapter.id}`, chapter.title], ...chapter.further]),
    ...learningBranches.flatMap(branch => [[branch.href, branch.title], ...branch.links]),
  ];
}
