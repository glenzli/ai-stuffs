const han = /\p{Script=Han}/u;
const attributes = ["aria-label", "aria-description", "alt", "placeholder", "title"];
const excluded = "script, style, pre, code, textarea, [data-no-translate], .katex";
const trim = value => value.trim().replace(/\s+/g, " ");
const escapeRegex = value => value.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");

function messagePatterns(copy) {
  return Object.entries(copy).flatMap(([source, target]) => {
    const parts = source.split(/\[\[(\d+)\]\]/);
    if (parts.length === 1 || parts.length > 25 ||
        parts.some((part, index) => index % 2 === 0 && index > 0 && index < parts.length - 1 && !part.trim())) {
      return [];
    }
    const positions = parts.filter((_, index) => index % 2);
    const pattern = new RegExp(`^${parts.map((part, index) => index % 2
      ? "(.{0,240}?)"
      : escapeRegex(part)).join("")}$`, "u");
    return [{ pattern, positions, target }];
  });
}

export function localizeRenderedText(value, copy, patterns = messagePatterns(copy)) {
  if (!han.test(value)) return value;
  const key = trim(value);
  if (Object.hasOwn(copy, key)) return value.replace(value.trim(), () => copy[key]);
  if (key.length > 1000) return value;
  for (const { pattern, positions, target } of patterns) {
    const match = pattern.exec(key);
    if (!match) continue;
    const translated = target.replace(/\[\[(\d+)\]\]/g, (literal, index) => {
      const position = positions.indexOf(index);
      if (position < 0) return literal;
      const argument = match[position + 1];
      return argument.length < key.length ? localizeRenderedText(argument, copy, patterns) : argument;
    });
    return value.replace(value.trim(), () => translated);
  }
  const clauses = key.match(/[^。！？；]+[。！？；]*|[。！？；]+/gu) ?? [];
  if (clauses.length > 1) {
    const localized = clauses.map(clause => localizeRenderedText(clause.trim(), copy, patterns));
    if (localized.some((clause, index) => clause !== clauses[index].trim())) {
      return value.replace(value.trim(), () => localized.join(" "));
    }
  }
  return value;
}

export function installEnglishCopy(copy) {
  if (document.documentElement.lang !== "en") return;
  const patterns = messagePatterns(copy);
  const translate = value => localizeRenderedText(value, copy, patterns);
  function update(node) {
    if (node.nodeType === Node.TEXT_NODE) {
      const english = translate(node.data);
      if (english !== node.data) node.data = english;
      return;
    }
    for (const attribute of attributes) {
      const value = node.getAttribute?.(attribute);
      if (value && han.test(value)) {
        const english = translate(value);
        if (english !== value) node.setAttribute(attribute, english);
      }
    }
  }

  function localizeBranch(root) {
    if ((root.nodeType === Node.ELEMENT_NODE ? root : root.parentElement)?.closest(excluded)) return;
    update(root);
    if (root.nodeType === Node.TEXT_NODE) return;
    const walker = document.createTreeWalker(root, NodeFilter.SHOW_ELEMENT | NodeFilter.SHOW_TEXT, {
      acceptNode(node) {
        return node.matches?.(excluded) ? NodeFilter.FILTER_REJECT : NodeFilter.FILTER_ACCEPT;
      },
    });
    while (walker.nextNode()) update(walker.currentNode);
  }

  const observer = new MutationObserver(records => {
    for (const record of records) {
      if (record.type === "childList") record.addedNodes.forEach(localizeBranch);
      else if (!(record.target.nodeType === Node.ELEMENT_NODE ? record.target : record.target.parentElement)?.closest(excluded)) {
        update(record.target);
      }
    }
  });
  observer.observe(document.body, {
    subtree: true,
    childList: true,
    characterData: true,
    attributes: true,
    attributeFilter: attributes,
  });
}
