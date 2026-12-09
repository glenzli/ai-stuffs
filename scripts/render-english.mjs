import { parse, parseFragment, serialize } from "parse5";
import { renderMath } from "./render-math.mjs";

const han = /\p{Script=Han}/u;
const compact = value => value.trim().replace(/\s+/g, " ");
const ignored = new Set(["script", "style", "math", "annotation", "noscript", "textarea"]);
const inline = new Set(["a", "abbr", "b", "bdi", "br", "cite", "code", "del", "em", "i", "kbd", "mark", "math", "q", "s", "samp", "small", "span", "strong", "sub", "sup", "time", "u", "var", "wbr"]);
const textAttributes = new Set(["aria-label", "aria-description", "alt", "placeholder", "title"]);
const assetAttributes = new Set(["href", "src", "poster"]);
const mathLabels = {
  本实验诊断提示: "diagnostic prompt",
  空闲槽位: "idle slots",
  空闲比例: "idle fraction",
  位置: "position",
  " 固定": " fixed",
  至少一次成功: "at least one success",
  全部成功: "all succeed",
  覆盖: "coverage",
  稀有组: "rare group",
  通常成立: "usually holds",
};
const inlineCodeLabels = new Set([
  "token 如何交换信息", "表达 vs 推理缓存", "顺序与深度训练", "参数容量 vs 激活计算", "梯度与激活传播",
  "输入 tokens / update = DP × Bmicro × T × accum", "字符串 / 字节", "提高 chosen 相对 rejected 的 log πθ - log πref",
]);

function attr(node, name) {
  return node?.attrs?.find(attribute => attribute.name === name);
}

function textNode(value, parentNode) {
  return { nodeName: "#text", value, parentNode };
}

export function translateMathLabels(tex) {
  return tex.replace(/\\text\{([^{}]*)\}/g, (macro, label) => {
    if (!han.test(label)) return macro;
    if (!Object.hasOwn(mathLabels, label)) throw new Error(`Missing English math label: ${label}`);
    return `\\text{${mathLabels[label]}}`;
  });
}

function annotation(node) {
  if (node.tagName === "annotation" && attr(node, "encoding")?.value === "application/x-tex") {
    return node.childNodes.map(child => child.value).join("");
  }
  return (node.childNodes ?? []).map(annotation).find(Boolean);
}

function localizeCode(node, lookup, block) {
  if (node.nodeName === "#text") {
    if (block) {
      node.value = node.value.replace(/(#[ \t]*)([^\n]*\p{Script=Han}[^\n]*)/gu,
        (_, comment, value) => comment + lookup(compact(value)));
    } else if (inlineCodeLabels.has(compact(node.value))) {
      node.value = lookup(compact(node.value));
    }
    return;
  }
  node.childNodes?.forEach(child => localizeCode(child, lookup, block));
}

function localize(node, lookup) {
  const { tagName } = node;
  for (const attribute of node.attrs ?? []) {
    if (assetAttributes.has(attribute.name) && attribute.value.startsWith("assets/")) {
      attribute.value = `../${attribute.value}`;
    }
  }
  const math = attr(node, "data-math");
  if (math) {
    const tex = annotation(node);
    if (tex && han.test(tex)) {
      const english = translateMathLabels(tex).replaceAll("&", "&amp;").replaceAll("<", "&lt;");
      const source = `<${tagName} data-math="${math.value}">${english}</${tagName}>`;
      const translated = parseFragment(renderMath(source).html).childNodes[0];
      node.childNodes = translated.childNodes;
      node.childNodes.forEach(child => { child.parentNode = node; });
    }
    return;
  }
  const classes = attr(node, "class")?.value.split(/\s+/) ?? [];
  if (attr(node, "data-no-translate")) return;
  if (tagName === "pre" || tagName === "code") {
    localizeCode(node, lookup, tagName === "pre");
    return;
  }
  if (ignored.has(tagName) ||
      classes.some(name => ["katex", "katex-html", "katex-mathml"].includes(name))) return;

  for (const attribute of node.attrs ?? []) {
    if (textAttributes.has(attribute.name) ||
        (tagName === "meta" && attr(node, "name")?.value === "description" && attribute.name === "content")) {
      if (han.test(attribute.value)) attribute.value = lookup(compact(attribute.value));
    }
  }
  if (node.nodeName === "#text") {
    if (han.test(node.value)) {
      const leading = node.value.match(/^\s*/)[0];
      const trailing = node.value.match(/\s*$/)[0];
      node.value = leading + lookup(compact(node.value)) + trailing;
    }
    return;
  }

  if (tagName === "template" && node.content) localize(node.content, lookup);
  const children = node.childNodes ?? [];
  const mixed = children.some(child => child.nodeName === "#text" && han.test(child.value)) &&
    children.some(child => inline.has(child.tagName)) &&
    children.every(child => child.nodeName === "#text" || inline.has(child.tagName));
  if (!mixed) {
    children.forEach(child => localize(child, lookup));
    return;
  }

  // Translate the sentence as a unit so its inline links and formulas can move with the English syntax.
  const nodes = [];
  const source = compact(children.map(child => {
    if (child.nodeName === "#text") return child.value;
    localize(child, lookup);
    nodes.push(child);
    return `[[${nodes.length - 1}]]`;
  }).join(""));
  const pieces = lookup(source).split(/\[\[(\d+)\]\]/);
  const indices = pieces.filter((_, index) => index % 2).map(Number);
  if (indices.length !== nodes.length || new Set(indices).size !== nodes.length ||
      indices.some(index => index >= nodes.length)) {
    throw new Error(`Invalid inline markup placeholders for ${source}`);
  }
  node.childNodes = pieces.flatMap((piece, index) =>
    index % 2 ? [nodes[Number(piece)]] : piece ? [textNode(piece, node)] : []
  );
}

export function englishDocument(html, copy, file) {
  const document = parse(html);
  const htmlElement = document.childNodes.find(node => node.tagName === "html");
  attr(htmlElement, "lang").value = "en";
  const missing = new Set();
  localize(document, key => {
    if (Object.hasOwn(copy, key)) return copy[key];
    missing.add(key);
    return key;
  });
  if (missing.size) {
    throw new Error(`${file}: ${missing.size} missing English units. ${[...missing].slice(0, 6).join(" | ")}`);
  }
  const head = htmlElement.childNodes.find(node => node.tagName === "head");
  const title = head.childNodes.find(node => node.tagName === "title")?.childNodes[0]?.value;
  const description = attr(head.childNodes.find(node => attr(node, "name")?.value === "description"), "content")?.value;
  return { markup: serialize(document), title, description };
}

export function addReadingLanguageLinks(html, file, locale, baseUrl) {
  const isEnglish = locale === "en";
  const paths = { zh: file, en: `en/${file}` };
  const alternates = Object.entries(paths).map(([language, href]) =>
    `<link rel="alternate" hreflang="${language === "zh" ? "zh-CN" : language}" href="${new URL(href, baseUrl).href}">`
  ).join("");
  const switcher = `<nav class="wiki-language-switch" aria-label="${isEnglish ? "Language" : "语言"}" data-no-translate>
    <a href="${isEnglish ? "../" : ""}${file}" lang="zh-CN" hreflang="zh-CN" data-wiki-language="zh"${isEnglish ? "" : ' aria-current="page"'} aria-label="中文"><span>中文</span><span aria-hidden="true">中</span></a>
    <a href="${isEnglish ? "" : "en/"}${file}" lang="en" hreflang="en" data-wiki-language="en"${isEnglish ? ' aria-current="page"' : ""} aria-label="English"><span>English</span><span aria-hidden="true">En</span></a>
  </nav>`;
  return html.replace("<!-- wiki-language-switch -->", switcher).replace("</head>", `${alternates}</head>`);
}
