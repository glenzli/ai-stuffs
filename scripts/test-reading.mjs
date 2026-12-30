import assert from "node:assert/strict";
import test from "node:test";
import { readFile } from "node:fs/promises";
import { parse } from "parse5";
import { pages, site } from "../src/pages.mjs";
import { wikiGroups } from "../src/wiki.mjs";
import { learningPath } from "../src/learning.mjs";
import { learningRunSnapshot } from "../src/scripts/features/learning-run-data.js";
import { learningExampleMarkup, validateLearningReport } from "../src/scripts/features/learning-run.js";
import { translateMathLabels } from "./render-english.mjs";

const attrs = node => Object.fromEntries((node.attrs || []).map(a => [a.name, a.value]));
const walk = (node, predicate) => [...(predicate(node) ? [node] : []), ...(node.childNodes || []).flatMap(child => walk(child, predicate))];
const text = node => node.nodeName === "#text" ? node.value : (node.childNodes || []).map(text).join("");
const hasClass = (node, name) => attrs(node).class?.split(/\s+/).includes(name);
const byId = (root, id) => walk(root, node => attrs(node).id === id)[0];
const byMarker = (root, marker) => walk(root, node => marker in attrs(node))[0];
const hasAncestor = (node, predicate) => node?.parentNode ? predicate(node.parentNode) || hasAncestor(node.parentNode, predicate) : false;
const localizedPages = JSON.parse(await readFile("dist/reading-locales.json", "utf8"));
const built = new Map(await Promise.all(localizedPages.map(async page => [page.file, parse(await readFile(`dist/${page.file}`, "utf8"))])));

test("topic ownership and both library menus cover every page with a compact header", () => {
  const slugs = wikiGroups.flatMap(group => group.pages.map(([slug]) => slug));
  const files = new Map(pages.map(page => [page.slug, page.file]));
  const libraryRoutes = slugs.map(slug => files.get(slug));
  assert.equal(new Set(slugs).size, pages.length);
  assert.deepEqual(slugs.toSorted(), pages.map(page => page.slug).toSorted());
  assert.equal(new Set(site.navigation.map(item => item.href)).size, wikiGroups.length);
  for (const page of pages) {
    const group = wikiGroups.find(group => group.pages.some(([slug]) => slug === page.slug));
    assert.equal(page.nav, group.nav);
    const root = built.get(page.file), context = walk(root, node => hasClass(node, "reading-context"));
    assert.equal(context.length, 1, page.file);
    assert.equal(attrs(context[0])["data-reading-topic"], group.title);
    const header = walk(root, node => hasClass(node, "site-header"))[0];
    assert.deepEqual(walk(header, node => node.tagName === "a" && !("data-wiki-language" in attrs(node)))
      .map(node => attrs(node).href), ["training-engineer-guide.html"], page.file);
    for (const marker of ["data-open-library", "data-open-search", "data-theme-toggle"]) {
      assert.ok(byMarker(header, marker), `${page.file}: ${marker}`);
    }
    for (const menuClass of ["wiki-library", "wiki-library-dialog"]) {
      const menu = walk(root, node => hasClass(node, menuClass))[0];
      const links = walk(menu, node => node.tagName === "a").map(attrs);
      assert.deepEqual(links.map(link => link.href), libraryRoutes, page.file);
      assert.deepEqual(links.filter(link => link["aria-current"] === "page").map(link => link.href), [page.file]);
    }
  }
});

test("built reading routes and all local authored links resolve to pages and anchors", async () => {
  const ids = new Map([...built].map(([file, root]) => [file, new Set(walk(root, node => attrs(node).id).map(node => attrs(node).id))]));
  for (const [file, root] of built) for (const link of walk(root, node => node.tagName === "a" && attrs(node).href)) {
    const url = new URL(attrs(link).href, `http://127.0.0.1:4173/${file}`);
    if (url.origin !== "http://127.0.0.1:4173") continue;
    const target = url.pathname.slice(1) || "index.html";
    if (!ids.has(target)) {
      assert.ok(/^assets\/(?:experiments|evidence)\//.test(target) && "download" in attrs(link), `${file}: ${url.pathname}`);
      await readFile(`dist/${target}`);
      continue;
    }
    if (url.hash) assert.ok(ids.get(target).has(decodeURIComponent(url.hash.slice(1))), `${file}: ${url.pathname}${url.hash}`);
  }
});

test("short self-checks are folded into the explanation they use in both editions", () => {
  for (const [file, section, marker] of [
    ["training.html", "packet-title", "eos-target"],
    ["engineering.html", "budget-title", "loss-denominator"],
    ["inference-engine.html", "sim-title", "cache-positions"],
  ]) {
    for (const prefix of ["", "en/"]) {
      const route = prefix + file;
      const matches = walk(built.get(route), node => attrs(node)["data-reading-check"] === marker);
      assert.equal(matches.length, 1, route);
      const [check] = matches;
      assert.equal(check.tagName, "details", route);
      assert.ok(!("open" in attrs(check)), route);
      assert.ok(hasAncestor(check, node => node.tagName === "section" && attrs(node)["aria-labelledby"] === section), route);
      const [summary, answer] = check.childNodes.filter(node => node.tagName);
      assert.equal(summary.tagName, "summary", route);
      assert.equal(answer.tagName, "p", route);
      assert.ok(text(summary).trim() && text(answer).trim(), route);
    }
  }
});

test("model evaluation starts with a release decision before the general tools", () => {
  for (const [prefix, title] of [
    ["", "主指标涨了，这版能发吗？"], ["en/", "The main metric is up. Can we ship it?"],
  ]) {
    const [main] = walk(built.get(prefix + "model-evaluation.html"), node => node.tagName === "main");
    assert.equal(text(walk(main, node => node.tagName === "h1")[0]).trim(), title);
    const sectionIds = walk(main, node => node.tagName === "h2" && attrs(node).id).map(node => attrs(node).id);
    assert.deepEqual(sectionIds.slice(0, 5), ["release-decision", "slice-title", "reliability-title", "gate-title", "post-release-score"]);
    for (const id of ["metric-title", "zero-failure-bound", "split-overlap", "rubric-rewards"]) {
      assert.ok(hasAncestor(byId(main, id), node => node.tagName === "details" && !("open" in attrs(node))), id);
    }
  }
});

test("the reading examples come before the tools that extend them", () => {
  const chapters = [
    ["index.html", ["hero-model-title", "pipeline-title", "anchor-title"]],
    ["inference-engine.html", ["phase-title", "first-text-tokens", "byte-stream-steps", "sim-title", "serving-replay"]],
    ["data-tokenizer.html", ["tokenizer-title", "text-byte-merges", "token-prefix-reuse", "bpe-learning", "pipeline-title"]],
    ["training.html", ["packet-title", "gradient-title", "route-title", "signal-title"]],
    ["engineering.html", ["budget-title", "memory-title", "parallel-title", "cockpit-title"]],
    ["representation.html", ["onehot-title", "geometry-title", "picker-title", "timeline-title"]],
  ];
  for (const [file, anchors] of chapters) {
    for (const prefix of ["", "en/"]) {
      const [main] = walk(built.get(prefix + file), node => node.tagName === "main");
      const relevant = walk(main, node => anchors.includes(attrs(node).id));
      assert.deepEqual(relevant.map(node => attrs(node).id), anchors, prefix + file);
    }
  }
});

test("the input chapter shows the first reversal guess before handing off to the forward pass", () => {
  const expected = [
    "home-sep-input", "home-sep-positioned", "home-sep-context",
    "home-guess-logit", "home-target-logit", "home-guess-token",
    "transformer-lab.html#arch-map-title",
  ];
  for (const prefix of ["", "en/"]) {
    const [main] = walk(built.get(prefix + "index.html"), node => node.tagName === "main");
    for (const id of ["pipeline-detail", "first-text-tokens", "byte-stream-steps"]) {
      assert.equal(byId(main, id), undefined, prefix + id);
    }
    const route = node => attrs(node)["data-runtime-readout"] ?? attrs(node).href;
    assert.deepEqual(walk(main, node => expected.includes(route(node))).map(route), expected, prefix + "first guess");
    const [relocated] = walk(main, node => "data-moved-text-replay" in attrs(node));
    assert.equal(attrs(relocated).href, "inference-engine.html#first-text-tokens");
    assert.ok("hidden" in attrs(relocated));
  }
});

test("the main worked examples are visible without opening a disclosure", () => {
  const examples = [
    ["index.html", "data-lookup-board", ""],
    ["index.html", "data-runtime-readout", "home-guess-token"],
    ["inference-engine.html", "id", "first-text-tokens"],
    ["transformer-lab.html", "id", "sep-attention"],
    ["training.html", "data-runtime-readout", "shift-packet"],
    ["inference-engine.html", "id", "serving-replay"],
    ["model-evaluation.html", "data-release-case", "regression"],
  ];
  for (const [file, attribute, value] of examples) {
    for (const prefix of ["", "en/"]) {
      const [node] = walk(built.get(prefix + file), item => attrs(item)[attribute] === value);
      const name = `${prefix}${file} ${attribute}=${value}`;
      assert.ok(node, name);
      assert.ok(!hasAncestor(node, item => item.tagName === "details" && !("open" in attrs(item))), name);
    }
  }
});

test("English topics keep the same anchors, equations, and evidence as their Chinese counterparts", () => {
  const english = localizedPages.filter(page => page.locale === "en");
  assert.deepEqual(english.map(page => page.file).toSorted(), pages.map(page => `en/${page.file}`).toSorted());
  const origin = "https://wiki.example/";
  const signature = (root, file) => {
    const ids = walk(root, node => attrs(node).id).map(node => attrs(node).id).toSorted();
    const equations = walk(root, node => node.tagName === "annotation" && attrs(node).encoding === "application/x-tex")
      .map(node => translateMathLabels(text(node))).toSorted();
    const links = walk(root, node => node.tagName === "a" && attrs(node).href && !("data-wiki-language" in attrs(node)))
      .map(node => {
        const url = new URL(attrs(node).href, new URL(file, origin));
        if (url.origin === new URL(origin).origin) url.pathname = url.pathname.replace(/^\/en\//, "/");
        return url.href;
      }).toSorted();
    return { ids, equations, links };
  };
  for (const page of english) {
    const zh = page.file.slice("en/".length);
    const root = built.get(page.file);
    assert.equal(attrs(walk(root, node => node.tagName === "html")[0]).lang, "en", page.file);
    assert.deepEqual(signature(root, page.file), signature(built.get(zh), zh), page.file);
    for (const [file, alternate] of [[zh, `en/${zh}`], [page.file, `../${zh}`]]) {
      const switcher = walk(built.get(file), node => hasClass(node, "wiki-language-switch"))[0];
      const links = walk(switcher, node => node.tagName === "a").map(attrs);
      assert.ok(links.some(link => link.href === alternate && !link["aria-current"]), file);
      assert.equal(links.filter(link => link["aria-current"] === "page").length, 1, file);
    }
  }
});

test("the prologue gives the expected and observed answers before introducing model notation", () => {
  const [short, long] = ["test", "length"].map(split => {
    const example = parse(learningExampleMarkup(learningRunSnapshot, { seed: 11, split }));
    const [input, expected, , actual] = walk(example, node => node.tagName === "code").map(text);
    return { input, expected: expected.replace(/ EOS$/, ""), actual: actual.replace(/ EOS$/, "") };
  });
  assert.equal(short.expected, short.actual);
  assert.notEqual(long.expected, long.actual);
  for (const prefix of ["", "en/"]) {
    const root = built.get(prefix + "training-engineer-guide.html");
    const prologue = byId(root, "learning-mainline");
    assert.deepEqual(walk(prologue, node => node.tagName === "code").map(text),
      [short.input, short.expected, long.input, long.expected, long.actual, "A B C"]);
    assert.ok(walk(prologue, node => attrs(node).href === "learning-run.html#lr-report").length);
    const entries = byId(root, "guide-learn");
    assert.deepEqual(walk(entries, node => node.tagName === "a").map(link => attrs(link).href),
      ["index.html", "deep-dive.html#deep-routes-title"]);
    const tools = byId(root, "guide-lookup");
    assert.equal(tools.tagName, "details");
    assert.ok(!("open" in attrs(tools)));
    for (const id of ["radar-title", "index-title", "exact-mechanics-route", "computation-chains-route", "decision-chains-route", "learning-dynamics-route", "companion-reading"]) {
      assert.ok(hasAncestor(byId(root, id), node => node === tools), id);
    }
  }
});

test("both contents pages match the chapter titles and the continuous reading order", () => {
  const expected = ["index.html", "transformer-lab.html", "training.html", "learning-run.html",
    "model-artifacts.html", "engineering.html", "posttraining.html", "inference-engine.html", "model-evaluation.html"];
  assert.deepEqual(learningPath.map(chapter => chapter.href), expected);
  for (const prefix of ["", "en/"]) {
    const toc = built.get(prefix + "deep-dive.html");
    const contents = walk(toc, node => hasClass(node, "learning-path"))[0];
    const items = contents.childNodes.filter(node => node.tagName === "li");
    assert.deepEqual(items.map(node => attrs(node).id), learningPath.map(chapter => "learn-" + chapter.id));
    items.forEach((item, index) => {
      const chapter = expected[index];
      const root = built.get(prefix + chapter);
      const titleLink = walk(item, node => node.tagName === "h3")[0].childNodes.find(node => node.tagName === "a");
      assert.equal(attrs(titleLink).href, chapter);
      assert.equal(text(titleLink).trim(), text(walk(root, node => node.tagName === "h1")[0]).trim());
      assert.equal(walk(item, node => node.tagName === "a").length, 1, chapter);
      const further = walk(toc, node => attrs(node)["data-chapter-references"] === learningPath[index].id)[0];
      assert.deepEqual(walk(further, node => node.tagName === "a").map(link => attrs(link).href),
        learningPath[index].further.map(([href]) => href), chapter);
      const continuation = walk(root, node => attrs(node)["data-book-navigation"] === "chapter")[0];
      const chapterLinks = walk(continuation, node => node.tagName === "a").map(attrs);
      assert.equal(chapterLinks.find(link => link.rel === "prev").href, expected[index - 1] ?? "training-engineer-guide.html");
      assert.equal(chapterLinks.find(link => link.rel === "next")?.href, expected[index + 1]);
      assert.ok(chapterLinks.some(link => link.href === "deep-dive.html"));
      if (index === expected.length - 1) assert.ok(chapterLinks.some(link => link.href === "deep-dive.html#learning-branches"));
    });
  }
});

test("before/after examples come from the same saved question across every seed and split", () => {
  assert.equal(validateLearningReport(learningRunSnapshot), learningRunSnapshot);
  for (const run of learningRunSnapshot.runs) for (const split of ["train", "validation", "test", "length"]) {
    const root = parse(learningExampleMarkup(learningRunSnapshot, { seed: run.seed, split }));
    const source = text(walk(root, node => hasClass(node, "learning-example-source"))[0]);
    const row = run.learned[split].predictions.find(row => source.includes(`${row.id} ·`));
    assert.ok(row, `${run.seed}/${split}`);
    const initial = run.initial[split].predictions.find(old => old.id === row.id && old.group_id === row.group_id);
    assert.deepEqual(initial.content, row.content); assert.deepEqual(initial.target, row.target);
    const tokens = values => values.map(id => learningRunSnapshot.task.vocab[id]).join(" ");
    assert.deepEqual(walk(root, node => node.tagName === "code").map(text), [tokens(row.content), tokens([...row.target, 3]), tokens(initial.predicted), tokens(row.predicted)]);
  }
});

test("partial or conflicting saved pairs never fabricate a before/after comparison", () => {
  const data = structuredClone(learningRunSnapshot);
  for (const row of data.runs[0].initial.test.predictions) row.group_id += "-different";
  validateLearningReport(data);
  const root = parse(learningExampleMarkup(data));
  assert.equal(walk(root, node => node.tagName === "code").length, 0);
  assert.ok(text(root).includes("没有同一道题"));
});

test("report question identifiers are escaped in the new example", () => {
  const data = structuredClone(learningRunSnapshot);
  for (const phase of ["initial", "learned"]) for (const row of data.runs[0][phase].test.predictions) row.id = '<img src=x onerror="unsafe()">' + row.id;
  validateLearningReport(data);
  const html = learningExampleMarkup(data);
  assert.ok(html.includes("&lt;img"));
  assert.equal(walk(parse(html), node => node.tagName === "img").length, 0);
});

test("report starts with evidence while failure outcomes and all existing controls remain available", () => {
  const root = built.get("learning-run.html"), ids = walk(root, node => attrs(node).id).map(node => attrs(node).id);
  assert.ok(ids.indexOf("lr-report") < ids.indexOf("lr-task"));
  const elements = walk(root, () => true);
  assert.ok(elements.indexOf(byMarker(root, "data-lr-preview")) < elements.indexOf(byMarker(root, "data-lr-chart")));
  assert.ok(!hasAncestor(byMarker(root, "data-lr-outcome"), node => node.tagName === "details"));
  for (const marker of ["data-lr-file", "data-lr-provenance", "data-lr-computation", "data-lr-fit", "data-lr-summary-rows", "data-lr-cache", "data-lr-model", "data-lr-paired"]) assert.ok(byMarker(root, marker), marker);
  const lossRoot = built.get("training-deep.html");
  const ce = walk(lossRoot, node => node.tagName === "details" && text(node).includes("为什么 softmax + 交叉熵"))[0];
  assert.ok(hasAncestor(ce, node => attrs(node)["aria-labelledby"] === "tie-title"));
});
