import assert from "node:assert/strict";
import { test } from "node:test";
import { readFile } from "node:fs/promises";
import { parseFragment } from "parse5";
import { initDataTokenizer } from "../src/scripts/features/data-tokenizer.js";
import { initTrainingSystems } from "../src/scripts/features/training-systems.js";

const walk = (node, predicate) => [...(predicate(node) ? [node] : []), ...(node.childNodes || []).flatMap(child => walk(child, predicate))];
const attrs = node => Object.fromEntries((node.attrs || []).map(({ name, value }) => [name, value]));
const text = node => node.nodeName === "#text" ? node.value : (node.childNodes || []).map(text).join("");
const root = parseFragment(await readFile("src/content/data-tokenizer.html", "utf8"));
const marked = name => walk(root, node => name in attrs(node))[0];
const markers = ["count", "ratio", "capacity", "note", "chips", "seq", "vocab", "kv"];

function mount(t) {
  const nodes = new Map(markers.map(key => [key, { textContent: text(marked(`data-tokenizer-${key}`)), innerHTML: "" }]));
  const buttons = ["char", "bpe", "byte"].map(mode => ({
    dataset: { tokenMode: mode }, attributes: {},
    setAttribute(key, value) { this.attributes[key] = value; },
    addEventListener(event, fn) { assert.equal(event, "click"); this.click = fn; },
  }));
  const documentElement = { lang: "zh-CN" };
  const previous = Object.getOwnPropertyDescriptor(globalThis, "document");
  Object.defineProperty(globalThis, "document", { configurable: true, value: {
    documentElement,
    querySelector: selector => nodes.get(selector.replace(/^\[data-tokenizer-|\]$/g, "")) || null,
    querySelectorAll: selector => selector === "[data-token-mode]" ? buttons : [],
  } });
  t.after(() => previous ? Object.defineProperty(globalThis, "document", previous) : delete globalThis.document);
  initDataTokenizer();
  return { nodes, buttons, documentElement };
}

test("the saved BPE fallback agrees with the initialized UI, including its unit note", t => {
  const { nodes } = mount(t);
  for (const key of ["count", "ratio", "capacity", "note", "seq", "vocab", "kv"]) {
    assert.equal(nodes.get(key).textContent, text(marked(`data-tokenizer-${key}`)), key);
  }
  const note = text(walk(root, node => attrs(node).id === "tokenizer-budget-note")[0]);
  assert.match(note, /15.*Unicode/);
  assert.match(note, /4,096/);
  assert.match(note, /未计模板与特殊 token/);
});

test("all three modes update the same units, selection and actual token chips", t => {
  const { nodes, buttons, documentElement } = mount(t);
  const expected = { char: [15, "1.00", "4,096"], bpe: [8, "0.53", "7,680"], byte: [45, "3.00", "1,365"] };
  const sentence = "负样本让模型学会区分错误候选。";
  assert.equal(Buffer.byteLength(sentence, "utf8"), expected.byte[0]);
  for (const mode of ["byte", "char", "bpe", "byte", "bpe"]) {
    buttons.find(button => button.dataset.tokenMode === mode).click();
    const [count, ratio, capacity] = expected[mode];
    assert.equal(nodes.get("count").textContent, String(count));
    assert.equal(nodes.get("ratio").textContent, ratio);
    assert.equal(nodes.get("capacity").textContent, capacity);
    assert.deepEqual(buttons.map(button => button.attributes["aria-pressed"]), buttons.map(button => String(button.dataset.tokenMode === mode)));
    const chips = walk(parseFragment(nodes.get("chips").innerHTML), node => node.tagName === "span").map(text);
    assert.equal(chips.length, count);
    if (mode === "byte") {
      assert.equal(Buffer.from(chips.map(value => parseInt(value, 16))).toString("utf8"), sentence);
      assert.equal(nodes.get("vocab").textContent, "256 × d（不含特殊项）");
      assert.match(nodes.get("note").textContent, /byte fallback 不同/);
    } else assert.equal(chips.join(""), sentence);
  }
  documentElement.lang = "en";
  buttons.find(button => button.dataset.tokenMode === "byte").click();
  assert.equal(nodes.get("vocab").textContent, "256 × d (excluding special tokens)");
});

const systemsRoot = parseFragment(await readFile("src/content/training-systems-deep.html", "utf8"));
const activationInputs = ["b", "t", "h", "d", "f", "bytes"];
const activationOutputs = ["attention", "qkv", "mlp", "hidden"];

function mountActivation(t) {
  const nodes = new Map(walk(systemsRoot, node => Object.keys(attrs(node)).some(key => key.startsWith("data-act-"))).map(node => {
    const attributes = attrs(node);
    const marker = Object.keys(attributes).find(key => key.startsWith("data-act-"));
    const selected = walk(node, child => child.tagName === "option" && "selected" in attrs(child))[0];
    return [marker, {
      value: attributes.value ?? attrs(selected || {}).value,
      textContent: text(node),
      addEventListener(event, handler) { this[event] = handler; },
    }];
  }));
  const previous = Object.getOwnPropertyDescriptor(globalThis, "document");
  Object.defineProperty(globalThis, "document", { configurable: true, value: {
    querySelector: selector => nodes.get(selector.slice(1, -1)) || null,
    querySelectorAll: () => [],
  } });
  t.after(() => previous ? Object.defineProperty(globalThis, "document", previous) : delete globalThis.document);
  const saved = new Map([...nodes].map(([key, node]) => [key, node.textContent]));
  initTrainingSystems();
  return {
    nodes, saved,
    set(key, value, event = "input") {
      const node = nodes.get(`data-act-${key}`);
      node.value = String(value);
      node[event]();
    },
    read() { return activationOutputs.map(key => nodes.get(`data-act-${key}`).textContent); },
  };
}

test("activation fallback and initialized UI agree on four explicitly counted tensors", t => {
  const { nodes, saved, read } = mountActivation(t);
  for (const key of [...activationOutputs, ...activationInputs.filter(key => key !== "bytes").map(key => `${key}-value`)]) {
    assert.equal(nodes.get(`data-act-${key}`).textContent, saved.get(`data-act-${key}`), key);
  }
  // At the saved shape, one [B,T,d_model] BF16 tensor is 64 MiB.
  // Q/K/V are three copies; gate/up each have 3.5 times the hidden width.
  assert.deepEqual(read(), ["4.00 GiB", "192.0 MiB", "448.0 MiB", "64.0 MiB"]);
});

test("activation controls distinguish quadratic attention, linear projections, and byte width", t => {
  const { set, read } = mountActivation(t);
  set("t", 16384);
  assert.deepEqual(read(), ["16.00 GiB", "384.0 MiB", "896.0 MiB", "128.0 MiB"]);
  set("f", 28672);
  assert.deepEqual(read(), ["16.00 GiB", "384.0 MiB", "1.75 GiB", "128.0 MiB"]);
  set("bytes", 1, "change");
  assert.deepEqual(read(), ["8.00 GiB", "192.0 MiB", "896.0 MiB", "64.0 MiB"]);
  set("b", 2);
  set("h", 16);
  set("d", 256);
  assert.deepEqual(read(), ["8.00 GiB", "384.0 MiB", "1.75 GiB", "128.0 MiB"]);
});
