// Drive the dashboard's real click handlers with deferred HTTP responses.
const { test } = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

class Element {
  children = [];
  events = new Map();
  appendChild(child) { this.children.push(child); }
  replaceChildren() { this.children = []; }
  addEventListener(event, handler) { this.events.set(event, handler); }
  click() { if (!this.disabled) this.events.get("click")(); }
}

test("late previews cannot replace a selection or reopen a cancelled dialog", async () => {
  const nodes = new Map();
  const element = id => {
    if (!nodes.has(id)) nodes.set(id, new Element());
    return nodes.get(id);
  };
  element("rows-table").tHead = new Element();
  const pending = [];
  const document = Object.assign(new Element(), {
    getElementById: element,
    createElement: () => new Element(),
    querySelectorAll: () => [],
  });
  const window = { localStorage: { getItem: () => "" }, clearInterval() {}, setInterval() {} };
  const source = fs.readFileSync(path.join(__dirname, "../llmctl/api/static/app.js"), "utf8");
  vm.runInNewContext(source, { document, window, fetch(url, options) {
    return new Promise(resolve => pending.push({ url, options, resolve }));
  } });
  const reply = async (request, data) => {
    request.resolve({ ok: true, text: async () => JSON.stringify(data) });
    await new Promise(setImmediate);
  };
  await reply(pending.shift(), { rows: ["one", "two"].map(name => ({ name, state: "off" })) });
  const [one, two] = element("rows-body").children.map(row => row.children.at(-1).children[0]);
  one.click();
  two.click();
  const [old, current] = pending.splice(0);
  await reply(current, { name: "two", preview: ["two's plan"] });
  await reply(old, { name: "one", preview: ["one's plan"] });
  assert.equal(element("confirm-run-btn").textContent, "Run two");
  element("confirm-run-btn").click();
  element("confirm-run-btn").click();
  assert.equal(pending.length, 1);
  assert.deepEqual(JSON.parse(pending[0].options.body), { name: "two" });
  await reply(pending.shift(), { name: "two", already_serving: true });
  await reply(pending.shift(), { rows: [] });
  one.click();
  element("confirm-cancel-btn").click();
  await reply(pending.shift(), { name: "one" });
  assert.equal(element("confirm-panel").hidden, true);
});
