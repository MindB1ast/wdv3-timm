import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import test from "node:test";
import { setImmediate } from "node:timers/promises";
import { runInNewContext } from "node:vm";
import { compileScript, parse } from "@vue/compiler-sfc";
import ts from "typescript";
import * as Vue from "vue";

const filename = "TagJobs.vue";
const source = await readFile(new URL(`./src/${filename}`, import.meta.url), "utf8");
const { descriptor, errors } = parse(source, { filename });
assert.deepEqual(errors, []);
const script = compileScript(descriptor, { id: "tag-placement", inlineTemplate: true });
const { outputText } = ts.transpileModule(script.content, {
  compilerOptions: { module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2022 },
});

// Минимальный DOM для настоящих директив Vue v-model (radio и select).
function node(tag, text = "") {
  return {
    tag, text, children: [], parent: null,
    showModal() {},
    addEventListener(event, handler) { this[event] = handler; },
    get options() { return this.children.filter(child => child.tag === "option"); },
  };
}

function remove(child) {
  if (!child.parent) return;
  const siblings = child.parent.children;
  siblings.splice(siblings.indexOf(child), 1);
  child.parent = null;
}

const renderer = Vue.createRenderer({
  createElement: tag => node(tag),
  createText: text => node("#text", text),
  createComment: () => node("#comment"),
  setText(el, text) { el.text = text; },
  setElementText(el, text) { el.children = []; el.text = text; },
  patchProp(el, key, previous, value) { el[key] = value; },
  insert(child, parent, anchor) {
    remove(child);
    child.parent = parent;
    const index = anchor ? parent.children.indexOf(anchor) : parent.children.length;
    assert.ok(index >= 0);
    parent.children.splice(index, 0, child);
  },
  remove,
  parentNode: el => el.parent,
  nextSibling(el) {
    const siblings = el.parent.children;
    return siblings[siblings.indexOf(el) + 1] ?? null;
  },
});

function text(el) {
  return el.text + el.children.map(text).join("");
}

function disabled(el) {
  return !!el.disabled || !!el.parent && disabled(el.parent);
}

test("Размещение: локально → удалённо → локально только после сверки", async t => {
  const root = node("root");
  const all = (tag, el = root) => [
    ...(el.tag === tag ? [el] : []),
    ...el.children.flatMap(child => all(tag, child)),
  ];
  const radios = name => all("input").filter(el => el.type === "radio" && el.name === name);
  const placements = () => radios("placement");
  const storage = new Map();
  const pending = () => storage.get("wdv3.tag-jobs.pending");
  const timers = new Map();
  const requests = [];
  const replies = [];
  let serial = 0;
  const exports = {};
  runInNewContext(outputText, {
    exports,
    require(name) {
      if (name === "vue") return Vue;
      if (name === "lucide-vue-next") return { X: () => null };
      throw new Error(`Unexpected import: ${name}`);
    },
    crypto: { randomUUID: () => `00000000-0000-4000-8000-${String(++serial).padStart(12, "0")}` },
    AbortSignal: { timeout: () => ({}) },
    sessionStorage: {
      getItem: key => storage.get(key) ?? null,
      setItem: (key, value) => storage.set(key, value),
      removeItem: key => storage.delete(key),
    },
    window: {
      setTimeout(callback) {
        const id = Symbol();
        timers.set(id, callback);
        return id;
      },
      clearTimeout: id => timers.delete(id),
    },
    async fetch(url, { method, body }) {
      requests.push([method, url, body === undefined ? undefined : JSON.parse(body)]);
      const reply = await replies.shift();
      if (reply === undefined) throw new Error("Unexpected request");
      if (reply instanceof Error) throw reply;
      return { ok: true, json: async () => reply };
    },
  }, { filename });

  const app = renderer.createApp(exports.default, { items: { 17: 42 } });
  t.after(() => app.unmount());
  const api = "/api/tag-jobs";
  // Сравниваем весь трафик вне fetch: компонент перехватывает ошибки транспорта.
  async function step(action, ...exchanges) {
    replies.push(...exchanges.map(([, , reply]) => reply));
    await action();
    await setImmediate();
    assert.deepEqual(requests.splice(0), exchanges.map(([method, path, , body]) =>
      [method, api + path, body]));
    assert.equal(replies.length, 0);
  }
  function handler(label) {
    const button = all("button").find(el => text(el).trim() === label);
    assert.ok(button && !disabled(button), label);
    return button.onClick;
  }
  const click = label => () => handler(label)();
  const poll = () => {
    assert.equal(timers.size, 1);
    const [[id, callback]] = timers;
    timers.delete(id);
    return callback();
  };
  async function choose(name, value) {
    const radio = radios(name).find(el => el.value === value);
    assert.ok(radio && !disabled(radio), `${name}: ${value}`);
    radio.change();
    await Vue.nextTick();
    assert.equal(radio.checked, true);
  }
  function checkPlacement(mode, locked) {
    assert.deepEqual(placements().map(el => [el.value, text(el.parent).trim()]), [
      ["local", "Локально"], ["remote", "Удалённо"],
    ]);
    assert.deepEqual(placements().filter(el => el.checked).map(el => el.value), [mode]);
    for (const el of placements()) assert.equal(disabled(el), locked);
    if (locked) {
      assert.ok(!all("button").some(el => text(el).trim() === "Запустить" && !disabled(el)));
    }
  }
  const profile = "test-profile";
  const items = [{ id: 17, stamp: 42 }];
  const local = { id: "00000000000040008000000000000001", mode: "local", device: "cpu", profile };
  const remote = { id: "00000000000040008000000000000002", mode: "remote", device: "cuda", profile };
  const back = { ...local, id: "00000000000040008000000000000003", device: "cuda" };
  function job(target, state) {
    const done = state === "completed";
    return {
      ...target, state, total: 1, detail: "", terminal: done || state === "cancelled",
      completed: done ? 1 : 0, results: done ? [{ id: 17, caption: "test" }] : [],
    };
  }
  function locked(target, status) {
    checkPlacement(target.mode, true);
    assert.deepEqual(JSON.parse(pending()), { ...target, total: 1 });
    assert.ok(text(root).includes(status), status);
  }
  async function heldRequest(label, busyLabel, target, [method, path, reply, body]) {
    let release;
    const response = new Promise(resolve => { release = resolve; });
    const submit = handler(label);
    await step(async () => {
      const first = submit();
      // Второй клик до перерисовки и запоздалое событие во время ожидания.
      const duplicate = submit();
      await setImmediate();
      locked(target, busyLabel);
      const busyButton = all("button").find(el => text(el).trim() === busyLabel);
      assert.ok(busyButton && disabled(busyButton), busyLabel);
      assert.equal(timers.size, 0);
      const late = submit();
      await setImmediate();
      assert.deepEqual(requests, [[method, api + path, body]]);
      locked(target, busyLabel);
      release(reply);
      await Promise.all([first, duplicate, late]);
    }, [method, path, response, body]);
  }

  await step(() => { app.mount(root); },
    ["GET", "", { current: null, profiles: [{ id: profile, name: "Тест" }] }]);
  checkPlacement("local", false);
  await choose("device", "cpu");
  const [select] = all("select");
  for (const option of select.options) option.selected = option.value === profile;
  select.change();
  await Vue.nextTick();

  const repeatStart = handler("Запустить");
  await heldRequest("Запустить", "Отправка…", local,
    ["POST", "", job(local, "unknown"), { ...local, items }]);
  await step(repeatStart);
  locked(local, "Исход неизвестен");
  assert.equal(timers.size, 0);
  await heldRequest("Сверить с исполнителем", "Сверяем…", local,
    ["POST", `/${local.id}/reconcile`, job(local, "paused")]);
  await step(repeatStart);
  locked(local, "Приостановлено");
  await step(poll, ["GET", `/${local.id}`, job(local, "paused_memory")]);
  await step(repeatStart);
  locked(local, "Пауза: недостаточно оперативной памяти");
  assert.equal(timers.size, 0);
  await step(click("Завершить без повтора"),
    ["POST", `/${local.id}/cancel`, job(local, "cancel_requested")]);
  await step(repeatStart);
  locked(local, "Отмена запрошена");
  await step(poll, ["GET", `/${local.id}`, job(local, "cancelled")]);
  assert.equal(pending(), undefined);
  checkPlacement("local", false);

  await choose("placement", "remote");
  checkPlacement("remote", false);
  assert.equal(radios("device").length, 0);
  const offline = new Error("Connection lost");
  await step(click("Запустить"),
    ["POST", "", offline, { ...remote, items }], ["GET", `/${remote.id}`, offline]);
  await step(repeatStart);
  locked(remote, "Статус не подтверждён");
  assert.equal(timers.size, 0);
  await heldRequest("Сверить статус", "Загрузка…", remote,
    ["GET", `/${remote.id}`, job(remote, "unknown")]);
  locked(remote, "Исход неизвестен");
  await step(click("Сверить с исполнителем"),
    ["POST", `/${remote.id}/reconcile`, job(remote, "completed")]);
  assert.equal(pending(), undefined);
  checkPlacement("remote", false);

  await choose("placement", "local");
  checkPlacement("local", false);
  assert.ok(text(root).includes("Последнее задание · Удалённо"));
  await choose("device", "cuda");
  await step(click("Запустить"), ["POST", "", job(back, "paused_cuda"), { ...back, items }]);
  await step(repeatStart);
  locked(back, "Пауза: выбранное устройство CUDA недоступно");
  assert.equal(timers.size, 0);
});
