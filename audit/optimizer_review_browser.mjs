import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import { mkdir, readFile } from "node:fs/promises";
import { join } from "node:path";
import { setTimeout as delay } from "node:timers/promises";

const [browser, work, origin, key, scenario = "review"] = process.argv.slice(2);
const profile = join(work, "review-browser");
await mkdir(profile);
const processHandle = spawn(browser, [
  "--headless", "--disable-gpu", "--no-first-run", "--no-default-browser-check",
  "--disable-background-networking", "--disable-extensions",
  `--user-data-dir=${profile}`, "--remote-debugging-port=0", "about:blank",
], { stdio: "ignore" });
const completed = new Promise((resolve) => processHandle.once("exit", resolve));
let ws;

async function eventually(fn, description) {
  for (let i = 0; i < 120; i++) {
    try {
      const value = await fn();
      if (value) return value;
    } catch (error) {
      if (description !== "browser endpoint") throw error;
    }
    await delay(100);
  }
  throw Error(`Timed out: ${description}`);
}

try {
  const endpoint = await eventually(async () => {
    const port = (await readFile(join(profile, "DevToolsActivePort"), "utf8")).split("\n")[0];
    const pages = await (await fetch(`http://127.0.0.1:${port}/json/list`)).json();
    return pages.find((item) => item.type === "page")?.webSocketDebuggerUrl;
  }, "browser endpoint");
  ws = new WebSocket(endpoint);
  await new Promise((resolve, reject) => {
    ws.addEventListener("open", resolve, { once: true });
    ws.addEventListener("error", reject, { once: true });
  });
  const jobs = new Map();
  let next = 0;
  ws.addEventListener("message", ({ data }) => {
    const result = JSON.parse(data);
    if (!jobs.has(result.id)) return;
    const { resolve, reject } = jobs.get(result.id);
    jobs.delete(result.id);
    if (result.error) reject(Error(result.error.message));
    else resolve(result.result);
  });
  function cdp(method, params = {}) {
    const id = ++next;
    return new Promise((resolve, reject) => {
      jobs.set(id, { resolve, reject });
      ws.send(JSON.stringify({ id, method, params }));
    });
  }
  async function evaluate(expression) {
    const response = await cdp("Runtime.evaluate", { expression, returnByValue: true });
    if (response.exceptionDetails) throw Error(response.exceptionDetails.exception?.description);
    return response.result.value;
  }
  const wait = (js, description) => eventually(() => evaluate(js), description);
  async function click(text, scope = "document") {
    const expression = `[...(${scope}?.querySelectorAll('button') ?? [])].find(
      button => button.textContent.trim() === ${JSON.stringify(text)} && !button.disabled)`;
    await wait(`Boolean(${expression})`, text);
    await evaluate(`${expression}.click()`);
  }
  await cdp("Page.navigate", { url: origin });
  await click("Проверка оптимизатора");
  await wait("!!document.querySelector('input[name=token]')", "operator login");
  await evaluate(`(() => {
    const input = document.querySelector('input[name=token]');
    input.value = ${JSON.stringify(key)};
    input.dispatchEvent(new Event('input', { bubbles: true }));
  })()`);
  await click("Войти как оператор");
  if (scenario === "activation") {
    await click("Основной профиль");
    const active = "document.querySelector('[data-active-profile]')?.textContent";
    await wait(`${active}.includes('ревизия 1')`, "base active");
    const previous = await evaluate(active);
    await click("Принять кандидата");
    await click("Отмена");
    assert.equal(await evaluate(active), previous);
    await click("Принять кандидата");
    await click("Подтвердить");
    await wait(`${active}.includes('ревизия 2')`, "candidate accepted");
    assert.notEqual(await evaluate(active), previous);
    await click("Откатить основной профиль");
    await click("Подтвердить");
    await wait(`${active}.includes('ревизия 3')`, "baseline restored");
    assert.equal((await evaluate(active)).replace("ревизия 3", "ревизия 1"), previous);
    const history = await evaluate(
      "[...document.querySelectorAll('ol[aria-label=\"История основного профиля\"] li')].map(e => e.textContent.trim())"
    );
    assert.deepEqual(history.map(item => item.split(" · ")[0]), ["Откат", "Принятие", "Исходный профиль"]);
  } else {
  try {
    await wait("document.querySelectorAll('.question-list button').length === 4", "deduplicated queue");
  } catch (error) {
    console.error(await evaluate("({url: location.href, text: document.body.innerText.slice(0, 500)})"));
    throw error;
  }
  assert.deepEqual(await evaluate(
    "[...document.querySelectorAll('.question-list strong')].map(e => e.textContent.trim())"
  ), ["bow", "hair", "ribbon", "ribbon"]);
  await evaluate("document.querySelector('.question-list button').click()");
  await wait("[...document.querySelectorAll('.previews img')].filter(e => e.naturalWidth).length === 2",
    "original and crop loaded");
  assert.deepEqual(await evaluate("[...document.querySelectorAll('.previews img')].map(e => [e.naturalWidth, e.naturalHeight])"),
    [[4, 3], [2, 2]]);
  await click("Есть", "document.querySelector('article')");
  await wait("document.querySelector('.review [role=status]')?.textContent.includes('Есть')", "yes saved");
  await click("Проверенные");
  await wait("[...document.querySelectorAll('.question-list button')].some(e => e.textContent.includes('bow') && e.textContent.includes('ear'))",
    "answered question");
  await evaluate("[...document.querySelectorAll('.question-list button')].find(e => e.textContent.includes('bow') && e.textContent.includes('ear')).click()");
  await click("Нет", "document.querySelector('article')");
  await wait("document.querySelector('.review [role=status]')?.textContent.includes('Нет')", "no saved");
  await click("Неясно", "document.querySelector('article')");
  await wait("document.querySelector('.review [role=status]')?.textContent.includes('Неясно')", "unknown saved");
  const history = await evaluate("[...document.querySelectorAll('.history-list li')].slice(-3).map(e => e.textContent.trim())");
  assert.deepEqual(history.map((item) => item.split(":").at(-1).trim()), ["Есть", "Нет", "Неясно"]);
  }
  await Promise.race([cdp("Browser.close").catch(() => {}), delay(1000)]);
  console.log(scenario === "activation"
    ? "Browser verified: manual confirmation, acceptance, rollback, profile history."
    : "Browser verified: priority, deduplication, original and crop, yes/no/unknown and history.");
} finally {
  ws?.close();
  if (processHandle.exitCode === null) {
    await Promise.race([completed, delay(3000)]);
    if (processHandle.exitCode === null) processHandle.kill();
  }
}
