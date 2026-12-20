<script setup lang="ts">
import { computed, onMounted, ref } from "vue";
import { api, error } from "./api";
const catalog = ref<any>({ accepted: {}, versions: [] }),
  knowledge = ref<any>({ changes: [] });
const modes = {
  unknown: "Влияние неизвестно",
  semantic: "Меняет разметку",
  editorial: "Редакционная правка",
};
const blank = () => ({
  stage: "tag",
  name: "",
  procedure: "",
  reason: "",
  parent: null,
  parameters: {},
  impact: { mode: "semantic", source: "", stage: "", tags: [] },
});
const form = ref<any>(blank()),
  params = ref("{}"),
  tags = ref(""),
  compare = ref(0),
  diff = ref<any>(),
  message = ref("");
const current = computed(() => catalog.value.accepted[form.value.stage] || 0);
const impact = ref<any>(),
  related = ref("");
const split = (s: string) =>
  s
    .split(",")
    .map((x) => x.trim())
    .filter(Boolean);
async function load() {
  [catalog.value, knowledge.value] = await Promise.all([
    api("methods"),
    api("impacts"),
  ]);
}
function select(v?: any) {
  form.value = v
    ? {
        ...blank(),
        stage: v.stage,
        name: v.name,
        parent: v.id,
        procedure: v.procedure,
        impact: { ...v.impact },
      }
    : blank();
  params.value = JSON.stringify(v?.parameters || {}, null, 2);
  tags.value = form.value.impact.tags.join(", ");
  compare.value = current.value;
  diff.value = null;
  message.value = "";
}
async function save() {
  let parameters;
  try {
    parameters = JSON.parse(params.value);
  } catch {
    error.value = "Проверьте JSON параметров";
    return;
  }
  const v = form.value;
  const id = await api("methods", {}, true, {
    ...v,
    parameters,
    impact: { ...v.impact, tags: split(tags.value) },
  });
  await load();
  select(catalog.value.versions.find((m: any) => m.id === id));
  message.value = `Сохранён черновик №${id}`;
}
async function accept() {
  const id = form.value.parent;
  await api(`methods/${id}/accept`, { expected: current.value }, true);
  await load();
  message.value = `Принята версия №${id}`;
}
async function compareVersions() {
  diff.value = (
    await api("methods", { left: compare.value, right: form.value.parent })
  ).changes;
}
function chooseChange(c: any) {
  impact.value = { ...c, impact: { ...c.impact } };
  related.value = c.impact.tags.join(", ");
  message.value = "";
}
async function classify() {
  const c = impact.value;
  await api(
    `impacts/${c.revision}`,
    { library: knowledge.value.library, expected: c.digest },
    true,
    { ...c.impact, tags: split(related.value) },
  );
  await load();
  message.value = `Влияние ревизии №${c.revision} сохранено`;
}
onMounted(load);
</script>
<template>
  <main class="methods">
    <aside>
      <small>Методики этапов</small>
      <button class="primary" @click="select()">+ Новая методика</button>
      <button
        v-for="v in catalog.versions"
        :key="v.id"
        :class="{ active: v.id === form.parent }"
        @click="select(v)"
      >
        №{{ v.id }} · {{ v.stage }} · {{ v.name }}
        <b v-if="catalog.accepted[v.stage] === v.id">● Принята</b>
      </button>
    </aside>
    <section class="library">
      <p v-if="message" role="status">{{ message }}</p>
      <div class="columns">
        <section>
          <h2>
            {{ form.parent ? `Версия №${form.parent}` : "Новая методика" }}
          </h2>
          <template v-if="form.parent">
            <div
              v-for="v in catalog.versions.filter(
                (x: any) => x.id === form.parent,
              )"
              class="meta"
            >
              {{ v.author }} · {{ v.created }} UTC · {{ v.reason }}
              {{ v.parent ? `← №${v.parent}` : "" }}
            </div>
            <div class="row toolbar">
              <button v-if="current !== form.parent" @click="accept">
                Принять №{{ form.parent }}
              </button>
              <b v-else>Принята</b>
              <select
                aria-label="Основание сравнения"
                v-model="compare"
                @change="diff = null"
              >
                <option :value="0">Сравнить с…</option>
                <option v-for="v in catalog.versions" :value="v.id">
                  №{{ v.id }} · {{ v.name }}
                </option>
              </select>
              <button :disabled="!compare" @click="compareVersions">
                Сравнить
              </button>
            </div>
            <pre v-if="diff">{{ JSON.stringify(diff, null, 2) }}</pre>
            <small>Изменения создадут новую версию</small>
          </template>
          <form @submit.prevent="save">
            <label
              >Этап<input
                v-model.trim="form.stage"
                :disabled="!!form.parent"
                required
                placeholder="tag, merge, review"
            /></label>
            <label
              >Название<input
                v-model.trim="form.name"
                :disabled="!!form.parent"
                required
            /></label>
            <label
              >Инструкция<textarea v-model="form.procedure" required rows="5" />
            </label>
            <details>
              <summary>Параметры запуска · JSON</summary>
              <textarea rows="5" v-model="params" />
            </details>
            <label
              >Причина изменения<input v-model="form.reason" required
            /></label>
            <select aria-label="Влияние методики" v-model="form.impact.mode">
              <option v-for="(label, id) in modes" :value="id">
                {{ label }}
              </option>
            </select>
            <template v-if="form.impact.mode === 'semantic'">
              <input
                v-model="tags"
                placeholder="Любой из тегов через запятую · пусто = все"
              />
              <input
                v-model.trim="form.impact.source"
                placeholder="Источник области · пусто = все"
              />
            </template>
            <button class="primary">Сохранить черновик</button>
          </form>
        </section>
        <section>
          <h2>Влияние знаний</h2>
          <p class="meta">
            Изменения без оценки:
            {{
              knowledge.changes.filter((c: any) => c.impact.mode === "unknown")
                .length
            }}. Выберите ревизию, чтобы уточнить область проверки.
          </p>
          <form v-if="impact" @submit.prevent="classify">
            <b>№{{ impact.revision }} · {{ impact.label }}</b>
            <select aria-label="Влияние знания" v-model="impact.impact.mode">
              <option v-for="(label, id) in modes" :value="id">
                {{ label }}
              </option>
            </select>
            <template v-if="impact.impact.mode === 'semantic'">
              <input
                v-model.trim="impact.impact.stage"
                placeholder="Этап · пусто = все"
              />
              <input
                v-model.trim="impact.impact.source"
                placeholder="Источник · пусто = все"
              />
              <input
                v-model="related"
                placeholder="Любой из тегов через запятую"
              />
              <span class="meta"
                >Пустые поля не ограничивают поиск. Для инструкций учитываются и
                исходные привязки.</span
              >
            </template>
            <button class="primary">Сохранить влияние</button>
          </form>
          <button
            class="entry"
            v-for="c in knowledge.changes"
            :key="c.revision"
            @click="chooseChange(c)"
          >
            №{{ c.revision }} · {{ c.label }}<br /><span class="meta">{{
              modes[c.impact.mode as keyof typeof modes]
            }}</span>
          </button>
        </section>
      </div>
    </section>
  </main>
</template>
<style scoped>
.columns {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(min(320px, 100%), 1fr));
  gap: 28px;
  max-width: 1100px;
}
section {
  min-width: 0;
  overflow-wrap: anywhere;
}
form,
label {
  display: grid;
  gap: 8px;
  align-items: stretch;
}
form {
  margin: 14px 0;
  gap: 14px;
}
textarea,
.entry {
  width: 100%;
  text-align: left;
}
.entry {
  margin-bottom: 6px;
}
pre {
  white-space: pre-wrap;
  overflow-wrap: anywhere;
}
[role="status"] {
  color: #73dcbc;
}
</style>
