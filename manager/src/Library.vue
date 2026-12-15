<script setup lang="ts">
import { ref, watch, onMounted, computed } from "vue";
import { api } from "./api";
import {
  Search,
  ChevronLeft,
  ChevronRight,
  Plus,
  RefreshCw,
  ExternalLink,
} from "lucide-vue-next";
const props = defineProps<{ roots: any[]; initial: number }>();
const emit = defineEmits(["filter"]);
const root = ref(props.initial),
  source = ref(""),
  q = ref(""),
  page = ref(1);
const data = ref<any>({ items: [], count: 0 }),
  selected = ref<any>(),
  card = ref<any>(),
  busy = ref(false);
const fields = {
  aliases: "Алиасы",
  implies: "Подразумевает",
  bases: "Базовые понятия",
  similar: "Похожие",
  disabled: "Отключённые внешние связи",
};
const links = ref<Record<string, string>>({});
const own = ref(false);
const message = ref("");
const baseline = ref("");
const draft = computed(() =>
  JSON.stringify([
    card.value?.name,
    card.value?.wiki,
    card.value?.internal,
    own.value,
    card.value?.description,
    links.value,
  ]),
);
const dirty = computed(() => baseline.value !== draft.value);
async function syncWiki() {
  const c = card.value,
    row = selected.value;
  busy.value = true;
  try {
    const saved = await api(
      `library/cards/${c.id}/sync`,
      { version: c.version },
      true,
    );
    if (card.value === c) {
      await open(row);
      message.value =
        saved.version === c.version
          ? "Изменений нет"
          : "Данные Danbooru обновлены";
      await load(false);
    }
  } finally {
    busy.value = false;
  }
}
const rule = ref<any>();
const unavailable = ref<Record<number, boolean>>({});
function editRule(r?: any) {
  rule.value = r
    ? { ...r, tags: r.tags.join(", ") }
    : {
        task: "distinguish",
        tags: card.value.name,
        text: "",
        descendants: true,
      };
}
async function saveRule() {
  const r = rule.value;
  await api("library/instructions", {}, true, {
    ...r,
    tags: r.tags
      .split(",")
      .map((s: string) => s.trim())
      .filter(Boolean),
  });
  await open(selected.value);
}
let query = 0,
  opening = 0;
async function load(reset = true) {
  if (reset) page.value = 1;
  const ticket = ++query;
  const result = await api("library", {
    q: q.value,
    root: root.value,
    source: source.value,
    page: page.value,
  });
  if (ticket === query) data.value = result;
}
watch([q, root, source], () => load());
onMounted(() => load());
async function open(row: any, version?: number) {
  const id = ++opening;
  const result = row.id
    ? await api("library/cards/" + row.id, version ? { version } : {})
    : { name: row.name, wiki: row.name, description: null, internal: false };
  if (id !== opening) return;
  card.value = result;
  selected.value = row;
  rule.value = null;
  unavailable.value = {};
  message.value = "";
  own.value = result.description !== null;
  for (const k of Object.keys(fields))
    links.value[k] = (result[k] || []).join(", ");
  baseline.value = draft.value;
}
async function save() {
  const values = Object.fromEntries(
    Object.entries(links.value).map(([k, v]) => [
      k,
      v
        .split(",")
        .map((t) => t.trim())
        .filter(Boolean),
    ]),
  );
  const c = card.value;
  busy.value = true;
  try {
    const result = await api("library/cards", {}, true, {
      ...values,
      id: c.id,
      version: c.history?.[0].version,
      name: c.name,
      wiki: c.wiki,
      description: own.value ? (c.description ?? "") : null,
      internal: c.internal,
    });
    await load();
    const row = (
      await api("library", { q: result.name, root: root.value, limit: 1 })
    ).items[0];
    await open(row);
  } finally {
    busy.value = false;
  }
}
async function refresh() {
  busy.value = true;
  try {
    await api("library/import", {}, true);
    await load();
  } finally {
    busy.value = false;
  }
}
</script>
<template>
  <main class="knowledge">
    <section class="library">
      <div class="row">
        <h2>Библиотека тегов</h2>
        <div class="grow" />
        <button
          title="Перечитать словари моделей"
          @click="refresh"
          :disabled="busy"
        >
          <RefreshCw />
        </button>
        <button class="primary" @click="open({ name: q.trim(), models: [] })">
          <Plus />Новый тег
        </button>
      </div>
      <div class="row">
        <Search /><input
          class="grow"
          v-model="q"
          placeholder="Название, алиас или описание"
          type="search"
        />
      </div>
      <div class="row toolbar">
        <select v-model="root" class="grow">
          <option :value="0">Все датасеты</option>
          <option v-for="r in roots" :value="r.id">
            {{ r.path.split(/[\\/]/).pop() }}
          </option>
        </select>
        <select v-model="source" class="grow">
          <option value="">Все источники</option>
          <option value="dataset">В подписях</option>
          <option value="cards">С карточками</option>
          <option value="models">Все модели</option>
          <option v-for="m in data.models" :value="m">{{ m }}</option>
        </select>
      </div>
      <div v-for="warning in data.warnings" class="warning">{{ warning }}</div>
      <div class="row">
        <b class="grow">{{ data.count.toLocaleString("ru") }} названий</b>
        <button
          :disabled="page <= 1"
          @click="
            page--;
            load(false);
          "
        >
          <ChevronLeft />
        </button>
        {{ page }} / {{ Math.max(1, Math.ceil(data.count / 40)) }}
        <button
          :disabled="page * 40 >= data.count"
          @click="
            page++;
            load(false);
          "
        >
          <ChevronRight />
        </button>
      </div>
      <div class="results">
        <button
          v-for="row in data.items"
          :key="row.name"
          :class="{ active: row.name === selected?.name }"
          @click="open(row)"
        >
          <span class="grow clip" :title="row.name">{{ row.name }}</span>
          <span class="meta"
            >{{ row.internal ? "Служебный" : row.id ? "Карточка" : "" }}
            {{ row.models.length ? "Моделей: " + row.models.length : "" }}</span
          >
          <b
            >{{ row.local
            }}<template v-if="root"> / {{ row.count }}</template></b
          >
        </button>
        <p v-if="!data.count">Совпадений нет. Можно создать свой тег.</p>
      </div>
    </section>
    <aside class="card" v-if="card">
      <div class="row">
        <small class="grow">{{
          card.id ? "Карточка · №" + card.version : "Без карточки"
        }}</small
        ><button
          @click="
            card = null;
            selected = null;
          "
        >
          Закрыть
        </button>
      </div>
      <h2>{{ selected.name || "Новый тег" }}</h2>
      <div class="row">
        <button
          v-if="selected.count"
          @click="emit('filter', selected.name, selected.local ? root : 0)"
        >
          Кадры · {{ selected.local || selected.count }}
        </button>
        <a
          v-if="card.wiki"
          :href="
            'https://danbooru.donmai.us/wiki_pages/' +
            encodeURIComponent(card.wiki)
          "
          target="_blank"
          rel="noopener noreferrer"
          >Danbooru Wiki <ExternalLink
        /></a>
      </div>
      <div v-if="selected.reason" class="meta">
        Совпадение: {{ selected.reason }}
      </div>
      <div v-for="m in selected.models" class="meta">
        {{ m.model }} ·
        {{
          m.category === 9 ? "рейтинг" : m.category === 4 ? "персонаж" : "общий"
        }}
        · #{{ m.external }}
      </div>
      <select
        v-if="card.history"
        :value="card.version"
        @change="
          open(selected, Number(($event.target as HTMLSelectElement).value))
        "
      >
        <option v-for="v in card.history" :value="v.version">
          №{{ v.version }} · {{ v.author }} · {{ v.created }} UTC
        </option>
      </select>
      <label>Название<input v-model="card.name" /></label>
      <label
        >Имя на Danbooru<input
          v-model="card.wiki"
          placeholder="По умолчанию совпадает с названием"
      /></label>
      <label
        ><input type="checkbox" v-model="card.internal" />Служебное
        понятие</label
      >
      <label><input type="checkbox" v-model="own" />Моё определение</label>
      <textarea
        v-if="own"
        v-model="card.description"
        rows="4"
        placeholder="Что означает тег и когда его применять"
      />
      <details>
        <summary>Связи и алиасы</summary>
        <label v-for="(label, k) in fields"
          >{{ label }}<input v-model="links[k]" placeholder="Через запятую"
        /></label>
        <p v-if="card.former?.length">
          Прежние имена: {{ card.former.join(", ") }}
        </p>
      </details>
      <button
        class="primary"
        :disabled="busy || !card.name.trim()"
        @click="save"
      >
        {{ card.id ? "Сохранить новой версией" : "Создать карточку" }}
      </button>
      <template v-if="card.id">
        <p v-if="dirty" class="warning">
          Сохраните правки перед обновлением Wiki или инструкций.
        </p>
        <button
          :disabled="busy || dirty || card.history[0].version !== card.version"
          @click="syncWiki"
        >
          <RefreshCw />Обновить из Danbooru
        </button>
        <div v-if="message">{{ message }}</div>
        <details v-if="card.external">
          <summary>Danbooru · {{ card.external.name }}</summary>
          <small>{{ card.checked }}</small>
          <pre>{{ card.external.body ?? "Статья Wiki отсутствует" }}</pre>
          <p>Алиасы: {{ card.external.aliases.join(", ") || "—" }}</p>
          <p v-if="card.external.alias_of.length">
            Ведёт к: {{ card.external.alias_of.join(", ") }}
          </p>
          <p>Импликации: {{ card.external.implies.join(", ") || "—" }}</p>
          <p>Обратные: {{ card.external.children.join(", ") || "—" }}</p>
        </details>
        <div v-if="card.parents.length">
          Основания:
          {{ card.parents.map((p: any) => p[0] + " · " + p[2]).join(", ") }}
        </div>
        <div v-if="card.children.length">
          Конкретизации: {{ card.children.join(", ") }}
        </div>
        <details>
          <summary>Общие инструкции · {{ card.instructions.length }}</summary>
          <div v-for="r in card.instructions" :key="r.id">
            <p>{{ r.task }} · №{{ r.version }} · {{ r.tags.join(", ") }}</p>
            <p>{{ r.text }}</p>
            <button @click="editRule(r)">Изменить для всех</button>
          </div>
          <button @click="editRule()">+ Инструкция</button>
          <form v-if="rule" @submit.prevent="saveRule">
            <label>Задача<input v-model="rule.task" required /></label>
            <label>Теги<input v-model="rule.tags" required /></label>
            <label
              ><input type="checkbox" v-model="rule.descendants" />Включая
              конкретизации</label
            >
            <textarea
              v-model="rule.text"
              required
              rows="4"
              placeholder="Что проверить"
            />
            <button :disabled="dirty || busy">Сохранить инструкцию</button>
          </form>
        </details>
        <details>
          <summary>Примеры · {{ card.examples.length }}</summary>
          <p v-if="!card.examples.length">
            Откройте кадр в галерее и выберите «Пример для тега».
          </p>
          <div v-for="(ex, i) in card.examples" :key="card.version + '-' + i">
            <b
              >{{ ex.positive ? "Подходит" : "Не подходит" }} ·
              {{ ex.region ? "Регион" : "Кадр" }} №{{ ex.image }}</b
            >
            <p v-if="unavailable[Number(i)]">Пример недоступен</p>
            <img
              v-else
              loading="lazy"
              :src="`/api/library/cards/${card.id}/examples/${card.version}/${i}`"
              @error="unavailable[Number(i)] = true"
            />
            <p>{{ ex.note }}</p>
          </div>
        </details>
      </template>
    </aside>
    <aside class="card help" v-else>
      <h2>Сведения о теге</h2>
      <p>
        Выберите название слева, чтобы увидеть источники, открыть кадры или
        добавить определение.
      </p>
      <p>
        Числа справа — количество кадров с тегом в рабочей подписи. Выберите
        датасет для сравнения с общей частотой.
      </p>
    </aside>
  </main>
</template>
<style scoped>
h2 {
  font-size: 20px;
  margin: 6px 0 12px;
  overflow-wrap: anywhere;
}
.card {
  width: 39%;
  max-width: 570px;
  padding: 20px;
  gap: 14px;
}
.card > * {
  flex-shrink: 0;
}
.card label {
  flex-wrap: wrap;
}
.card label input:not([type="checkbox"]) {
  width: 100%;
}
.card details label {
  margin: 12px 0;
}
.card img,
.card textarea {
  width: 100%;
  margin: 8px 0;
}
.card .primary {
  background: var(--accent);
  justify-content: center;
}
a {
  color: #c3baff;
}
.help {
  color: #a7afc3;
  padding-top: 12vh;
}
.results {
  margin-top: 12px;
}
.results button {
  width: 100%;
  text-align: left;
  border-radius: 0;
  border: 0;
  border-bottom: 1px solid var(--line);
  padding: 11px 8px;
}
.results button:not(.active) {
  background: none;
}
.results button:hover {
  background: #242536;
}
.results b {
  min-width: 45px;
  text-align: right;
  color: #9ad9cd;
}
.knowledge .row {
  flex-wrap: wrap;
}
@media (max-width: 750px) {
  .card:not(.help) {
    position: fixed;
    inset: 64px 0 0;
    width: 100%;
    margin-left: auto;
  }
  .help {
    display: none;
  }
}
</style>
