<script setup lang="ts">
import { computed, onMounted, ref } from "vue";
import OptimizerProfiles from "./OptimizerProfiles.vue";

type Decision = "yes" | "no" | "unknown";
type Question = {
  id: string;
  path: string;
  version: number;
  region: string;
  owner: string;
  tag: string;
  decision: Decision;
  head: string | null;
  priority: {
    independent_groups: number;
    comparisons: number;
    regressions: number;
    model_conflict: boolean;
  };
};
type History = {
  kind: "human" | "tag_delta" | "model" | "journal";
  answer: Decision | null;
  author?: string;
  model?: string;
  version?: string;
  verdict?: "confirmed" | "rejected" | "pending";
  observed?: { old: boolean | null; new: boolean | null };
};
type Comparison = { before: boolean; after: boolean; source: string; outcome: string };
type Detail = Question & { history: History[]; comparisons: Comparison[] };
type Page = { items: Question[]; total: number; page_size: number };

const decisions = { yes: "Есть", no: "Нет", unknown: "Неясно" } as const;
const kinds = { human: "Пользователь", tag_delta: "Tag Delta Review", model: "Модель", journal: "Журнал" };
const journal = { confirmed: "Подтверждено", rejected: "Отклонено", pending: "Открыто" };
const outcomes: Record<string, string> = {
  improved: "улучшение", regressed: "ухудшение", inconclusive: "без вывода", failed: "сбой",
};
const tab = ref<"pending" | "answered">("pending");
const view = ref<"questions" | "profiles">("questions");
const base = "/api/optimizer-review";
const splits = ref<{ id: string; created: string }[]>([]);
const split = ref("");
const page = ref(1);
const listing = ref<Page>({ items: [], total: 0, page_size: 24 });
const question = ref<Detail>();
const locked = ref(false);
const operatorToken = ref("");
const busy = ref(false);
const message = ref("");
const saved = ref("");
const pages = computed(() => Math.max(1, Math.ceil(listing.value.total / listing.value.page_size)));
const entryPath = computed(() => question.value ? pathFor(question.value.id) : "");

function pathFor(id: string) {
  return `/${split.value}/questions/${id}`;
}

async function request<T>(path: string, body?: unknown): Promise<T> {
  const response = await fetch(base + path, body === undefined ? undefined : {
    method: "POST",
    referrerPolicy: "same-origin",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!response.ok) {
    if (response.status === 403 || response.status === 503) {
      locked.value = true;
      splits.value = [];
      question.value = undefined;
    }
    const reason = await response.json().catch(() => ({}));
    throw new Error(typeof reason.detail === "string" ? reason.detail : `Ошибка ${response.status}`);
  }
  return response.json();
}

async function perform(action: () => Promise<void>) {
  busy.value = true;
  message.value = "";
  saved.value = "";
  try {
    await action();
  } catch (error) {
    message.value = error instanceof Error ? error.message : String(error);
  } finally {
    busy.value = false;
  }
}

async function loadSplits() {
  splits.value = await request("/splits");
  locked.value = false;
  if (!splits.value.some(item => item.id === split.value)) {
    split.value = splits.value[0]?.id ?? "";
    page.value = 1;
    question.value = undefined;
  }
  await loadList();
}

async function loadList() {
  if (!split.value) {
    listing.value = { items: [], total: 0, page_size: 24 };
    return;
  }
  const query = () => `/${split.value}/questions?page=${page.value}&answered=${tab.value === "answered"}`;
  listing.value = await request(query());
  if (page.value > pages.value) {
    page.value = pages.value;
    listing.value = await request(query());
  }
}

function unlock() {
  return perform(async () => {
    const body = new URLSearchParams({ token: operatorToken.value });
    operatorToken.value = "";
    const response = await fetch("/api/optimizer/operator/session", {
      method: "POST", referrerPolicy: "same-origin", body,
    });
    if (!response.ok) throw new Error("Не удалось войти: проверьте ключ и настройки доступа Manager.");
    await loadSplits();
  });
}

function changeList(to = 1) {
  question.value = undefined;
  page.value = to;
  return perform(loadList);
}

function select(id: string) {
  return perform(async () => {
    question.value = await request(pathFor(id));
  });
}

function answer(decision: Decision) {
  if (!question.value) return;
  const id = question.value.id;
  const previous = question.value.head;
  return perform(async () => {
    try {
      await request(`${pathFor(id)}/answer`, { decision, previous });
    } catch (error) {
      if (!locked.value) {
        question.value = await request<Detail>(pathFor(id)).catch(() => undefined);
        if (!question.value) await loadList();
      }
      throw error;
    }
    question.value = await request(pathFor(id));
    await loadList();
    saved.value = `Сохранено: ${decisions[decision]}`;
  });
}

function presence(value: boolean | null = null) {
  return value === null ? "—" : value ? "есть" : "нет";
}

onMounted(() => perform(loadSplits));
</script>

<template>
  <section class="review">
    <h1>Проверка оптимизатора</h1>
    <p v-if="message" role="alert">{{ message }}</p>
    <form v-if="locked" @submit.prevent="unlock">
      <label>Ключ оператора
        <input v-model="operatorToken" name="token" type="password" autocomplete="off" required />
      </label>
      <button class="primary" :disabled="busy">Войти как оператор</button>
    </form>
    <template v-else>
      <div class="toolbar">
        <button :class="{ active: view === 'questions' }" @click="view = 'questions'">Вопросы</button>
        <button :class="{ active: view === 'profiles' }" @click="view = 'profiles'">Основной профиль</button>
      </div>
      <OptimizerProfiles v-if="view === 'profiles'" />
      <template v-else>
      <div class="toolbar">
        <label>Поисковый раздел
          <select v-model="split" :disabled="busy || !splits.length" @change="changeList()">
            <option v-for="item in splits" :key="item.id" :value="item.id">
              {{ item.created }} · {{ item.id.slice(0, 8) }}
            </option>
          </select>
        </label>
        <button :disabled="busy" @click="perform(loadSplits)">Обновить</button>
      </div>
      <p v-if="!splits.length && !busy">Нет доступных поисковых разделов.</p>
      <div v-if="split" class="review-layout">
        <section aria-label="Очередь вопросов">
          <div class="toolbar">
            <button :class="{ active: tab === 'pending' }" :disabled="busy"
              @click="tab = 'pending'; changeList()">Требуют проверки</button>
            <button :class="{ active: tab === 'answered' }" :disabled="busy"
              @click="tab = 'answered'; changeList()">Проверенные</button>
          </div>
          <p>Вопросов: {{ listing.total }}</p>
          <ol class="question-list">
            <li v-for="item in listing.items" :key="item.id">
              <button :aria-pressed="question?.id === item.id" :disabled="busy" @click="select(item.id)">
                <strong>{{ item.tag }}</strong> · {{ item.region || "весь кадр" }}
                <small>{{ item.path }} · версия {{ item.version }}</small>
                <small>
                  Сравнений: {{ item.priority.comparisons }};
                  независимых групп: {{ item.priority.independent_groups }}
                  <template v-if="item.priority.regressions"> · ухудшений: {{ item.priority.regressions }}</template>
                  <template v-if="item.priority.model_conflict"> · модели расходятся</template>
                </small>
              </button>
            </li>
          </ol>
          <p v-if="!listing.items.length && !busy">Нет вопросов в этом списке.</p>
          <div v-if="pages > 1" class="toolbar">
            <button :disabled="busy || page <= 1" @click="changeList(page - 1)">Назад</button>
            {{ page }} / {{ pages }}
            <button :disabled="busy || page >= pages" @click="changeList(page + 1)">Дальше</button>
          </div>
        </section>
        <article v-if="question" aria-label="Выбранный вопрос">
          <h2>{{ question.tag }} · {{ question.region || "весь кадр" }}</h2>
          <p>{{ question.path }} · версия {{ question.version }}
            <template v-if="question.owner"> · владелец: {{ question.owner }}</template>
          </p>
          <div class="previews">
            <figure>
              <img :src="`${base}${entryPath}/preview`" alt="Исходный кадр" />
              <figcaption>Исходный кадр</figcaption>
            </figure>
            <figure v-if="question.region">
              <img :src="`${base}${entryPath}/preview?crop=true`" alt="Вырезка области" />
              <figcaption>Вырезка области</figcaption>
            </figure>
          </div>
          <h3>Должен ли тег быть в этой области?</h3>
          <div class="toolbar">
            <button v-for="(label, value) in decisions" :key="value"
              :aria-pressed="question.head !== null && question.decision === value"
              :disabled="busy" @click="answer(value)">{{ label }}</button>
          </div>
          <p>Текущий ответ: {{ question.head ? decisions[question.decision] : "нет ответа" }}</p>
          <p v-if="saved" role="status">{{ saved }}</p>
          <h3>Сравнения</h3>
          <ul v-if="question.comparisons.length">
            <li v-for="(comparison, index) in question.comparisons" :key="index">
              {{ presence(comparison.before) }} → {{ presence(comparison.after) }}
              · {{ comparison.source }} · {{ outcomes[comparison.outcome] }}
            </li>
          </ul>
          <p v-else>Нет связанных проб.</p>
          <h3>История</h3>
          <ol class="history-list">
            <li v-for="(entry, index) in question.history" :key="index">
              {{ kinds[entry.kind] }}
              <template v-if="entry.author"> · {{ entry.author }}</template>
              <template v-if="entry.model"> · {{ entry.model }} {{ entry.version }}</template>
              <template v-if="entry.answer">: {{ decisions[entry.answer] }}</template>
              <template v-if="entry.verdict">: {{ journal[entry.verdict] }}</template>
              <template v-if="entry.observed"> · {{ presence(entry.observed.old) }} → {{ presence(entry.observed.new) }}</template>
            </li>
          </ol>
          <p v-if="!question.history.length">Решений ещё нет.</p>
        </article>
      </div>
      </template>
    </template>
  </section>
</template>

<style scoped>
.review { padding: 1rem; }
.toolbar { display: flex; flex-wrap: wrap; align-items: center; gap: .5rem; }
.review-layout { display: grid; grid-template-columns: minmax(14rem, 1fr) minmax(0, 2fr); gap: 1rem; }
.question-list { padding-inline-start: 1.5rem; }
.question-list button { width: 100%; display: block; text-align: left; margin-bottom: .35rem; }
.question-list small { display: block; overflow-wrap: anywhere; }
button[aria-pressed="true"] { outline: 2px solid currentColor; }
.previews { display: flex; flex-wrap: wrap; gap: 1rem; }
figure { margin: 0; min-width: 0; }
.previews img { display: block; max-width: 100%; max-height: 24rem; object-fit: contain; }
@media (max-width: 720px) { .review-layout { grid-template-columns: 1fr; } }
</style>
