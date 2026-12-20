<script setup lang="ts">
import { ref, reactive, computed, onMounted } from "vue";
import {
  Layers,
  Folder,
  FolderPlus,
  Search,
  RefreshCw,
  ChevronLeft,
  ChevronRight,
  X,
  Images,
  Lock,
} from "lucide-vue-next";
import { api, error } from "./api";
import "./style.css";
import Editor from "./Editor.vue";
import Actions from "./Actions.vue";
import TagJobs from "./TagJobs.vue";
import Library from "./Library.vue";
import Methods from "./Methods.vue";
import OptimizerReview from "./OptimizerReview.vue";
import ResearchPanel from "./ResearchPanel.vue";
import { statusLabels } from "./status";
const methods = ref(false);
const review = ref(false);
const research = ref(false);
import TagInput from "./TagInput.vue";
const tags = ref(false);

const roots = ref<any[]>([]),
  items = ref<any[]>([]),
  count = ref(0),
  progress = ref(""),
  busy = ref(false);
const filters = reactive({
  root: 0,
  q: "",
  folder: "",
  caption: "",
  source: "",
  sort: "name",
  page: 1,
  missing: false,
  researched: false,
  status: "",
});
const active = computed(() => roots.value.find((r) => r.id === filters.root));
const selected = ref<Record<number, number>>({}),
  index = ref(-1),
  current = computed(() => items.value[index.value]);
const selection = computed(() => Object.keys(selected.value).length);
const actions = ref(false);
const tagging = ref(false);
function toggle(f: any) {
  if (f.id in selected.value) delete selected.value[f.id];
  else selected.value[f.id] = f.stamp;
}
async function finish() {
  actions.value = false;
  selected.value = {};
  await refresh();
  await load(false);
}
function closeEditor() {
  if (items.value.some((item) => item.changed)) load(false);
  open(-1);
}
const zoom = ref(1),
  connect = ref(false),
  path = ref(""),
  ro = ref(true);
const name = (path: string) => path.split(/[\\/]/).pop();
let request = 0;
async function load(reset = true) {
  if (reset) {
    filters.page = 1;
    index.value = -1;
  }
  const id = ++request;
  const result = await api("images", filters);
  if (id === request) {
    items.value = result.items;
    count.value = result.count;
  }
}
async function refresh() {
  const r = await api("roots");
  roots.value = r.roots;
  progress.value = r.progress.root ? `Проверено: ${r.progress.count}` : "";
}
async function scan(add = false) {
  busy.value = true;
  const timer = setInterval(refresh, 600);
  try {
    if (add) {
      filters.root = await api(
        "roots",
        { path: path.value, ro: ro.value },
        true,
      );
      connect.value = false;
    }
    await api("scan", { root: filters.root }, true);
    await refresh();
    await load();
  } finally {
    clearInterval(timer);
    busy.value = false;
  }
}
function filterTag(name: string, root: number) {
  Object.assign(filters, {
    root,
    q: name,
    folder: "",
    caption: "",
    missing: false,
    source: "",
  });
  tags.value = false;
  load();
}
function open(i: number) {
  index.value = i;
  zoom.value = 1;
}
async function step(delta: number) {
  let i = index.value + delta;
  if (i < 0 || i >= items.value.length) {
    filters.page += delta;
    await load(false);
    i = delta > 0 ? 0 : items.value.length - 1;
  }
  open(i);
}
onMounted(async () => {
  await refresh();
  await load();
});
</script>
<template>
  <header>
    <strong><Layers />WDV3</strong>
    <button
      :class="{ active: !tags && !methods && !review && !research }"
      @click="
        methods = false;
        tags = false;
        review = false;
        research = false;
        load();
      "
    >
      Датасеты
    </button>
    <button
      :class="{ active: tags }"
      @click="
        methods = false;
        tags = true;
        review = false;
        research = false;
      "
    >
      Теги
    </button>
    <button
      :class="{ active: methods }"
      @click="
        tags = false;
        methods = true;
        review = false;
        research = false;
      "
    >
      Методики
    </button>
    <button
      :class="{ active: review }"
      @click="tags = false; methods = false; research = false; review = true"
    >
      Проверка оптимизатора
    </button>
    <button
      :class="{ active: research }"
      @click="tags = false; methods = false; review = false; research = true"
    >
      Исследование Dot
    </button>
    <div class="grow" />
    <button v-if="!tags && !methods && !review && !research" class="primary" @click="connect = true">
      <FolderPlus />Подключить папку
    </button>
  </header>
  <Library
    v-if="tags"
    :initial="filters.root"
    :roots="roots"
    @filter="filterTag"
  />
  <Methods v-if="methods" />
  <OptimizerReview v-if="review" />
  <ResearchPanel v-if="research" />
  <main v-show="!tags && !methods && !review && !research">
    <aside>
      <small>Библиотека</small>
      <button
        :class="{ active: !filters.root }"
        @click="
          filters.root = 0;
          load();
        "
      >
        <Images />Все изображения
      </button>
      <button
        v-for="r in roots"
        :title="r.path"
        :class="{ active: r.id === filters.root }"
        @click="
          filters.root = r.id;
          load();
        "
      >
        <Folder /><span class="grow clip">{{ name(r.path) }}</span
        ><Lock v-if="r.ro" />{{ r.count }}
      </button>
      <template v-if="active">
        <button @click="scan()" :disabled="busy">
          <RefreshCw />Обновить индекс
        </button>
        <button
          @click="
            path = active.path;
            ro = !!active.ro;
            connect = true;
          "
        >
          {{ active.ro ? "Только чтение" : "Редактирование" }} · сменить
        </button>
        <details v-if="active.issues.length">
          <summary>Замечания · {{ active.issues.length }}</summary>
          <p v-for="issue in active.issues">{{ issue }}</p>
        </details>
      </template>
      <small>Фильтры</small>
      <label
        ><input type="checkbox" v-model="filters.researched" @change="load()" />
        Есть исследования</label
      >
      <select
        aria-label="Актуальность"
        v-model="filters.status"
        @change="load()"
      >
        <option value="">Без оценки актуальности</option>
        <option value="all">Все со статусом</option>
        <option v-for="(label, id) in statusLabels" :value="id">
          {{ label }}
        </option>
      </select>
      <input
        v-model="filters.folder"
        placeholder="Часть пути"
        @change="load()"
      />
      <input
        v-model="filters.source"
        placeholder="Детектор, например face"
        @change="load()"
      />
      <select v-model="filters.caption" @change="load()">
        <option value="">Любая подпись</option>
        <option value="yes">Есть TXT</option>
        <option value="no">Без TXT</option>
      </select>
      <label
        ><input type="checkbox" v-model="filters.missing" @change="load()" />
        Пропавшие кадры</label
      >
    </aside>
    <section class="library">
      <form class="row" @submit.prevent="load()">
        <TagInput
          class="grow"
          v-model="filters.q"
          search
          :root="filters.root"
          placeholder="Теги через пробел · school_desk_pile -chair"
        />
        <button class="primary"><Search />Найти</button>
      </form>
      <div class="row toolbar">
        <b>{{ count }} кадров</b>
        <button @click="items.forEach((f) => (selected[f.id] = f.stamp))">
          Выбрать страницу
        </button>
        <button v-if="selection" @click="selected = {}">Снять</button>
        <button @click="tagging = true">Тегировать</button>
        <button class="primary" @click="actions = true">
          Действия · {{ selection }}
        </button>
        <div class="grow" />
        <select v-model="filters.sort" @change="load()">
          <option value="name">По пути</option>
          <option value="size">По размеру</option>
          <option value="new">Новые</option>
        </select>
        <button
          :disabled="filters.page <= 1"
          @click="
            filters.page--;
            load(false);
          "
        >
          <ChevronLeft />
        </button>
        {{ filters.page }} / {{ Math.max(1, Math.ceil(count / 48)) }}
        <button
          :disabled="filters.page * 48 >= count"
          @click="
            filters.page++;
            load(false);
          "
        >
          <ChevronRight />
        </button>
      </div>
      <div v-if="busy">{{ progress || "Индексация…" }}</div>
      <div v-else-if="!items.length" class="empty">
        <Images />
        <h2>
          {{
            roots.length ? "Нет совпадений" : "Подключите папку с изображениями"
          }}
        </h2>
        {{
          roots.length
            ? "Попробуйте изменить фильтры"
            : "Подписи из соседних TXT появятся в галерее."
        }}
      </div>
      <div class="grid">
        <article
          v-for="(f, i) in items"
          :key="f.id"
          :title="f.path"
          @click="open(i)"
        >
          <input
            type="checkbox"
            :checked="f.id in selected"
            @click.stop="toggle(f)"
          />
          <img
            v-if="f.present && f.width"
            loading="lazy"
            :src="`/api/picture/${f.id}?thumb=true`"
          />
          <div v-else class="placeholder">Нет превью</div>
          <div class="clip">{{ name(f.path) }}</div>
          <div class="meta" v-if="f.status">{{ statusLabels[f.status] }}</div>
          <footer>
            {{ f.width }} × {{ f.height }} ·
            {{ f.problem || (f.base ? "TXT" : "Без TXT") }}
          </footer>
        </article>
      </div>
    </section>
  </main>
  <div class="overlay" v-if="connect">
    <form class="panel" @submit.prevent="scan(true)">
      <h2>Папка датасета</h2>
      <input required v-model="path" placeholder="C:\Datasets\…" />
      <label><input type="checkbox" v-model="ro" /> Только чтение</label>
      <div class="row">
        <button class="primary" :disabled="busy">Подключить</button
        ><button type="button" @click="connect = false">Отмена</button>
      </div>
    </form>
  </div>
  <div class="viewer" v-if="current">
    <header>
      <button @click="closeEditor"><X />Галерея</button
      ><span class="clip grow" :title="current.path">{{ current.path }}</span>
      <input type="range" min="1" max="6" step=".1" v-model.number="zoom" />
      <button :disabled="index === 0 && filters.page === 1" @click="step(-1)">
        <ChevronLeft />
      </button>
      <button
        :disabled="index + 1 + (filters.page - 1) * 48 >= count"
        @click="step(1)"
      >
        <ChevronRight />
      </button>
    </header>
    <Editor
      :key="current.id"
      :id="current.id"
      :zoom="zoom"
      @changed="
        current.stamp = $event;
        current.changed = true;
      "
    />
  </div>
  <TagJobs v-if="tagging" :items="selected" @close="tagging = false" />
  <Actions
    v-if="actions"
    :items="selected"
    @close="actions = false"
    @finish="finish"
  />
  <button class="error" v-if="error" @click="error = ''">
    {{ error }}<X />
  </button>
</template>
