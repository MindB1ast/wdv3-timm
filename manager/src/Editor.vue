<script setup lang="ts">
import { computed, onMounted, ref, watch } from "vue";
import { statusLabels } from "./status";
import { api, error } from "./api";
import TagInput from "./TagInput.vue";
import Journal from "./Journal.vue";
const props = defineProps<{ id: number; zoom: number }>();
const emit = defineEmits(["changed"]);
const exampleName = ref(""),
  positive = ref(true),
  note = ref(""),
  saved = ref("");
async function addExample() {
  const name = exampleName.value.trim().replaceAll(" ", "_");
  const result = await api("library", { q: name, source: "cards", limit: 1 });
  const row = result.items[0];
  if (!row || row.reason !== "имя") {
    error.value = "Сначала создайте карточку с таким именем в разделе «Теги»";
    return;
  }
  const card = await api("library/cards/" + row.id);
  await api("library/cards/" + row.id + "/examples", {}, true, {
    image: props.id,
    version: version.value,
    region: scope.value,
    positive: positive.value,
    note: note.value,
    tag_version: card.version,
  });
  saved.value = "Добавлено: " + row.name;
}
const info = ref<any>(),
  versions = ref<any[]>([]),
  state = ref<any>(),
  other = ref<any>(),
  version = ref(0);
const scope = ref(""),
  text = ref(""),
  path = ref(""),
  box = ref(true),
  mask = ref(true),
  compare = ref(0);
const region = computed(() => state.value?.regions?.[scope.value]);
const editing = ref(false),
  target = ref(""),
  owner = ref(""),
  label = ref(""),
  coords = ref<number[]>([]),
  merge = ref(""),
  padding = ref(50),
  jobs = ref<any[]>([]),
  start = ref<number[]>();
function editBox(create = false) {
  const r = create ? null : region.value;
  target.value = r?.region_key || "";
  owner.value = create ? scope.value : r?.parent_key || "";
  label.value = r?.name || r?.source || "";
  coords.value = r ? [...r.bbox] : [0, 0, 0, 0];
  merge.value = "";
  editing.value = true;
}
function point(e: PointerEvent) {
  const svg = e.currentTarget as SVGSVGElement;
  const p = new DOMPoint(e.clientX, e.clientY).matrixTransform(
    svg.getScreenCTM()!.inverse(),
  );
  return [
    Math.max(0, Math.min(info.value.width, Math.round(p.x))),
    Math.max(0, Math.min(info.value.height, Math.round(p.y))),
  ];
}
function begin(e: PointerEvent) {
  if (!editing.value || e.button !== 0) return;
  (e.currentTarget as SVGSVGElement).setPointerCapture(e.pointerId);
  start.value = point(e);
}
function move(e: PointerEvent) {
  if (!editing.value || !start.value) return;
  const [x, y] = start.value,
    [a, b] = point(e);
  coords.value = [
    Math.min(x, a),
    Math.min(y, b),
    Math.max(x, a),
    Math.max(y, b),
  ];
}
async function submitBox(exclude = false) {
  const key = target.value;
  const op = exclude
    ? { key, exclude: true }
    : {
        name: label.value,
        owner: owner.value,
        ...(merge.value
          ? { merge: [key, merge.value], alias: "new" }
          : { bbox: coords.value, ...(key ? { key } : { alias: "new" }) }),
      };
  const result = await api("regions/" + props.id, { manual: true }, true, {
    parent: version.value,
    stamp: info.value.stamp,
    operations: [op],
    reason: exclude
      ? "Исключение области"
      : merge.value
        ? "Объединение областей"
        : "Ручная разметка",
  });
  await reload(result.draft);
  select(exclude ? "" : result.aliases.new || key);
}
async function refreshJobs() {
  const v = version.value;
  const rows = await api("region-wd/" + props.id, { version: v });
  if (version.value === v) jobs.value = rows;
}
function description(r: any) {
  if (!r) return "нет";
  return `${r.name || r.source} [${r.bbox}] → ${r.parent_key?.slice(0, 6) || "кадр"}`;
}
const origin = ref<any>();
watch([version, scope], async ([v, s], _, onCleanup) => {
  let active = true;
  onCleanup(() => {
    active = false;
  });
  origin.value = null;
  const data = await api(`provenance/${props.id}`, { version: v, scope: s });
  if (active) origin.value = data;
});
const regions = computed(() => {
  const all = Object.values<any>(state.value?.regions || {});
  const rows: any[] = [];
  function walk(parent: string, depth: number) {
    for (const r of all.filter((r) => (r.parent_key || "") === parent)) {
      rows.push({ ...r, depth });
      walk(r.region_key, depth + 1);
    }
  }
  walk("", 0);
  return rows;
});
const locked = computed(() => info.value.ro || !info.value.present);
const delta = computed(() => {
  if (!other.value) return [];
  const a = other.value,
    b = state.value;
  const keys = new Set([
    "",
    ...Object.keys(a.regions || {}),
    ...Object.keys(b.regions || {}),
  ]);
  return [...keys].flatMap((k) => {
    const av = k ? a.regions?.[k] : a,
      bv = k ? b.regions?.[k] : b;
    const from: string[] = av?.tags || [],
      to: string[] = bv?.tags || [];
    const geometry =
      k && description(av) !== description(bv)
        ? `${description(av)} → ${description(bv)}`
        : "";
    if (!geometry && JSON.stringify(from) === JSON.stringify(to)) return [];
    return [
      {
        label: k ? `${(av || bv).source} ${k.slice(0, 6)}` : "Итог",
        geometry,
        add: to.filter((t) => !from.includes(t)),
        remove: from.filter((t) => !to.includes(t)),
        from,
        to,
      },
    ];
  });
});
function select(key = "") {
  editing.value = false;
  start.value = undefined;
  saved.value = "";
  scope.value = key;
  text.value = (region.value || state.value).tags.join(", ");
}
async function show(id: number) {
  const request = ++requestedVersion;
  const result = await api("version/" + props.id, { id });
  if (request !== requestedVersion) return;
  version.value = id;
  state.value = result;
  select();
  jobs.value = [];
  void refreshJobs();
}
let requestedVersion = 0;
async function reload(id?: number) {
  const history = await api("history/" + props.id);
  info.value = history.image;
  versions.value = history.versions;
  await show(id || info.value.head);
}
async function save(restore = false) {
  const key = scope.value;
  await api("edit/" + props.id, {}, true, {
    parent: version.value,
    stamp: info.value.stamp,
    scope: restore ? "" : key,
    text: restore ? null : text.value,
  });
  await reload();
  if (key && !restore) select(key);
  emit("changed", info.value.stamp);
}
async function attach() {
  const ids = await api("import/" + props.id, { path: path.value }, true);
  await reload(ids[0]);
}
async function diff() {
  other.value = compare.value
    ? await api("version/" + props.id, { id: compare.value })
    : null;
}
onMounted(() => reload());
</script>
<template>
  <div class="workspace" v-if="state">
    <div class="canvas">
      <svg
        v-if="info.width && info.present"
        :style="{ width: zoom * 100 + '%', height: zoom * 100 + '%' }"
        :viewBox="`0 0 ${info.width} ${info.height}`"
        :class="{ drawing: editing }"
        @pointerdown="begin"
        @pointermove="move"
        @pointerup="start = undefined"
        @pointercancel="start = undefined"
      >
        <image
          :href="'/api/picture/' + id"
          :width="info.width"
          :height="info.height"
        />
        <image
          v-if="mask && region?.mask"
          :href="'data:image/png;base64,' + region.mask.png"
          :width="info.width"
          :height="info.height"
          opacity=".34"
        />
        <g v-if="box" :pointer-events="editing ? 'none' : 'auto'">
          <rect
            v-for="r in regions"
            :key="r.region_key"
            :x="r.bbox[0]"
            :y="r.bbox[1]"
            :width="r.bbox[2] - r.bbox[0]"
            :height="r.bbox[3] - r.bbox[1]"
            fill="transparent"
            :stroke="r.region_key === scope ? '#ffc769' : '#82e9dc'"
            stroke-width="2"
            vector-effect="non-scaling-stroke"
            @click="select(r.region_key)"
          />
        </g>
        <rect
          v-if="editing"
          :x="coords[0]"
          :y="coords[1]"
          :width="Math.max(0, coords[2] - coords[0])"
          :height="Math.max(0, coords[3] - coords[1])"
          fill="#ffc76933"
          stroke="#ffc769"
          stroke-width="3"
          vector-effect="non-scaling-stroke"
          pointer-events="none"
        />
      </svg>
      <p v-else>{{ info.problem || "Файл отсутствует" }}</p>
    </div>
    <aside class="editor">
      <b
        >{{ info.width }} × {{ info.height }} ·
        {{ locked ? "Только чтение" : "Рабочая версия №" + info.head }}</b
      >
      <div v-if="info.problem">{{ info.problem }}</div>
      <small>История · основание правки</small>
      <select
        :value="version"
        @change="show(Number(($event.target as HTMLSelectElement).value))"
      >
        <option v-for="v in versions" :value="v.id">
          №{{ v.id }} {{ v.kind }} {{ v.parent ? "← " + v.parent : "" }}
          {{ v.id === info.head ? "●" : "" }}
        </option>
      </select>
      <div class="meta" v-for="v in versions.filter((v) => v.id === version)">
        {{ v.author }} · {{ v.created }} UTC ·
        {{ v.scope?.slice(0, 8) || "Итог" }}
        <p v-if="state?.agent_reason">
          {{ state.agent_reason }}
        </p>
      </div>
      <button v-if="!locked && version !== info.head" @click="save(true)">
        Сделать рабочей копией
      </button>
      <Journal :image="props.id" />
      <div v-if="!locked && !editing" class="row">
        <button @click="editBox(true)">+ Область</button>
        <button v-if="region" @click="editBox()">Изменить рамку</button>
      </div>
      <form class="region-form" v-if="editing" @submit.prevent="submitBox()">
        <b>{{ target ? "Изменение" : "Новая область" }}</b>
        <input required placeholder="Название области" v-model="label" />
        <label
          >Владелец
          <select v-model="owner">
            <option value="">Весь кадр</option>
            <option
              v-for="r in regions.filter((r) => r.region_key !== target)"
              :value="r.region_key"
            >
              {{ r.name || r.source }} · {{ r.region_key.slice(0, 6) }}
            </option>
          </select>
        </label>
        <template v-if="!merge">
          Протяните рамку на изображении или задайте границы:
          <div class="bounds">
            <label v-for="(side, i) in ['Слева', 'Сверху', 'Справа', 'Снизу']"
              >{{ side }}
              <input
                type="number"
                required
                min="0"
                :max="i % 2 ? info.height : info.width"
                v-model.number="coords[i]"
              />
            </label>
          </div>
        </template>
        <select v-if="target" v-model="merge">
          <option value="">Без объединения</option>
          <option
            v-for="r in regions.filter((r) => r.region_key !== target)"
            :value="r.region_key"
          >
            Объединить с {{ r.name || r.source }} ·
            {{ r.region_key.slice(0, 6) }}
          </option>
        </select>
        <button class="primary">Сохранить черновик</button>
        <button v-if="target" type="button" @click="submitBox(true)">
          Исключить из черновика
        </button>
        <button type="button" @click="editing = false">Отмена</button>
      </form>
      <details v-if="region">
        <summary>
          Окно WD и оценки · {{ jobs.filter((j) => j.key === scope).length }}
        </summary>
        <label
          >Отступ с каждой стороны, %
          <input type="number" min="0" max="500" v-model.number="padding" />
        </label>
        <img
          v-if="Number.isFinite(padding) && padding >= 0 && padding <= 500"
          style="max-width: 100%"
          alt="Контекст WD"
          :src="`/api/coverage/${id}?version=${version}&region=${encodeURIComponent(scope)}&padding=${padding}`"
        />
        <button @click="refreshJobs">Обновить оценки</button>
        <p v-for="j in jobs.filter((j) => j.key === scope)">
          №{{ j.version }} · {{ j.profile }} · {{ j.padding }}% · {{ j.state }}
          <strong v-if="j.stale">Устарело: другая рамка</strong>
          {{ j.reason }} {{ Object.keys(j.tags).join(", ") }}
        </p>
      </details>
      <details v-if="origin">
        <summary>Происхождение · {{ statusLabels[origin.status] }}</summary>
        <div v-for="f in origin.facts">
          №{{ f.id }} · {{ f.stage }} · {{ f.source }} · {{ f.kind }}
          <div v-if="f.method">
            {{ f.method.name }} №{{ f.method.id }} · знания №{{ f.snapshot.at }}
          </div>
          <div v-if="f.declared" class="meta">
            Со слов исполнителя:
            {{
              [...f.declared.models, ...f.declared.tools].join(", ") ||
              "нет данных"
            }}
          </div>
        </div>
        <p v-for="r in origin.reasons">
          {{ r.stage }} · {{ r.why }} {{ r.change }}
        </p>
        <p v-if="origin.unclassified.length">
          Изменений знаний без оценки: {{ origin.unclassified.length }}
        </p>
        <details>
          <summary>Снимок и свидетельства</summary>
          <pre>{{ JSON.stringify(origin, null, 2) }}</pre>
        </details>
      </details>
      <div class="row" v-if="regions.length">
        <label><input type="checkbox" v-model="box" />Рамки</label
        ><label><input type="checkbox" v-model="mask" />Маска</label>
      </div>
      <button :class="{ active: !scope }" @click="select()">
        Итоговая подпись
      </button>
      <button
        v-for="r in regions"
        :class="{ active: scope === r.region_key }"
        :style="{ paddingLeft: 14 + 16 * r.depth + 'px' }"
        @click="select(r.region_key)"
      >
        {{ r.depth ? "↳" : "" }} {{ r.name || r.source }} ·
        {{ r.region_key.slice(0, 6) }} · {{ r.tags.length }} тегов
      </button>
      <span v-if="!regions.length" class="meta"
        >Нет данных о регионах и решениях модели</span
      >
      <span v-if="state.stale" class="warning"
        >Регион изменён. Проверьте и сохраните итог перед записью TXT.</span
      >
      <TagInput
        v-model="text"
        multiline
        :root="info.root"
        :readonly="!!locked"
        placeholder="Теги через запятую"
      />
      <button v-if="!locked" class="primary" @click="save()">
        Сохранить {{ scope ? "регион" : "итог" }} в новой версии
      </button>
      <details v-if="info.present">
        <summary>
          Пример для тега · {{ scope ? "регион" : "весь кадр" }}
        </summary>
        <TagInput v-model="exampleName" placeholder="Название карточки" />
        <select v-model="positive">
          <option :value="true">Подходит</option>
          <option :value="false">Не подходит</option>
        </select>
        <input v-model="note" placeholder="Пояснение" />
        <button @click="addExample">Добавить в базу знаний</button>
        <span>{{ saved }}</span>
      </details>
      <details v-if="state.record || region">
        <summary>Оценки, фильтры и постобработка</summary>
        <pre>{{
          JSON.stringify(
            region ? { ...region, mask: !!region.mask } : state.record,
            null,
            2,
          )
        }}</pre>
      </details>
      <select v-model="compare" @change="diff">
        <option :value="0">Сравнить с версией…</option>
        <option v-for="v in versions" :value="v.id">
          №{{ v.id }} · {{ v.kind }}
        </option>
      </select>
      <div v-if="other && !delta.length">Теги совпадают</div>
      <div v-for="d in delta">
        <b>{{ d.label }}</b>
        <div v-if="d.geometry">{{ d.geometry }}</div>
        <div style="color: #ffaca7" v-if="d.remove.length">
          − {{ d.remove.join(", ") }}
        </div>
        <div style="color: #73dcbc" v-if="d.add.length">
          + {{ d.add.join(", ") }}
        </div>
        <div
          v-if="
            !d.add.length && !d.remove.length && d.from.join() !== d.to.join()
          "
        >
          {{ d.from.join(", ") }} → {{ d.to.join(", ") }}
        </div>
      </div>
      <details>
        <summary>Подключить снимки WDV3</summary>
        <input
          v-model="path"
          placeholder="Путь к .package или ArtifactStore"
        /><button @click="attach">Прочитать снимки</button>
      </details>
    </aside>
  </div>
</template>
<style scoped>
.drawing {
  cursor: crosshair;
  touch-action: none;
}
.region-form {
  display: grid;
  gap: 8px;
  padding: 10px;
  border: 1px solid var(--line);
  border-radius: 8px;
}
.region-form select {
  width: 100%;
  min-width: 0;
}
.bounds {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 6px;
}
</style>
