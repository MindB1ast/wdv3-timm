<script setup lang="ts">
import { computed, onMounted, ref } from "vue";
import { api, error } from "./api";
import TagInput from "./TagInput.vue";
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
    if (JSON.stringify(from) === JSON.stringify(to)) return [];
    return [
      {
        label: k ? `${(av || bv).source} ${k.slice(0, 6)}` : "Итог",
        add: to.filter((t) => !from.includes(t)),
        remove: from.filter((t) => !to.includes(t)),
        from,
        to,
      },
    ];
  });
});
function select(key = "") {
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
        <g v-if="box">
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
      </div>
      <button v-if="!locked && version !== info.head" @click="save(true)">
        Сделать рабочей копией
      </button>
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
        {{ r.depth ? "↳" : "" }} {{ r.source }} ·
        {{ r.region_key.slice(0, 6) }} · {{ r.tags.length }} тегов
      </button>
      <span v-if="!state.record" class="meta"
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
      <details v-if="state.record">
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
        <div style="color: #ffaca7" v-if="d.remove.length">
          − {{ d.remove.join(", ") }}
        </div>
        <div style="color: #73dcbc" v-if="d.add.length">
          + {{ d.add.join(", ") }}
        </div>
        <div v-if="!d.add.length && !d.remove.length">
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
