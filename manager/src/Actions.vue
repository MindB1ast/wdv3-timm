<script setup lang="ts">
import { ref } from "vue";
import { api } from "./api";
import TagInput from "./TagInput.vue";
const props = defineProps<{ items: Record<number, number> }>();
const emit = defineEmits(["close", "finish"]);
const remove = ref(""),
  add = ref(""),
  directory = ref(""),
  preview = ref<any[]>([]),
  report = ref<any[]>([]),
  busy = ref(false);
const group = ref(localStorage.getItem("lastGroup") || "");
async function batch(apply = false) {
  busy.value = true;
  try {
    const result = await api("batch", {}, true, {
      items: props.items,
      remove: remove.value,
      add: add.value,
      apply,
    });
    preview.value = result.changes;
    if (apply) {
      localStorage.setItem("lastGroup", result.batch);
      emit("finish");
    }
  } finally {
    busy.value = false;
  }
}
async function undo() {
  await api("undo", { group: group.value }, true);
  localStorage.removeItem("lastGroup");
  emit("finish");
}
async function publish(sync = false, row?: any, choice?: string) {
  busy.value = true;
  try {
    const items = row ? { [row.id]: props.items[row.id] } : props.items;
    const result = await api("publish", {}, true, {
      items,
      directory: sync ? "" : directory.value,
      expected: row?.expected,
      choice,
    });
    if (row) report.value.splice(report.value.indexOf(row), 1, result[0]);
    else report.value = result;
  } finally {
    busy.value = false;
  }
}
</script>
<template>
  <div class="overlay">
    <div class="panel">
      <div class="row">
        <b class="grow">Выбрано · {{ Object.keys(items).length }}</b
        ><button
          :disabled="busy"
          @click="emit(report.length ? 'finish' : 'close')"
        >
          Закрыть
        </button>
      </div>
      <template v-if="!report.length">
        <button v-if="group" @click="undo">Отменить последнюю группу</button>
        <template v-if="Object.keys(items).length">
          <b>Итоговые теги · через запятую</b>
          <TagInput
            v-model="remove"
            placeholder="Удалить"
            @update:model-value="preview = []"
          /><TagInput
            v-model="add"
            placeholder="Добавить"
            @update:model-value="preview = []"
          />
          <button :disabled="busy || (!add && !remove)" @click="batch()">
            Предпросмотр
          </button>
          <template v-if="preview.length">
            <div class="changes">
              <div v-for="c in preview">
                <b>{{ c.path }}</b>
                <p>{{ c.before.join(", ") }} → {{ c.after.join(", ") }}</p>
              </div>
            </div>
            <button class="primary" :disabled="busy" @click="batch(true)">
              Применить в каталоге
            </button></template
          >
          <b>Запись рабочих версий</b>
          <input
            v-model="directory"
            placeholder="Отдельная существующая папка"
          />
          <button :disabled="busy || !directory.trim()" @click="publish()">
            Экспортировать новые TXT
          </button>
          <button class="warning" :disabled="busy" @click="publish(true)">
            Синхронизировать соседние TXT
          </button>
        </template>
        <p v-else>Отметьте кадры в галерее.</p></template
      >
      <div v-for="r in report">
        №{{ r.id }} · {{ r.status }}
        <template v-if="'disk' in r"
          ><p>На диске: {{ r.expected === null ? "Файл удалён" : r.disk }}</p>
          <p>Рабочая: {{ r.local }}</p>
          <button :disabled="busy" @click="publish(true, r, 'disk')">
            Импортировать с диска
          </button>
          <button :disabled="busy" @click="publish(true, r, 'local')">
            Записать рабочую версию
          </button></template
        >
      </div>
    </div>
  </div>
</template>
