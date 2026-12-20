<script setup lang="ts">
import { onMounted, ref } from "vue";
import { api, error } from "./api";

const cycles = ref<any[]>([]);
const current = ref<any>(null);
const reconcileResult = ref<any>(null);
const policyText = ref("");
const message = ref("");
const labels: Record<string, string> = {
  prepared: "Подготовка",
  awaiting_dot: "Ожидание Dot",
  checking: "Проверка",
  series: "Серия",
  reconciling: "Сверка",
  paused: "Пауза",
  finished: "Завершено",
  stopped: "Остановлено",
};
const endpoint = (suffix = "") => `optimizer/operator/research/cycles${suffix}`;

async function load() {
  try {
    cycles.value = (await api(endpoint())).cycles;
  } catch {
    message.value = "Интеграция недоступна: оптимизатор не настроен";
    return;
  }
  if (current.value) await preview(current.value.id, false);
}
const stateLabel = (c: any) =>
  c?.state === "paused" && c?.stop_reason === "stop_requested"
    ? "Остановка запрошена"
    : labels[c?.state] || c?.state;
async function preview(id: string, reloadList = true) {
  current.value = await api(endpoint(`/${id}`));
  reconcileResult.value = null;
  if (reloadList) await load();
}
async function act(action: string, body: Record<string, unknown> = {}) {
  await api(endpoint(`/${current.value.id}/${action}`), {}, true, body);
  message.value = "Выполнено";
  await preview(current.value.id);
}
async function create() {
  let policy;
  try {
    policy = JSON.parse(policyText.value);
  } catch {
    error.value = "Проверьте JSON политики";
    return;
  }
  const created = await api(endpoint(), {}, true, policy);
  message.value = `Создан цикл ${created.id}`;
  await load();
  await preview(created.id, false);
}
async function reconcile() {
  reconcileResult.value = await api(endpoint(`/${current.value.id}/reconcile`));
}
onMounted(load);
</script>

<template>
  <section class="research-panel">
    <h2>Исследование Dot: операторское управление</h2>
    <p>
      Предпросмотр разрешённого снимка, запуск, остановка, отзыв, сверка и
      возобновление. Сверка только читает состояние и не разрешает
      неизвестный исход.
    </p>
    <ul>
      <li v-for="cycle in cycles" :key="cycle.id">
        <button @click="preview(cycle.id)">
          {{ cycle.id }} — {{ stateLabel(cycle) }} ·
          поколение {{ cycle.generation }} · осталось обращений
          {{ cycle.remaining.turns }}, серий {{ cycle.remaining.series }}
        </button>
      </li>
    </ul>
    <div v-if="current">
      <h3>{{ current.id }} ({{ stateLabel(current) }})</h3>
      <p>
        Владелец: {{ current.owner }} · поколение: {{ current.generation }} ·
        остаток: обращений {{ current.remaining.turns }}, серий
        {{ current.remaining.series }}, вариантов {{ current.remaining.variants }},
        вычислений {{ current.remaining.compute_seconds }} с
      </p>
      <p v-if="current.stop_reason">Причина остановки: {{ current.stop_reason }}</p>
      <div class="research-actions">
        <button @click="act('start')">Запуск</button>
        <button @click="act('resume')">Возобновление</button>
        <button @click="act('stop', { reason: 'operator_stop' })">Остановка</button>
        <button @click="act('revoke')">Отзыв</button>
        <button @click="reconcile">Сверка</button>
      </div>
      <pre v-if="reconcileResult">{{ JSON.stringify(reconcileResult, null, 2) }}</pre>
      <div v-if="current.decisions?.length">
        <h4>Проверенные решения Dot</h4>
        <ul>
          <li v-for="d in current.decisions" :key="d.turn">
            Ход {{ d.turn }} · {{ d.action }} ·
            <span v-if="d.action === 'finish'">{{ d.payload.conclusion }}</span>
            <span v-else>{{ d.payload.hypothesis || d.payload.ref || "" }}</span>
          </li>
        </ul>
      </div>
      <pre>{{ JSON.stringify(current.events, null, 2) }}</pre>
    </div>
    <details>
      <summary>Создать цикл политикой (JSON, без секретов)</summary>
      <textarea v-model="policyText" rows="12" cols="80" />
      <button @click="create">Создать</button>
    </details>
    <p v-if="message">{{ message }}</p>
  </section>
</template>
