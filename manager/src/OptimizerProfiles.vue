<script setup lang="ts">
import { onMounted, ref } from "vue";
import { api } from "./api";

type Version = { id: number; name: string; version: number; digest: string };
type Event = {
  id: number; name: string; version: number; profile: number; profile_digest: string;
  operation: "initialize" | "accept" | "rollback"; previous: number | null;
  restored: number | null; author: string; created: string;
};
type State = {
  revision: number; history: Event[]; baselines: Version[]; rollback: boolean;
  runs: string[]; active_profile: unknown;
};
type Candidate = {
  run: string; profile: unknown; digest: string; previous: { version_id: number; digest: string };
  revision: number; check: number | null; can_accept: boolean; reasons: string[];
  comparison: { matched: boolean; frames: number | null; issues: number } | null;
};
const labels = { initialize: "Исходный профиль", accept: "Принятие", rollback: "Откат" };
const path = "optimizer-review/activation";
const state = ref<State>();
const candidate = ref<Candidate>();
const run = ref("");
const baseline = ref(0);
const busy = ref(false);
const status = ref("");
const confirmation = ref<"initialize" | "accept" | "rollback">();

async function perform(action: () => Promise<void>) {
  busy.value = true;
  status.value = "";
  try { await action(); } catch { /* The Manager API helper reports the error. */ }
  finally { busy.value = false; }
}

async function load() {
  state.value = await api(path);
  if (!state.value?.runs.includes(run.value)) run.value = state.value?.runs[0] ?? "";
  if (!state.value?.baselines.some(version => version.id === baseline.value)) {
    baseline.value = state.value?.baselines[0]?.id ?? 0;
  }
  await loadCandidate();
}

async function loadCandidate() {
  candidate.value = undefined;
  if (run.value) candidate.value = await api(`${path}/candidates/${encodeURIComponent(run.value)}`);
}

function commit() {
  const action = confirmation.value;
  confirmation.value = undefined;
  if (!action || !state.value) return;
  const revision = state.value.revision;
  const selected = candidate.value;
  return perform(async () => {
    try {
      if (action === "accept" && selected?.check != null) {
        await api(`${path}/candidates/${encodeURIComponent(selected.run)}/accept`, {}, true, {
          expected_revision: selected.revision, check: selected.check,
        });
      } else if (action === "rollback") {
        await api(`${path}/rollback`, {}, true, { expected_revision: revision });
      } else if (action === "initialize" && baseline.value) {
        await api(`${path}/initialize`, {}, true, { expected_revision: revision, profile: baseline.value });
      } else {
        return;
      }
    } catch (error) {
      if (error instanceof Error) status.value = error.message;
      await load();
      return;
    }
    status.value = action === "rollback" ? "Предыдущий профиль восстановлен."
      : action === "accept" ? "Кандидат принят." : "Исходный профиль выбран.";
    await load();
  });
}

onMounted(() => perform(load));
</script>

<template>
  <section class="primary-profiles">
    <h2>Основной профиль</h2>
    <button :disabled="busy || !!confirmation" @click="perform(load)">Обновить профили</button>
    <p v-if="status" role="status">{{ status }}</p>
    <template v-if="state">
      <template v-if="!state.revision">
        <p>Основной профиль ещё не выбран.</p>
        <label>Исходная версия
          <select v-model="baseline" :disabled="busy || !!confirmation">
            <option v-for="version in state.baselines" :key="version.id" :value="version.id">
              {{ version.name }} · версия {{ version.version }} · ID {{ version.id }}
            </option>
          </select>
        </label>
        <button :disabled="busy || !baseline || !!confirmation" @click="confirmation = 'initialize'">
          Назначить исходный профиль
        </button>
      </template>
      <template v-else>
        <p data-active-profile>Профиль {{ state.history[0].name }} · версия {{ state.history[0].version }}
          · ID {{ state.history[0].profile }} · ревизия {{ state.revision }}</p>
        <details><summary>Настройки основного профиля</summary><pre>{{ state.active_profile }}</pre></details>
        <button :disabled="busy || !state.rollback || !!confirmation" @click="confirmation = 'rollback'">
          Откатить основной профиль
        </button>
      </template>
      <h3>Финальные кандидаты</h3>
      <label v-if="state.runs.length">Запуск
        <select v-model="run" :disabled="busy || !!confirmation" @change="perform(loadCandidate)">
          <option v-for="item in state.runs" :key="item" :value="item">{{ item }}</option>
        </select>
      </label>
      <p v-else>Нет зафиксированных финальных кандидатов.</p>
      <article v-if="candidate">
        <p>Основание: версия ID {{ candidate.previous.version_id }} · {{ candidate.previous.digest }}</p>
        <p>Кандидат: {{ candidate.digest }}</p>
        <p v-if="candidate.comparison">Python / ComfyUI:
          {{ candidate.comparison.matched ? "совпадают" : "не совпадают" }}
          · кадров {{ candidate.comparison.frames ?? "—" }} · замечаний {{ candidate.comparison.issues }}
        </p>
        <ul v-if="candidate.reasons.length">
          <li v-for="reason in candidate.reasons" :key="reason">{{ reason }}</li>
        </ul>
        <p v-else>Обе проверки пройдены. Входы и основание будут повторно проверены при принятии.</p>
        <details><summary>Настройки кандидата</summary><pre>{{ candidate.profile }}</pre></details>
        <button class="primary" :disabled="busy || !candidate.can_accept || !!confirmation"
          @click="confirmation = 'accept'">Принять кандидата</button>
      </article>
      <section v-if="confirmation" class="confirm-action" aria-label="Подтверждение изменения профиля">
        <p>Подтвердите: {{ labels[confirmation] }}.</p>
        <button :disabled="busy" @click="commit">Подтвердить</button>
        <button :disabled="busy" @click="confirmation = undefined">Отмена</button>
      </section>
      <h3>История основного профиля</h3>
      <ol aria-label="История основного профиля">
        <li v-for="entry in state.history" :key="entry.id">
          {{ labels[entry.operation] }} · {{ entry.name }} / {{ entry.version }} · ревизия {{ entry.id }}
          · {{ entry.author }} · {{ entry.created }}
          <template v-if="entry.restored"> · восстановлена ревизия {{ entry.restored }}</template>
        </li>
      </ol>
    </template>
  </section>
</template>

<style scoped>
.primary-profiles { overflow-wrap: anywhere; }
.primary-profiles pre { max-height: 24rem; overflow: auto; }
.confirm-action { margin-block: 1rem; padding: 1rem; border: 1px solid currentColor; }
</style>
