<script setup lang="ts">
import { computed, onMounted, onUnmounted, ref } from "vue";
import { X } from "lucide-vue-next";

type Mode = "local" | "remote";
type Device = "cpu" | "cuda";
type Profile = { id: string; name: string };
type Binding = {
  id: string;
  mode: Mode;
  device: Device;
  profile: string;
  total: number;
};
type Job = Binding & {
  state: string;
  completed: number;
  terminal: boolean;
  results: { id: number; caption: string }[];
};

const props = defineProps<{ items: Record<number, number> }>();
const emit = defineEmits(["close"]);
const dialog = ref<HTMLDialogElement>();
const profiles = ref<Profile[]>([]);
const job = ref<Job | null>(null);
const mode = ref<Mode>("local");
const localDevice = ref<Device | "">("");
const profile = ref("");
const device = computed(() => mode.value === "remote" ? "cuda" : localDevice.value);
const selection = computed(() =>
  Object.entries(props.items).map(([id, stamp]) => ({ id: Number(id), stamp })),
);
const placements = { local: "Локально", remote: "Удалённо" };
const states: Record<string, string> = {
  queued: "В очереди",
  starting: "Запуск",
  running: "Выполняется",
  paused: "Приостановлено",
  paused_memory: "Пауза: недостаточно оперативной памяти (RAM) или видеопамяти (VRAM)",
  paused_cuda: "Пауза: выбранное устройство CUDA недоступно",
  cancelling: "Отмена запрошена",
  cancel_requested: "Отмена запрошена",
  cancelled: "Отменено",
  completed: "Завершено",
  failed: "Ошибка",
  unknown: "Исход неизвестен",
};
const busy = ref(false);
const submitting = ref(false);
const failure = ref("");
const rejection = ref("");
const pending = computed(() => job.value !== null && !job.value.terminal);
const unknownOutcome = computed(() => job.value?.state === "unknown");
const resourcePause = computed(() =>
  job.value?.state === "paused_memory" || job.value?.state === "paused_cuda",
);
const locked = computed(() => busy.value || !!failure.value || pending.value);
const canStart = computed(() =>
  !locked.value && selection.value.length > 0 && !!device.value &&
  profiles.value.some((p) => p.id === profile.value),
);
const cancelling = computed(() =>
  ["cancelling", "cancel_requested"].includes(job.value?.state ?? ""),
);
const jobProfile = computed(() =>
  profiles.value.find((p) => p.id === job.value?.profile)?.name ?? "Закреплённый профиль",
);

const storageKey = "wdv3.tag-jobs.pending";
const operatorRequired = "Требуется операторский доступ. Войдите в Manager как оператор.";
const refusals = new Map([
  [400, "Задание отклонено. Проверьте параметры."],
  [403, operatorRequired],
  [409, "Запуск отклонён. Проверьте текущее задание и обновите выборку."],
  [422, "Проверьте выбранные кадры, устройство и профиль."],
]);
function check(valid: unknown): asserts valid {
  if (!valid) throw new Error();
}
function record(value: unknown): value is Record<string, unknown> {
  return value !== null && typeof value === "object" && !Array.isArray(value);
}
function profileId(value: unknown): value is string {
  return typeof value === "string" && /^[^/\\\x00-\x1f]{1,256}$/u.test(value);
}
function binding(value: unknown): Binding {
  check(record(value));
  const { id, mode, device, profile, total } = value;
  check(typeof id === "string" && /^[a-f0-9]{32}$/.test(id));
  check(mode === "local" || mode === "remote");
  check(device === "cuda" || (mode === "local" && device === "cpu"));
  check(profileId(profile));
  check(typeof total === "number" && Number.isSafeInteger(total) && total > 0);
  return { id, mode, device, profile, total };
}
function checkTarget(target: Binding, expected: Binding) {
  check(target.id === expected.id && target.mode === expected.mode &&
    target.device === expected.device && target.profile === expected.profile &&
    target.total === expected.total);
}
function validateJob(value: unknown, expected?: Binding): Job {
  check(record(value));
  const target = binding(value);
  if (expected) checkTarget(target, expected);
  const { state, completed, terminal, detail, results } = value;
  check(typeof state === "string" && Object.hasOwn(states, state));
  check(typeof terminal === "boolean" &&
    terminal === ["completed", "cancelled", "failed"].includes(state));
  check(typeof completed === "number" && Number.isSafeInteger(completed) &&
    completed >= 0 && completed <= target.total);
  check(typeof detail === "string" && Array.isArray(results) && results.length <= completed);
  if (state === "completed") check(completed === target.total && results.length === completed);
  const seen = new Set<number>();
  const rows = results.map((row: unknown) => {
    check(record(row));
    const { id, caption } = row;
    check(typeof id === "number" && Number.isSafeInteger(id) && id > 0 && !seen.has(id));
    check(typeof caption === "string");
    seen.add(id);
    return { id, caption };
  });
  return { ...target, state, completed, terminal, results: rows };
}

async function request(path = "", post = false, body?: unknown): Promise<unknown> {
  const response = await fetch(`/api/tag-jobs${path}`, {
    method: post ? "POST" : "GET",
    cache: "no-store",
    redirect: "error",
    headers: body ? { "Content-Type": "application/json" } : {},
    body: JSON.stringify(body),
    signal: AbortSignal.timeout(30000),
  });
  if (!response.ok) throw response.status;
  return response.json();
}

let timer: number | undefined;
let closed = false;
let missingId: string | undefined;
let profilesLoaded = false;

function showTarget(target: Binding) {
  mode.value = target.mode;
  if (target.mode === "local") localDevice.value = target.device;
  profile.value = target.profile;
}

function accept(next: Job) {
  if (closed) return;
  if (next.terminal) sessionStorage.removeItem(storageKey);
  else {
    sessionStorage.setItem(storageKey, JSON.stringify(binding(next)));
    showTarget(next);
  }
  job.value = next;
}

async function overview(confirmed?: Job) {
  const data = await request();
  check(record(data) && Array.isArray(data.profiles));
  const list = data.profiles.map((p: unknown) => {
    check(record(p) && profileId(p.id) && typeof p.name === "string" && p.name.trim());
    return { id: p.id, name: p.name };
  });
  check(new Set(list.map((p) => p.id)).size === list.length);
  const current = data.current === null ? null : validateJob(data.current);
  if (closed) return;
  profiles.value = list;
  profilesLoaded = true;
  // После сверки по ID список нужен для профилей, а не для замены результата.
  if (confirmed && (!current || current.terminal)) return;
  if (current) accept(current);
  else job.value = null;
}

async function readStatus(target: Binding) {
  missingId = undefined;
  try {
    accept(validateJob(await request(`/${target.id}`), target));
  } catch (error) {
    if (error === 404) missingId = target.id;
    throw error;
  }
}

async function verify(saved: string) {
  const target = binding(JSON.parse(saved));
  if (unknownOutcome.value) {
    check(job.value);
    checkTarget(target, job.value);
  } else if (missingId !== target.id) {
    try {
      return await readStatus(target);
    } catch (error) {
      if (error !== 404) throw error;
    }
  }
  // Для известного задания нужен ответ исполнителя; отсутствие допустимо только после GET 404.
  if (closed) return;
  check(sessionStorage.getItem(storageKey) === saved);
  const reply = await request(`/${target.id}/reconcile`, true);
  if (closed) return;
  check(sessionStorage.getItem(storageKey) === saved);
  if (record(reply) && Object.hasOwn(reply, "absent")) {
    check(!unknownOutcome.value && missingId === target.id &&
      reply.absent === true && reply.id === target.id && Object.keys(reply).length === 2);
    sessionStorage.removeItem(storageKey);
    job.value = null;
    rejection.value = "Сервер подтвердил, что задание не принято.";
    await overview();
  } else {
    accept(validateJob(reply, target));
  }
  missingId = undefined;
}

async function start() {
  check(sessionStorage.getItem(storageKey) === null);
  const items = selection.value;
  const target = binding({
    id: crypto.randomUUID().replaceAll("-", ""),
    mode: mode.value,
    device: device.value,
    profile: profile.value,
    total: items.length,
  });
  sessionStorage.setItem(storageKey, JSON.stringify(target));
  job.value = null;
  rejection.value = "";
  try {
    const next = await request("", true, {
      id: target.id,
      mode: target.mode,
      device: target.device,
      profile: target.profile,
      items,
    });
    accept(validateJob(next, target));
  } catch (error) {
    if (closed) return;
    const message = typeof error === "number" && refusals.get(error);
    if (message) {
      sessionStorage.removeItem(storageKey);
      rejection.value = message;
      await overview();
    } else {
      // Неизвестный исход: только GET исходного задания, даже после перезагрузки.
      await readStatus(target);
    }
  }
}

async function update(action: "open" | "verify" | "status" | "start" | "cancel") {
  if (busy.value || closed) return;
  if (action === "start" && !canStart.value) return;
  if (action === "cancel" && (!pending.value || unknownOutcome.value || cancelling.value || failure.value)) return;
  window.clearTimeout(timer);
  busy.value = true;
  submitting.value = action === "start";
  failure.value = "";
  try {
    const recovering = sessionStorage.getItem(storageKey);
    if (action === "start") await start();
    else if (action === "open" || action === "verify") {
      if (recovering === null) await overview();
      else if (action === "verify") await verify(recovering);
      else await readStatus(binding(JSON.parse(recovering)));
    } else {
      check(job.value && pending.value);
      const target = binding(job.value);
      if (action === "cancel") {
        accept(validateJob(await request(`/${target.id}/cancel`, true), target));
      } else await readStatus(target);
    }
    if (!closed && recovering !== null && job.value?.terminal && !profilesLoaded) {
      await overview(job.value);
    }
    if (!closed && pending.value && !unknownOutcome.value && !resourcePause.value) {
      timer = window.setTimeout(() => update("status"), 2000);
    }
  } catch (error) {
    failure.value = error === 403
      ? operatorRequired
      : "Статус не подтверждён. Перед сменой размещения или запуском сверьте задание.";
  } finally {
    submitting.value = false;
    busy.value = false;
  }
}

onMounted(() => {
  dialog.value?.showModal();
  update("open");
});
onUnmounted(() => {
  closed = true;
  window.clearTimeout(timer);
});
</script>

<template>
  <dialog
    ref="dialog"
    class="panel"
    aria-labelledby="tag-title"
    @cancel="submitting && $event.preventDefault()"
    @close="emit('close')"
  >
    <div class="row">
      <b id="tag-title" class="grow">Тегирование · выбрано {{ selection.length }}</b>
      <button aria-label="Закрыть" :disabled="submitting" @click="dialog?.close()"><X /></button>
    </div>
    <section v-if="job">
      <div class="row" role="status">
        <b class="grow">{{ states[job.state] }}</b>
        {{ job.completed }} / {{ job.total }}
      </div>
      <progress aria-label="Обработано кадров" :value="job.completed" :max="job.total || 1" />
      <div class="meta">
        Последнее задание · {{ placements[job.mode] }} ·
        {{ job.device.toUpperCase() }} · {{ jobProfile }}
      </div>
      <details v-if="job.results.length">
        <summary>Результаты · {{ job.results.length }}</summary>
        <div class="changes">
          <p v-for="result in job.results" :key="result.id">
            <b>Кадр {{ result.id }}</b> · {{ result.caption }}
          </p>
        </div>
      </details>
    </section>
    <div v-if="rejection && rejection !== failure" role="alert" class="warning">{{ rejection }}</div>
    <div v-if="failure" role="alert" class="warning">{{ failure }}</div>
    <div v-else-if="unknownOutcome" class="warning">
      Автообновление остановлено. Сверьте задание с исполнителем, чтобы уточнить исход.
    </div>
    <div v-else-if="resourcePause" class="warning">
      Задание не возобновится автоматически. Чтобы изменить размещение или устройство,
      завершите задание и дождитесь подтверждения отмены.
    </div>
    <div v-else-if="pending" class="warning">
      Смена размещения и новый запуск доступны после завершения или подтверждения отмены.
    </div>
    <fieldset :disabled="locked">
      <legend>Размещение</legend>
      <div class="row">
        <label v-for="(label, key) in placements" :key="key">
          <input type="radio" name="placement" v-model="mode" :value="key" />
          {{ label }}
        </label>
      </div>
      <div v-if="mode === 'local'" class="row">
        Устройство
        <label><input type="radio" name="device" v-model="localDevice" value="cpu" /> CPU</label>
        <label><input type="radio" name="device" v-model="localDevice" value="cuda" /> CUDA</label>
      </div>
      <div v-else>CUDA · Оригиналы будут отправлены на удалённый сервер.</div>
      <label>
        Профиль оператора
        <select class="grow" v-model="profile">
          <option value="" disabled>Выберите профиль</option>
          <option v-for="p in profiles" :key="p.id" :value="p.id">{{ p.name }}</option>
        </select>
      </label>
    </fieldset>
    <div v-if="!locked && !profiles.length" class="warning">
      Нет закреплённых профилей оператора.
    </div>
    <div v-else-if="!locked && !selection.length" class="meta">
      Для запуска выделите кадры в галерее.
    </div>
    <div class="row">
      <span class="meta grow">Только просмотр результатов. Подписи не изменятся.</span>
      <button v-if="unknownOutcome" :disabled="busy" @click="update('verify')">
        {{ busy ? "Сверяем…" : "Сверить с исполнителем" }}
      </button>
      <button v-else-if="failure" @click="update('verify')">Сверить статус</button>
      <button v-else-if="resourcePause" :disabled="busy" @click="update('cancel')">
        Завершить без повтора
      </button>
      <button v-else-if="pending" :disabled="busy || cancelling" @click="update('cancel')">
        {{ cancelling ? "Ожидаем отмены…" : "Отменить задание" }}
      </button>
      <button v-else class="primary" :disabled="!canStart" @click="update('start')">
        {{ submitting ? "Отправка…" : busy ? "Загрузка…" : "Запустить" }}
      </button>
    </div>
  </dialog>
</template>

<style scoped>
dialog {
  border: 1px solid var(--line);
  color: inherit;
}
dialog:not([open]) {
  display: none;
}
dialog::backdrop {
  background: #050610be;
}
fieldset,
section {
  display: grid;
  gap: 10px;
  min-width: 0;
}
fieldset {
  margin: 0;
  padding: 12px;
  border: 1px solid var(--line);
  border-radius: 8px;
}
progress {
  width: 100%;
  accent-color: var(--accent);
}
.row {
  flex-wrap: wrap;
}
</style>
