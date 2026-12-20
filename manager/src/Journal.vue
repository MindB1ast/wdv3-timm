<script setup lang="ts">
import { ref, onMounted } from "vue";
import { api } from "./api";
const props = defineProps<{ image: number }>();
const results = ref<any>({ count: 0, items: [] }),
  page = ref(1),
  pending = ref(false);
const notes = ref<Record<string, string>>({});
const execution: Record<string, string> = {
  met: "выполнено",
  partial: "частично",
  missed: "не выполнено",
  uncertain: "неясно",
  not_visual: "не оценивается визуально",
};
const decisions: Record<string, string> = {
  pending: "Не проверено",
  confirmed: "Подтверждено",
  rejected: "Отклонено",
};
const labels: Record<string, string> = {
  success: "Ответ получен",
  partial: "Частично",
  error: "Ошибка",
  limit: "Лимит",
  no_answer: "Без ответа",
};
const roles: Record<string, string> = {
  user: "Пользователь",
  self: "Самооценка",
  reviewer: "Проверяющий",
};
const priorities: Record<string, string> = {
  critical: "Смысл сцены",
  important: "Существенно",
  detail: "Деталь",
};
const confidence: Record<string, string> = {
  high: "высокая",
  medium: "средняя",
  low: "низкая",
};
async function load(n = 1) {
  results.value = await api("attempts", { image: props.image, page: n });
  page.value = n;
}
async function vote(id: string, verdict: string) {
  pending.value = true;
  try {
    await api(`attempts/${id}/feedback`, {}, true, {
      event: crypto.randomUUID(),
      verdict,
      reason: notes.value[id],
    });
    notes.value[id] = "";
    await load(page.value);
  } finally {
    pending.value = false;
  }
}
onMounted(() => load());
</script>
<template>
  <details class="journal">
    <summary>Журнал исследований · {{ results.count }}</summary>
    <button @click="load()">Обновить</button>
    <section v-for="r in results.items" :key="r.event">
      <b>{{ r.question }}</b>
      <p class="meta">
        {{ r.subject }} · версия кадра №{{ r.version }} · {{ r.region || "кадр"
        }}<br />{{ r.stage }} №{{ r.method }} · знания №{{ r.at }} ·
        {{ r.created }} UTC
      </p>
      <span>{{ labels[r.outcome] }} · </span
      ><b class="warning">{{ decisions[r.verdict] }}</b>
      <p>{{ r.result }} {{ r.reason }}</p>
      <template v-if="r.kind === 'direct' && r.findings">
        <p v-for="(finding, i) in r.findings" :key="i">
          <strong :class="{ warning: finding.severity === 'critical' }">{{
            finding.subject
          }}</strong>
          <br />{{ finding.comment }} <br /><span class="meta"
            >{{ priorities[finding.severity] }} · уверенность:
            {{ confidence[finding.confidence] }}
            {{ finding.regions.join(", ") }}</span
          >
        </p>
        <p v-for="limit in r.limitations" class="meta">{{ limit }}</p>
        <details>
          <summary>
            {{ r.trial ? "Теги контрольного варианта" : "Проверенные теги" }} и
            первый осмотр
          </summary>
          <p>{{ r.reviewed_tags.join(", ") }}</p>
          <p>{{ r.evidence[r.findings.length] }}</p>
        </details>
      </template>
      <template v-else-if="r.kind === 'generation' && r.generation">
        <a
          :href="`/api/review/generation/image?provider=${r.generation.job.provider ?? 'horde'}&job=${encodeURIComponent(r.generation.job.id)}`"
          target="_blank"
          rel="noopener"
          >Открыть генерацию</a
        >
        <p v-if="r.generation.job.provider === 'comfyui'">
          ComfyUI · {{ r.generation.job.settings.model }} · seed {{ r.generation.job.settings.seed }} ·
          {{ r.generation.job.settings.width }}×{{ r.generation.job.settings.height }}
        </p>
        <p v-else>
          Horde · {{ r.generation.job.model }} · seed {{ r.generation.job.seed }} ·
          {{ r.generation.job.request.params.width }}×{{
            r.generation.job.request.params.height
          }}
        </p>
        <details>
          <summary>Теги и отправленный prompt</summary>
          <p>Direct: {{ r.generation.job.direct }}</p>
          <p>{{ r.generation.tags?.join(", ") }}</p>
          <template v-if="r.generation.job.provider === 'comfyui'">
            <p>{{ r.generation.job.prompt }}</p>
            <p>Исключить: {{ r.generation.job.settings.negative_prompt }}</p>
            <p>{{ r.generation.job.id }} · PNG SHA-256: {{ r.generation.job.sha256 }}</p>
            <pre>{{ r.generation.job.settings }}</pre>
          </template>
          <p v-else>{{ r.generation.job.request.prompt }}</p>
        </details>
        <p><b>Подготовка:</b> {{ r.preparation }}</p>
        <p v-for="check in r.checks" :key="check.index">
          <b
            >{{
              r.generation.parts[check.index].side === "negative"
                ? "Исключить: "
                : ""
            }}{{ r.generation.parts[check.index].text }}</b
          >
          · {{ execution[check.verdict] }} — {{ check.evidence }}
        </p>
        <p><b>Сравнение сцен:</b> {{ r.scene }}</p>
        <p v-for="limit in r.limitations" class="meta">{{ limit }}</p>
      </template>
      <ul v-else-if="r.evidence.length">
        <li v-for="e in r.evidence">{{ e }}</li>
      </ul>
      <details>
        <summary>Действия и оценки · {{ r.feedback.length }}</summary>
        <p class="meta">
          {{ r.agent }} · {{ r.agent_version }} · {{ r.task }} / {{ r.event }}
        </p>
        <ol>
          <li v-for="a in r.actions">{{ a }}</li>
        </ol>
        <p v-for="v in r.feedback">
          {{ roles[v.role] }} · {{ v.author }} · {{ v.created }} UTC<br />{{
            decisions[v.verdict]
          }}: {{ v.reason }}
        </p>
      </details>
      <input v-model.trim="notes[r.event]" placeholder="Основание решения" />
      <div class="row">
        <button
          v-for="(label, k) in {
            confirmed: 'Подтвердить',
            rejected: 'Отклонить',
            pending: 'Отложить',
          }"
          :disabled="pending || !notes[r.event]"
          @click="vote(r.event, k)"
        >
          {{ label }}
        </button>
      </div>
    </section>
    <div class="row" v-if="results.count > 24">
      <button :disabled="page === 1" @click="load(page - 1)">Назад</button
      >{{ page }}
      <button :disabled="24 * page >= results.count" @click="load(page + 1)">
        Далее
      </button>
    </div>
  </details>
</template>
<style scoped>
section {
  padding: 12px 0;
  border-top: 1px solid var(--line);
}
.row {
  flex-wrap: wrap;
}
button {
  border: 1px solid var(--line);
  margin: 4px 0;
}
ul,
ol {
  padding-left: 18px;
}
</style>
