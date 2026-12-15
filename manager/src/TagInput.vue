<script setup lang="ts">
import { nextTick, onBeforeUnmount, ref, watch } from "vue";
import { api } from "./api";
const props = defineProps<{
  search?: boolean;
  multiline?: boolean;
  root?: number;
  readonly?: boolean;
  placeholder?: string;
}>();
const model = defineModel<string>({ required: true });
const field = ref<HTMLInputElement | HTMLTextAreaElement>();
const hints = ref<any[]>([]),
  active = ref(-1),
  style = ref({});
let seq = 0,
  timer: number | undefined;
function close() {
  seq++;
  clearTimeout(timer);
  hints.value = [];
  active.value = -1;
}
function fragment() {
  const el = field.value!,
    value = el.value,
    pos = el.selectionStart ?? value.length;
  const separator = props.search ? /\s/ : /[,\n]/;
  let start = pos,
    end = pos;
  while (start && !separator.test(value[start - 1])) start--;
  while (end < value.length && !separator.test(value[end])) end++;
  while (start < pos && value[start] === " ") start++;
  if (props.search && value[start] === "-") start++;
  return { value, start, end, q: value.slice(start, pos).trim() };
}
function suggest() {
  close();
  if (props.readonly) return;
  const { q } = fragment(),
    ticket = seq;
  if (!q) return;
  timer = window.setTimeout(async () => {
    const data = await api("library", { q, root: props.root || 0, limit: 8 });
    if (
      ticket !== seq ||
      !field.value ||
      document.activeElement !== field.value ||
      fragment().q !== q
    )
      return;
    const r = field.value.getBoundingClientRect();
    const up = window.innerHeight - r.bottom < 300 && r.top > r.height + 80;
    const width = Math.min(Math.max(320, r.width), 540, window.innerWidth - 16);
    style.value = {
      width: width + "px",
      left: Math.min(r.left, window.innerWidth - width - 8) + "px",
      [up ? "bottom" : "top"]:
        (up ? window.innerHeight - r.top + 4 : r.bottom + 4) + "px",
      maxHeight:
        Math.min(330, (up ? r.top : window.innerHeight - r.bottom) - 8) + "px",
    };
    hints.value = data.items;
  }, 100);
}
async function pick(i: number) {
  const { value, start, end, q } = fragment();
  const name = hints.value[i].name;
  const tag =
    !props.search &&
    (q.includes(" ") || (value.includes(", ") && !value.includes("_")))
      ? name.replaceAll("_", " ")
      : name;
  close();
  model.value = value.slice(0, start) + tag + value.slice(end);
  await nextTick();
  field.value?.setSelectionRange(start + tag.length, start + tag.length);
}
function key(e: KeyboardEvent) {
  if (e.key === "Escape") {
    close();
    return;
  }
  if (!hints.value.length || e.isComposing) return;
  if (e.key === "ArrowDown" || e.key === "ArrowUp") {
    e.preventDefault();
    const n = hints.value.length;
    active.value =
      (active.value +
        (e.key === "ArrowDown" ? 1 : active.value < 0 ? 0 : -1) +
        n) %
      n;
    nextTick(() =>
      document
        .querySelector(".suggestions .active")
        ?.scrollIntoView({ block: "nearest" }),
    );
  } else if (
    (e.key === "Tab" && !e.shiftKey) ||
    (e.key === "Enter" && active.value >= 0)
  ) {
    e.preventDefault();
    pick(Math.max(0, active.value));
  } else if (
    ["ArrowLeft", "ArrowRight", "Home", "End", "Enter"].includes(e.key)
  )
    close();
}
watch(() => props.readonly, close);
onBeforeUnmount(close);
</script>
<template>
  <div class="tag-input">
    <component
      :is="multiline ? 'textarea' : 'input'"
      ref="field"
      :value="model"
      :rows="multiline ? 6 : undefined"
      :placeholder="placeholder"
      :readonly="readonly"
      autocomplete="off"
      @input="
        model = $event.target.value;
        suggest();
      "
      @click="suggest"
      @keydown="key"
      @blur="close"
    />
    <Teleport to="body"
      ><div class="suggestions" v-if="hints.length" :style="style">
        <button
          type="button"
          v-for="(h, i) in hints"
          :key="h.name"
          :class="{ active: i === active }"
          @mousedown.prevent="pick(i)"
        >
          <span class="grow clip">{{ h.name }}</span><span class="meta"
            >{{ h.count ? `${h.count} кадр.` : "" }}
            {{ h.models.length ? "WD" : "" }} {{ h.id ? "Карта" : "" }}</span
          >
        </button>
      </div></Teleport
    >
  </div>
</template>
<style scoped>
.tag-input > * {
  width: 100%;
  display: block;
}
.suggestions {
  position: fixed;
  z-index: 10;
  overflow: auto;
  background: #20232e;
  border: 1px solid #625a87;
  border-radius: 10px;
  padding: 4px;
  box-shadow: 0 12px 30px #0007;
}
.suggestions button {
  width: 100%;
  text-align: left;
  border: none;
  background: transparent;
}
.suggestions button:is(:hover, .active) {
  background: #423862;
}
</style>
