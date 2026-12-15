import { ref } from "vue";
export const error = ref("");
export async function api(
  endpoint: string,
  params: Record<string, unknown> = {},
  post = false,
  body?: unknown,
) {
  const query = new URLSearchParams();
  for (const [k, v] of Object.entries(params)) query.set(k, String(v));
  const response = await fetch("/api/" + endpoint + "?" + query, {
    method: post ? "POST" : "GET",
    headers: body ? { "Content-Type": "application/json" } : {},
    body: JSON.stringify(body),
  });
  if (!response.ok) {
    error.value = String(
      (await response.json().catch(() => ({}))).detail || response.status,
    );
    throw Error(error.value);
  }
  return response.json();
}
