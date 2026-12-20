# 3.1.2 — проверка аренды на имитаторе под Windows

Пункт 3.1.2 закрыт по итогам независимого ревью всех исправлений и прогонов,
которые выполнил ведущий агент на Windows. Результаты относятся только к имитатору. Запуска
на реальной GPU не было. Для допуска в production нужна отдельная приёмка
на реальной площадке.

Для аренды с Python и Docker проверены согласие, ставка, смета, обязательный
guard, общий бюджет, простой, резерв и независимый сторож Stop. При успехе,
отмене, обрыве и ошибке экспорта проверены Stop, состояние машины и биллинг.

## Результаты прогонов

- **219/219 за 78.015 с**, минимум доступной памяти — **1370 МиБ**:
  `audit.test_pod_stop_deadline`, `audit.test_remote_rental`,
  `audit.test_pod_stop_recovery`, `audit.test_pod_rental_matrix`,
  `audit.test_pod_deploy_tenant`, `audit.test_pod_cli_exclusion`,
  `audit.test_pod_session`.
- Отдельно **31/31**: `audit.test_pod_tenant_metered`, `audit.test_pod_tenant_ssh`.
- Отдельно **10/10**: `audit.test_pod_restart_budget`.

См. [управление сессией](../pod-session.md), [срок остановки](../pod-stop-deadline.md),
[восстановление после сбоя Stop](../pod-stop-recovery.md) и
[бюджет повторного запуска](../pod-restart-budget.md).
