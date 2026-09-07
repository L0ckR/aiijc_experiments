# Причина 404 single19-ui: устаревший локальный runtime proxy token

**Для текущего инцидента VM не потеряна.** Один успешный запрос assignments вернул тот же endpoint и URL, но другой runtime proxy token. При его использовании исключительно в памяти Contents вернул200 и прежние файлы обучения. Локальные credentials/state и установленный SDK не изменялись.

## Проверенные факты

- `colab_cli/client.py:ListedAssignment` возвращает endpoint, accelerator, variant, machineShape и runtimeProxyInfo (URL/token/TTL). Server creation time / instance generation в используемой schema отсутствуют.
- `colab_cli/common.py:State.sync_sessions` сверяет только endpoint membership и удаляет отсутствующие handles. Он **не обновляет** сохранённые `SessionState.url/token` из fresh assignments. Повторный `colab sessions` поэтому сам по себе не восстанавливает Contents доступ.
- `colab status` BUSY/IDLE берётся из локального `SessionState.running`, не из GPU/worker liveness.
- История single19-ui: created15:33:51UTC, keep_alive_started15:33:52UTC. Сохранённый failing snapshot16:35:56UTC — спустя приблизительно час. Fresh assignment16:38:47UTC: same endpoint, same URL, token unequal, TTL3600s; Contents job_status/job.log200. Часовое истечение согласуется с фактами; JWT/credentials не декодировались и не печатались.
- В fresh monitor16:42:08UTC: log заканчивается epoch1 step5961/5961, loss0.27553, trainseconds2155.2; last_modified16:32:57UTC. history/complete ещё404. Это совместимо с молчащей validation-стадией, но не доказывает текущее движение worker.
- Этот вывод относится к single19-ui. Он не отменяет прежние отдельные случаи, где успешный серверный список уже не содержал исходных assignments.

## Безопасные критерии состояния

1. **Job complete:** собственный complete marker с exit0/complete=true и ожидаемые согласованные OOF/history/checkpoint artifacts. Наличие assignment или локального PID-файла этого не заменяет.
2. **Job failed:** явный failure/exitcode своего runner. Среда при этом может оставаться живой.
3. **Исходный assignment исчез:** original endpoint отсутствует в успешно полученном свежем assignments response. Для решения, которое бросает результаты/создаёт новую среду, предпочтительно подтвердить вторым ограниченным запросом через30–60с. Ошибку auth/network нельзя превращать в пустой успешный список.
4. **Assignment listed, Contents404:** сначала использовать fresh runtimeProxyInfo в памяти. Даже повторные404 со старым локальным token и для `/content` не доказывают VM loss. Если и fresh proxy не даёт доступа, состояние — assignment listed/runtime inaccessible, а не доказанный terminal.
5. **Fresh Contents200:** доступ к runtime filesystem подтверждён; одни неизменные файлы всё ещё не доказывают liveness конкретного training process. Без новых kernel-команд нельзя подменять этот предел знания догадкой.

## Реализация

`scripts/single19_colab_fresh_proxy.py`: `resolve_fresh_proxy(session_name)` делает один assignments GET с timeout(5,15), возвращает закрытый proxy object и безопасные diagnostics. Нет assign/unassign, kernel calls, state/prune/save, SDK patches, записи URL/token. SDK debug logging, которое включает response body с tokens, временно подавляется и восстанавливается. Исключения выдаются только фиксированными кодами. Proxy repr скрыт и обычная JSON serialization отвергается.

`scripts/single19_colab_contents_monitor.py` получил опциональный `--fresh-proxy`. Прежний режим сохранён. OOFcollector передан metric_audit для использования того же resolver; независимые процессы не должны переписывать sessions.json ради мониторинга.

5 offline tests PASS: fresh endpoint selection/timeout, отсутствие секрета в stdout/logs/JSON diagnostics/repr, подавление raw exceptions и различение successful-absence от request failure. Лог: `reports/single19_colab_fresh_proxy_tests.log`.

Артефакты: `single19_colab_fresh_assignment_probe.json`, `single19_colab_ui_fresh_snapshot.json`. Новая VM не выделялась; kernel exec, restart/stop и изменения обучения не выполнялись.

## Дополнительная проверка kernel metadata

GET `/api/kernels` со fresh proxy в16:46:51UTC вернул200: один python3 kernel, `execution_state=busy`, `connections=0`, `last_activity=16:32:57.390UTC`. Kernel существует и держит busy cell, но API не показывает liveness дочернего training процесса. Нельзя различить молчащую validation и зависший subprocess только по этим полям. IDs/tokens не записывались; kernel execution/connect не выполнялись. Артефакт: `single19_colab_ui_kernel_state.json`.

Helper дополнительно обходит lazy CLI auth getter, который способен записать обновлённый OAuth token.json или открыть flow. Если клиент ещё не инициализирован, создаётся AuthorizedSession стандартным read-only loader уже имеющегося OAuth-файла; refresh выполняется исключительно в памяти, auth timeout15с. Никакого пути consent/save нет. Пятый тест запрещает обращение к CLI getter и проверяет этот выбор. API helper для collector не изменился.
