# Monitor and respond to a secure vLLM deployment

This example uses the [secure NGINX gateway](gateway.md) and a Python vLLM server listening at `127.0.0.1:8000` on the same Linux host. Run Prometheus, Blackbox Exporter, and Alertmanager under dedicated service accounts. Keep their HTTP listeners on loopback and restrict host access. For remote operators, use an authenticated management path.

## Scrape metrics and probe health

Save this module in `/etc/prometheus/blackbox.yml`. It checks that the private `/health` endpoint returns HTTP 200 within three seconds. Run the exporter on loopback because the probe endpoint can fetch URLs.

```yaml
modules:
  vllm_health:
    prober: http
    timeout: 3s
    http:
      valid_status_codes: [200]
      follow_redirects: false
```

Use the following in `/etc/prometheus/prometheus.yml`. Prometheus scrapes vLLM directly for metrics and asks the exporter to probe the health endpoint. Keep these routes off the client-facing gateway. See the [Prometheus scrape configuration](https://prometheus.io/docs/prometheus/latest/configuration/configuration/) and [Blackbox Exporter configuration](https://github.com/prometheus/blackbox_exporter/blob/master/CONFIGURATION.md).

```yaml
global:
  scrape_interval: 15s
  scrape_timeout: 5s
  evaluation_interval: 15s

rule_files:
  - /etc/prometheus/vllm-alerts.yml

alerting:
  alertmanagers:
    - static_configs:
        - targets: ["127.0.0.1:9093"]

scrape_configs:
  - job_name: vllm
    metrics_path: /metrics
    follow_redirects: false
    sample_limit: 20000
    label_limit: 30
    static_configs:
      - targets: ["127.0.0.1:8000"]

  - job_name: vllm-health
    metrics_path: /probe
    params:
      module: [vllm_health]
      target: ["http://127.0.0.1:8000/health"]
    static_configs:
      - targets: ["127.0.0.1:9115"]
```

The sample and label limits bound per-scrape ingestion. Check the active sample count in staging using `scrape_samples_post_metric_relabeling{job="vllm"}` and allow for the metrics added by your models and features. Prometheus reports `up=0` if a scrape exceeds a limit. Keep metric dimensions bounded by using registered route and model labels. Keep request IDs, tenant IDs, and user-supplied values in access-controlled logs instead of metric labels.

For a recent Prometheus release that supports `storage.tsdb.retention` in YAML, add the following at the top level of `prometheus.yml`. Set retention to match your policy and allocate disk space beyond the target size for temporary compaction and the write-ahead log. See [Prometheus storage](https://prometheus.io/docs/prometheus/latest/storage/).

```yaml
storage:
  tsdb:
    retention:
      time: 15d
      size: 8GB
```

## Alert on unavailable service and stalled work

Save this as `/etc/prometheus/vllm-alerts.yml`. The queue and latency thresholds are examples. Use values from representative staging traffic and your latency objective before paging on them.

```yaml
groups:
  - name: vllm
    rules:
      - alert: VllmMetricsUnavailable
        expr: up{job="vllm"} == 0 or absent(up{job="vllm"})
        for: 1m
        labels:
          severity: warning
        annotations:
          summary: vLLM metrics have been unavailable for one minute

      - alert: VllmHealthProbeFailed
        expr: |
          probe_success{job="vllm-health"} == 0
          or up{job="vllm-health"} == 0
          or absent(up{job="vllm-health"})
        for: 1m
        labels:
          severity: critical
        annotations:
          summary: Check vLLM liveness and the local health exporter

      - alert: VllmQueueSaturated
        expr: |
          sum(vllm:num_requests_waiting{job="vllm"}) >= 2
          and
          histogram_quantile(0.95, sum by (le) (
            rate(vllm:request_queue_time_seconds_bucket{job="vllm"}[5m])
          )) > 1
        for: 5m
        labels:
          severity: warning
        annotations:
          summary: At least two requests are waiting and p95 queue time exceeds one second

      - alert: VllmQueueStalled
        expr: |
          sum by (instance) (vllm:num_requests_waiting{job="vllm"}) > 0
          and on (instance)
          sum by (instance) (
            increase(vllm:request_success_total{job="vllm",finished_reason=~"stop|length"}[2m])
          ) == 0
        for: 1m
        labels:
          severity: warning
        annotations:
          summary: Requests are waiting without successful completions on {{ $labels.instance }}

      - alert: VllmKvCachePressure
        expr: |
          max(vllm:kv_cache_usage_perc{job="vllm"}) > 0.90
          and sum(vllm:num_requests_waiting{job="vllm"}) > 0
        for: 5m
        labels:
          severity: warning
        annotations:
          summary: KV cache exceeds 90 percent and requests are waiting
```

Queue-time histograms get new observations when requests finish. The stall alert
also covers a backend with waiting requests and no successful completions. Set
the completion window above the time a normal request can spend waiting and
generating in your deployment.

Check the serving impact with a p95 time-to-first-token query during normal chat traffic. Histogram queries need traffic in the selected window. Compare sustained changes with the gateway's quota decisions and host memory, GPU memory, and worker restarts before changing capacity. On a systemd host use `free -h`, `journalctl -k --since "-15 minutes"`, and `systemctl show vllm.service -p NRestarts`. For NVIDIA GPUs, use `nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv`. See [Production Metrics](../../usage/metrics.md).

```promql
histogram_quantile(0.95, sum by (le) (
  rate(vllm:time_to_first_token_seconds_bucket{job="vllm"}[5m])
))
```

If you already scrape Node Exporter and NVIDIA DCGM Exporter, query `100 * node_memory_MemAvailable_bytes / node_memory_MemTotal_bytes` for available host memory as a percentage, and `100 * DCGM_FI_DEV_FB_USED_BYTES / DCGM_FI_DEV_FB_CAPACITY_BYTES` for the percentage of each GPU's framebuffer memory in use. Check your exporter's configured fields and units before using either result in an alert. See the [Node Exporter memory collector](https://github.com/prometheus/node_exporter/blob/master/collector/meminfo_linux.go) and [DCGM Exporter metric definitions](https://github.com/NVIDIA/dcgm-exporter/blob/main/etc/default-counters.csv).

### Route and check alerts

Save this as `/etc/alertmanager/alertmanager.yml`. Configure `/etc/alertmanager/oncall-webhook-url` with your incident system's HTTPS webhook URL and grant read access only to the Alertmanager service account and administrators. If the webhook uses separate credentials, configure Alertmanager's HTTP client with a protected credentials file. See [Alertmanager configuration](https://prometheus.io/docs/alerting/latest/configuration/).

```yaml
route:
  receiver: oncall
  group_by: [alertname, instance]
  group_wait: 30s
  group_interval: 5m
  repeat_interval: 4h
receivers:
  - name: oncall
    webhook_configs:
      - url_file: /etc/alertmanager/oncall-webhook-url
        send_resolved: true
```

Validate the files before deployment. The commands after the checks show the arguments to put in the respective service definitions. Run each service separately. Create the storage directories under `/var/lib` owned by their corresponding service accounts.

```bash
promtool check rules /etc/prometheus/vllm-alerts.yml
promtool check config /etc/prometheus/prometheus.yml
amtool check-config /etc/alertmanager/alertmanager.yml
blackbox_exporter --config.check --config.file=/etc/prometheus/blackbox.yml

blackbox_exporter --config.file=/etc/prometheus/blackbox.yml \
  --web.listen-address=127.0.0.1:9115
alertmanager --config.file=/etc/alertmanager/alertmanager.yml \
  --web.listen-address=127.0.0.1:9093 --cluster.listen-address= \
  --storage.path=/var/lib/alertmanager
prometheus --config.file=/etc/prometheus/prometheus.yml \
  --web.listen-address=127.0.0.1:9090 --storage.tsdb.path=/var/lib/prometheus \
  --query.timeout=30s --query.max-concurrency=8
```

After a scrape interval, expect both queries to return a value of `1`. Check loaded rules and Alertmanager readiness. On staging, stop the backend during an approved test window and confirm a firing notification reaches the configured receiver. Start the backend and confirm recovery and the resolved notification. Use an independent monitor for host failures because this collector shares the serving host. See [Prometheus alerting rules](https://prometheus.io/docs/prometheus/latest/configuration/alerting_rules/).

```bash
promtool query instant http://127.0.0.1:9090 'up{job="vllm"}'
promtool query instant http://127.0.0.1:9090 'probe_success{job="vllm-health"}'
curl -fsS http://127.0.0.1:9090/api/v1/rules | jq -r '.data.groups[].rules[].name'
curl -fsS http://127.0.0.1:9093/-/ready
```

### Probe authenticated inference through the gateway

Run this check from an independent monitoring host using the same HTTPS
hostname as clients. Enroll a dedicated monitoring certificate and tenant,
protect the private key, and keep the probe within that tenant's rate budget.
Run checks no more often than needed to detect an outage because each one
schedules inference. Have your monitor alert on consecutive failures and
record the outcome without retaining response bodies.

```bash
probe_response=$(
  curl --fail --silent --show-error --max-time 10 \
    --cacert gateway-ca.pem --cert monitor.pem --key monitor-key.pem \
    --header 'Content-Type: application/json' \
    --data '{"model":"chat","messages":[{"role":"user","content":"Say hello."}],"max_completion_tokens":4}' \
    https://inference.example.com/v1/chat/completions
) && jq -e 'any(.choices[]?; .finish_reason == "stop" or .finish_reason == "length")' \
  >/dev/null <<<"$probe_response"
```

Test that the monitor receives a success with the enrolled certificate and a
failure when the gateway is unavailable or the certificate is no longer enrolled.

## Inspect and retain gateway logs

Read the most recent entries from the NGINX JSON access log. Use `limit_req_status="REJECTED"` to identify tenant rate decisions and `limit_conn_status="REJECTED"` to identify concurrency limits. Compare `status` with `upstream_status`. The zone name in the restricted error log distinguishes the tenant concurrency limit (`vllm_active_per_tenant`) from the pool limit (`vllm_pool`). TLS failures that occur before NGINX can process an HTTP request may appear only in the error log.

```bash
sudo tail -n 1000 /var/log/nginx/vllm_access.log |
  jq -s 'group_by([.route, .status]) |
    map({route: .[0].route, status: .[0].status, count: length})'

sudo tail -n 1000 /var/log/nginx/vllm_access.log |
  jq -r 'select(.status == "403" or .status == "413" or
                .status == "429" or .status == "503") |
    [.time, .request_id, .tenant, .status, .upstream_status,
     .limit_req_status, .limit_conn_status, .request_time] | @tsv'
```

Keep the gateway access log format from the gateway example. It records a fixed route label without headers, bodies, or query strings. Leave `--enable-log-requests` and `--enable-log-outputs` off and use `--disable-uvicorn-access-log` so routine request records come from the gateway. Restrict the separate NGINX error log because it can include a request line. Check logs and any exported traces in staging by sending an ordinary request with a unique, harmless prompt marker. Confirm the request ID appears in the access log and search for the marker in all telemetry destinations.

Use a prompt such as `vllm-staging-log-check-56e014` in the gateway smoke request. In a deployment where vLLM logs to journald, these searches should return no matching lines. If you find the marker, identify the component logging it and remove body logging or redact the affected fields before accepting traffic.

```bash
sudo grep -F 'vllm-staging-log-check-56e014' /var/log/nginx/vllm_*.log
sudo journalctl -u vllm.service --since '-10 minutes' |
  grep -F 'vllm-staging-log-check-56e014'
```

Rotate the two NGINX files using a single matching logrotate rule. If the distribution's rule already matches `/var/log/nginx/*.log`, narrow that rule before adding this one. The following example uses a `vllm-log-readers` group for approved operators. Create that group and apply the same `root:vllm-log-readers` ownership and `0640` permissions to existing files.

```text
/var/log/nginx/vllm_access.log /var/log/nginx/vllm_error.log {
    daily
    maxsize 100M
    rotate 14
    maxage 14
    missingok
    notifempty
    compress
    delaycompress
    create 0640 root vllm-log-readers
    sharedscripts
    postrotate
        /usr/sbin/nginx -s reopen
    endscript
}
```

Check the rule with `sudo logrotate -d /etc/logrotate.conf` and verify the owners and permissions after rotation with `ls -l /var/log/nginx/vllm_*.log*`. The `maxsize` threshold is evaluated when logrotate runs. Check disk headroom with `df -h /var/log/nginx` and increase the rotation frequency if bursts can fill the filesystem between checks. Apply equivalent access and retention rules to any exported logs and traces. See the [NGINX log rotation instructions](https://nginx.org/en/docs/control.html#logs).

If the host uses persistent journald storage for vLLM, use a host-wide drop-in such as `/etc/systemd/journald.conf.d/60-retention.conf` to limit both storage and age. Coordinate these settings with the host administrator because they affect other services. Apply the file with `sudo systemctl restart systemd-journald` and check usage with `sudo journalctl --disk-usage`. See the [systemd journal retention settings](https://www.freedesktop.org/software/systemd/man/latest/journald.conf.html).

```ini
[Journal]
SystemMaxUse=1G
MaxRetentionSec=14day
```

## Verify streaming and cancellation

From the serving host, record the running and waiting requests shown below. Use an idle staging deployment so both start at zero. Query the backend directly for this check because a short request can finish between Prometheus scrapes.

```bash
curl -fsS --max-time 5 http://127.0.0.1:8000/metrics |
  awk '/^vllm:num_requests_(running|waiting)(\{| )/ {print}'
```

Send an ordinary streaming chat request through the public ingress from a staging client. Replace the example hostname and credential paths with the ones from your gateway setup. First use a timeout large enough to observe several server-sent events and a completed response. Then set `--max-time` so curl reports exit code `28` after some events and before generation finishes. Adjust the timeout for your staging model's speed. Use the [gateway smoke request](gateway.md#verify-in-staging) for comparison.

```bash
curl --no-buffer --include --fail-with-body --max-time 2 \
  --cacert gateway-ca.pem --cert client.pem --key client-key.pem \
  --header 'Content-Type: application/json' \
  --data '{"model":"chat","messages":[{"role":"user","content":"List twenty names for a fictional town and give each a one-sentence description."}],"max_completion_tokens":256,"stream":true}' \
  https://inference.example.com/v1/chat/completions
```

After the disconnect, rerun the metrics command and confirm the running and waiting gauges return to the baseline. Send a fresh small request and confirm it succeeds. If testing an enforced gateway deadline, set curl's `--max-time` above that deadline so the gateway terminates the request first. Repeat the [log privacy check](#inspect-and-retain-gateway-logs) with the harmless test marker if you add a streaming proxy or trace exporter.

## Respond to incidents and apply updates

### Revoke a client certificate

Remove its serial entry from the gateway's tenant map in `/etc/nginx/conf.d/vllm.conf`. Retrieve the serial from the certificate, never from its private key. Validate and reload NGINX.

```bash
openssl x509 -in revoked-client.crt -noout -serial
sudo nginx -t && sudo nginx -s reload
```

From a fresh client connection, repeat the gateway smoke check with the revoked credential and expect a denial. Repeat with an active credential and confirm chat still works. For revocation across gateways, have the issuing CA publish an updated certificate revocation list (CRL) and deploy its PEM file to every gateway that trusts the CA. Add `ssl_crl /etc/nginx/tls/client-ca.crl.pem;` to each gateway's server block. Check the issuer and validity with `openssl crl -in /etc/nginx/tls/client-ca.crl.pem -noout -issuer -lastupdate -nextupdate`, validate and reload, and retest both credentials. A graceful reload lets existing requests finish. For immediate termination, use your deployment's connection termination controls and account for interruption to active clients. See the [NGINX client certificate settings](https://nginx.org/en/docs/http/ngx_http_ssl_module.html#ssl_crl) and [reload behavior](https://nginx.org/en/docs/control.html#reconfiguration).

### Throttle a tenant

To lower the rate only for one tenant, add this map and rate-limit zone at HTTP scope in `/etc/nginx/conf.d/vllm.conf`. Replace `tenant-a` with the registered label from the access log. The empty value leaves other tenants outside this additional limit.

```nginx
map $vllm_tenant $vllm_tenant_reduced {
    default "";
    tenant-a $vllm_tenant;
}
limit_req_zone $vllm_tenant_reduced zone=vllm_reduced:1m rate=6r/m;
```

Add this rule next to the existing tenant `limit_req` directive in the exact chat location. Run `sudo nginx -t && sudo nginx -s reload`. Repeat the smoke check twice within ten seconds with credentials for the affected tenant and verify the second request receives `429`. Repeat with a tenant within the original quota and verify it can still use chat. Check the access log for both decisions. Remove the temporary zone and rule and reload when the incident is resolved. See the [NGINX rate-limit directives](https://nginx.org/en/docs/http/ngx_http_limit_req_module.html).

```nginx
limit_req zone=vllm_reduced;
```

### Drain, upgrade, and verify

1. Check whether the deployment is affected by published security advisories. Record the running vLLM version, approved image digest or package version, model snapshot, and gateway configuration. Install the fixed version into a separate environment or stage the pinned image and validate it before switching. See [vLLM security advisories](https://github.com/vllm-project/vllm/security/advisories).
2. For maintenance on a single backend, add `return 503;` to the chat location after the authorization checks, then validate and reload the gateway. Verify new authenticated requests get `503`. Allow existing streams to finish and check that the old gateway workers have exited and the two gauges below are both zero before stopping vLLM. In a replicated deployment, remove only the affected backend from routing and apply these checks to that replica.
3. Switch the service to the staged build. For the systemd example, update `ExecStart` to use the staged release's `vllm` executable and keep the approved launch flags. Run `sudo systemctl daemon-reload && sudo systemctl restart vllm.service`. From the host, verify `/health`, generation readiness, and the installed version. A readiness check can run the model, so use it during deployment or at a controlled interval. If your version lacks `/health_generate`, send a small authorized chat request on the staged deployment to check generation. See [Run vLLM with least privilege](README.md#run-vllm-with-least-privilege) and [Generation readiness check](../../serving/online_serving/README.md#generation-readiness-check).
4. Remove the maintenance response and reload the gateway. Repeat the authorized request, streaming and cancellation checks, quota rejections, and route denial checks in the secure deployment checklist. Monitor for errors and queue growth. If the new build fails, drain again and restore a previously verified build and configuration that are safe for the deployment. If the available rollback is affected by the advisory, leave the replica out of service until you have a safe replacement.

```bash
# Wait for old NGINX workers and check both active and queued requests.
pgrep -af 'nginx: worker process is shutting down'
curl -fsS http://127.0.0.1:8000/metrics |
  awk '/^vllm:num_requests_(running|waiting)(\{| )/ {print}'

# Run on the host after starting the updated replica.
curl -fsS --max-time 5 http://127.0.0.1:8000/health
curl -fsS --max-time 25 'http://127.0.0.1:8000/health_generate?timeout_s=20'
curl -fsS --max-time 5 http://127.0.0.1:8000/version | jq -r '.version'
```

Report suspected vLLM vulnerabilities through the [private reporting process](../../usage/security.md#reporting-security-vulnerabilities).
