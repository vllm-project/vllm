# Grafana Dashboards for vLLM Monitoring

This directory contains Grafana dashboard configurations (as JSON) designed to monitor
vLLM performance and metrics.

## Requirements

- Grafana 8.0+
- Prometheus data source configured in Grafana
- vLLM deployment with Prometheus metrics enabled

## Dashboard Descriptions

- **performance_statistics.json**: Tracks performance metrics including latency and
  throughput for your vLLM service.
- **query_statistics.json**: Tracks query performance, request volume, and key
  performance indicators for your vLLM service.
- **umbp_transfers.json** shows submitted, completed and failed objects per
  second and throughput in bytes per second. Filter by model and operation.
  Each line totals one model and operation across engines and replicas.

### UMBP transfers

Choose the Prometheus data source that scrapes the Python or Rust frontend.
Leave **Model** set to **All** if no models appear before the first transfer.
Check for `vllm:umbp_transfer_submitted_total` after the first transfer report.
If you use Ray, check the exported metric names and labels before using these
queries. The Ray adapter replaces colons with underscores and skips zero increments.

The dashboard computes rates per series before summing them so that each
counter reset is handled independently. A rate needs at least two samples.
The byte and failure totals include the first report and can drop when a
target restarts or disappears. A missing operation leaves a gap. A failed
store can still report bytes from the ranges that completed successfully.
With `MultiConnector`, all UMBP children on an engine share counters.

## Deployment Options

### Manual Import (Recommended)

The easiest way to use these dashboards is to manually import the JSON configurations
directly into your Grafana instance:

1. Navigate to your Grafana instance
2. Click the '+' icon in the sidebar
3. Select 'Import'
4. Copy and paste the JSON content from the dashboard files, or upload the JSON files
   directly

### Grafana Operator

If you're using the [Grafana Operator](https://github.com/grafana-operator/grafana-operator)
in Kubernetes, you can wrap these JSON configurations in a `GrafanaDashboard` custom
resource:

```yaml
# Note: Adjust the instanceSelector to match your Grafana instance's labels
# You can check with: kubectl get grafana -o yaml
apiVersion: grafana.integreatly.org/v1beta1
kind: GrafanaDashboard
metadata:
  name: vllm-performance-dashboard
spec:
  instanceSelector:
    matchLabels:
      dashboards: grafana  # Adjust to match your Grafana instance labels
  folder: "vLLM Monitoring"
  json: |
    # Replace this comment with the complete JSON content from
    # performance_statistics.json - The JSON should start with { and end with }
```

Then apply to your cluster:

```bash
kubectl apply -f your-dashboard.yaml -n <namespace>
```
