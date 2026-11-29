# Deploy vLLM securely

Put vLLM behind an authenticated HTTPS gateway. Let the gateway authorize requests and limit how much work each caller can submit. Keep the HTTP backend, metrics, and worker transports on private interfaces. vLLM's built-in API key protects selected routes on the HTTP server. The gateway and network policy protect the rest of the deployment. See [API Key Authentication Limitations](../../usage/security.md#api-key-authentication-limitations).

This walkthrough uses a Linux host, the Python HTTP server, a local text-only chat model, and NGINX with mutual TLS (mTLS). An Envoy TCP listener bounds how long clients can hold connections to NGINX. The limits are starting values to test in staging. Replace the example hostnames, certificates, artifact revisions, and capacity settings with values for your deployment.

```mermaid
flowchart TB
    Client[Inference clients] -->|HTTPS with client certificates| Ingress[Envoy TCP ingress]
    Ingress -->|TLS passthrough on loopback| Gateway[NGINX gateway]
    Gateway -->|Loopback HTTP| API[vLLM HTTP server]
    Prometheus[Private Prometheus] -->|Loopback metrics| API
    API <-->|Isolated network when distributed| Workers[Workers and KV cache peers]
```

## Deployment steps

1. **Set up the network.** Keep ports `8443` (NGINX), `8000` (vLLM), and `9090` (Prometheus) on loopback for the same-host example. Apply the network policy for your topology before starting vLLM. See [Isolate the serving network](networking.md) for Linux, Docker, Kubernetes, and distributed workers.
2. **Start vLLM.** Stage approved artifacts and use the service configuration below.
3. **Configure the gateway.** Install the private NGINX listener and register client certificates. See [Configure the HTTPS gateway](gateway.md).
4. **Set request limits.** Apply the JSON policy and tune admission before publishing the deadline-enforcing ingress. Add a separate serving deadline if you need a shorter limit on queueing and generation. See [Validate and budget inference requests](request_policy.md).
5. **Verify in staging.** Check that the gateway forwards only the chat route. Run the authenticated inference probe and check the Prometheus alerts and gateway logs before admitting customer traffic. See [Monitor and respond to abuse](monitoring.md).

## Install and stage approved artifacts

Install an approved patched version in a root-owned runtime directory. This example uses the Python wheel installation with CUDA and a system-wide Python 3.12 interpreter that the service account can execute. Set your reviewed vLLM version and the path to your system's trusted uv binary. Follow the matching package instructions for other hardware. See [GPU installation](../../getting_started/installation/gpu.md).

```bash
VLLM_VERSION='<approved-vllm-version>'
uv_bin=/usr/local/bin/uv
sudo "$uv_bin" venv /opt/vllm/venv --no-managed-python --python 3.12
sudo "$uv_bin" pip install --python /opt/vllm/venv/bin/python \
  "vllm==${VLLM_VERSION}" --torch-backend=auto
/opt/vllm/venv/bin/vllm --version
```

On a trusted provisioning machine with the Hugging Face CLI, download your reviewed model snapshot by full commit ID. Transfer the staging directory through your artifact pipeline if you provision on a separate machine. Keep any download credentials in the provisioning environment. See [Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/guides/cli#hf-download).

```bash
MODEL_REPO='<organization>/<text-chat-model>'
MODEL_REVISION='<full-reviewed-commit-id>'
model_stage=$(mktemp -d)
hf download "$MODEL_REPO" --revision "$MODEL_REVISION" --local-dir "$model_stage"

# On the serving host, copy the approved snapshot to its final, read-only path.
sudo install -d -o root -g root -m 0755 /srv/models/approved-chat-model
sudo rsync -a --safe-links --chown=root:root --chmod=D755,F644 \
  --exclude '/.cache/' "$model_stage/" /srv/models/approved-chat-model/
```

Use a fresh destination for each new model release if you will retain the previous snapshot for rollback. Only stage trusted models. The service below uses `safetensors` and leaves `--trust-remote-code` disabled. If you approve a model that needs custom code, review the code as executable software and pin `--revision`, `--tokenizer-revision`, and `--code-revision` to the reviewed commits before enabling `--trust-remote-code` in that deployment. See [Model Resolution](../../configuration/model_resolution.md).

## Run vLLM with least privilege

Create a dedicated service account on the serving host. Grant that account the groups required by your GPU device permissions, if applicable. For example, if the GPU devices used by the service are group-owned by `render`, add that group with `sudo usermod -aG render vllm`.

```bash
sudo useradd --system --user-group --home-dir /var/lib/vllm \
  --shell /usr/sbin/nologin vllm
sudo -u vllm /opt/vllm/venv/bin/python --version
sudo -u vllm test -r /srv/models/approved-chat-model/config.json
```

Save the following as `/etc/systemd/system/vllm.service`. The writable state and cache directories are private to the service. The model and runtime paths are read-only to the process. See [systemd execution environment](https://www.freedesktop.org/software/systemd/man/latest/systemd.exec.html).

```systemd
[Unit]
Description=vLLM private chat server
After=network.target

[Service]
User=vllm
Group=vllm
StateDirectory=vllm
StateDirectoryMode=0700
CacheDirectory=vllm
CacheDirectoryMode=0700
UMask=0077
ProtectSystem=strict
ProtectHome=yes
NoNewPrivileges=yes
PrivateTmp=yes
Environment=XDG_CACHE_HOME=/var/cache/vllm
Environment=VLLM_CACHE_ROOT=/var/cache/vllm
Environment=VLLM_CONFIG_ROOT=/var/lib/vllm
Environment=HF_HUB_OFFLINE=1
Environment=VLLM_NO_USAGE_STATS=1
Environment=VLLM_SERVER_DEV_MODE=0
Environment=VLLM_ALLOW_RUNTIME_LORA_UPDATING=0
Environment=VLLM_DEBUG_LOG_API_SERVER_RESPONSE=0
Environment=VLLM_PLUGINS=
Environment=VLLM_MAX_N_SEQUENCES=1
ExecStart=/opt/vllm/venv/bin/vllm serve /srv/models/approved-chat-model \
    --served-model-name chat --host 127.0.0.1 --port 8000 \
    --load-format safetensors --disable-fastapi-docs --disable-uvicorn-access-log \
    --disable-prefix-caching --max-logprobs 0 \
    --max-model-len 4096 --override-generation-config '{"max_new_tokens":512}'
Restart=on-failure

[Install]
WantedBy=multi-user.target
```

| Setting | Effect in this deployment |
| --- | --- |
| `--host 127.0.0.1 --port 8000` | Allows the local gateway and approved local operators to connect. Protect worker ports separately. |
| `VLLM_MAX_N_SEQUENCES=1`, `--max-model-len 4096`, `max_new_tokens=512` | Caps sequence fan-out, total context, and requested output for the worked chat route. |
| `--max-logprobs 0` | Caps requests for alternative-token log probabilities. The gateway schema rejects log probability requests and structured-output fields. |
| `--disable-prefix-caching` | Switches off cross-request prefix reuse for the baseline. To enable reuse for callers sharing an instance, set a gateway-owned salt per tenant. See [scope cached inputs](request_policy.md#scope-cached-inputs-by-tenant). |
| `VLLM_PLUGINS=` | Starts without optional plugins. Set it to an explicit list of reviewed plugin names if your hardware or integration requires them. |
| Debug and optional capabilities | The unit leaves profiling, request and output logging, scale-out, tokenizer introspection, client-supplied templates, server-side tools, and raw embeddings disabled by omitting their enable flags. It also disables runtime LoRA updates. |

Verify and start the service. The health check becomes available after the model initializes.

```bash
sudo systemd-analyze verify /etc/systemd/system/vllm.service
sudo systemctl daemon-reload
sudo systemctl enable --now vllm
sudo systemctl status vllm --no-pager
sudo ss -lntp '( sport = :8000 )'
curl --fail --silent --show-error http://127.0.0.1:8000/health
```

For workspace and API flags, see the [vLLM CLI reference](../../cli/serve.md) and [environment variables](../../configuration/env_vars.md). For the underlying threat model, see the [security guide](../../usage/security.md).
