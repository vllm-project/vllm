# Kthena

[**Kthena**](https://github.com/volcano-sh/kthena) is a Kubernetes-native LLM inference platform that transforms how organizations deploy and manage Large Language Models in production. Built with declarative model lifecycle management and intelligent request routing, it provides high performance and enterprise-grade scalability for LLM inference workloads.

Kthena manages inference workloads through `ModelServing` and provides model-aware request routing through `ModelServer` and `ModelRoute`.

This guide shows how to deploy a **multi-node vLLM** service on Kubernetes using `ModelServing` and expose it through a Kubernetes Service.

We’ll:

- Install the required components (Kthena + Volcano).
- Deploy a multi-node vLLM model via Kthena’s `ModelServing` CR.
- Validate the deployment.

---

## 1. Prerequisites

You need:

- A Kubernetes cluster with **GPU nodes**.
- `kubectl` access with cluster-admin or equivalent permissions.
- **Volcano 1.14 or later** for the role-level gang scheduling used in this example.
- **Kthena** installed with the `ModelServing` CRD available.
- A valid **Hugging Face token** if loading models from Hugging Face Hub.

### 1.1 Install Volcano

```bash
helm repo add volcano-sh https://volcano-sh.github.io/helm-charts
helm repo update
helm install volcano volcano-sh/volcano -n volcano-system --create-namespace
```

Volcano provides the gang scheduling used in this example. It is optional for Kthena deployments that do not use Volcano scheduling.

### 1.2 Install Kthena

```bash
helm install kthena oci://ghcr.io/volcano-sh/charts/kthena --version v1.0.0 --namespace kthena-system --create-namespace
```

- The `kthena-system` namespace is created.
- Kthena controllers and CRDs, including `ModelServing`, are installed.

Validate:

```bash
kubectl get pods -n kthena-system
kubectl get crd modelservings.workload.serving.volcano.sh
```

You should see:

```text
modelservings.workload.serving.volcano.sh   ...
```

---

## 2. The Multi-Node vLLM `ModelServing` Example

Kthena provides an example manifest to deploy a **multi-node vLLM cluster running Llama**. Each role replica contains an entry pod and its worker pods.

A simplified version of the example (`llama-multinode`) looks like:

- `spec.replicas: 1` – one `ServingGroup` (one logical model deployment).
- `roles`:
    - `entryTemplate` – defines **leader** pods that run:
        - vLLM’s **multi-node cluster bootstrap script**.
        - vLLM **OpenAI-compatible API server**.
    - `workerTemplate` – defines **worker** pods to join the leader’s Ray cluster (Ray backend) or to join same distributed process group (multiprocessing backend).

Key points from the example YAML:

Image: `vllm/vllm-openai:latest` (matches upstream vLLM images).
Commands:

??? code "Yaml"
    === "Multiprocessing (default)"
        Leader:

        ```yaml
        command:
          - sh
          - -c
          - >
            vllm serve meta-llama/Llama-3.1-405B-Instruct
              --tensor-parallel-size 8
              --pipeline-parallel-size 2
              --nnodes=2
              --node-rank=0
              --master-addr=$(ENTRY_ADDRESS)
              --port 8080
        ```

        Worker:

        ```yaml
        command:
          - sh
          - -c
          - >
            vllm serve meta-llama/Llama-3.1-405B-Instruct
              --tensor-parallel-size 8
              --pipeline-parallel-size 2
              --nnodes=2
              --node-rank=1
              --master-addr=$(ENTRY_ADDRESS)
              --headless
        ```

    === "Ray"
        Leader:

        ```yaml
        command:
          - sh
          - -c
          - >
            bash /vllm-workspace/examples/ray_serving/multi-node-serving.sh
            leader --ray_cluster_size=2;
            vllm serve meta-llama/Llama-3.1-405B-Instruct --port 8080 --tensor-parallel-size 8
            --pipeline-parallel-size 2 --distributed-executor-backend ray
        ```

        Worker:

        ```yaml
        command:
          - sh
          - -c
          - >
            bash /vllm-workspace/examples/ray_serving/multi-node-serving.sh
            worker --ray_address=$(ENTRY_ADDRESS)
        ```

---

## 3. Deploying Multi-Node llama vLLM via Kthena

### 3.1 Prepare the Manifest

**Recommended**: use a Secret instead of a raw env var:

```bash
kubectl create secret generic hf-token \
  -n default \
  --from-literal=HUGGING_FACE_HUB_TOKEN='<your-token>'
```

### 3.2 Apply the `ModelServing`

Save one of the following manifests to `modelserving.yaml`:

??? code "modelserving.yaml"
    === "Multiprocessing (default)"
        ```yaml
        apiVersion: workload.serving.volcano.sh/v1alpha1
        kind: ModelServing
        metadata:
          name: llama-multinode
          namespace: default
        spec:
          schedulerName: volcano
          replicas: 1  # group replicas
          template:
            restartGracePeriodSeconds: 60
            gangPolicy:
              minRoleReplicas:
                llama-405b: 1
            roles:
              - name: llama-405b
                replicas: 2
                entryTemplate:
                  spec:
                    containers:
                      - name: leader
                        image: vllm/vllm-openai:latest
                        env:
                          - name: HUGGING_FACE_HUB_TOKEN
                            valueFrom:
                              secretKeyRef:
                                name: hf-token
                                key: HUGGING_FACE_HUB_TOKEN
                        command:
                          - sh
                          - -c
                          - "vllm serve meta-llama/Llama-3.1-405B-Instruct --tensor-parallel-size 8 --pipeline-parallel-size 2 --nnodes 2 --node-rank 0 --master-addr $(ENTRY_ADDRESS) --distributed-executor-backend mp --port 8080"
                        resources:
                          limits:
                            nvidia.com/gpu: "8"
                            memory: 1124Gi
                            ephemeral-storage: 800Gi
                          requests:
                            ephemeral-storage: 800Gi
                            cpu: 125
                        ports:
                          - containerPort: 8080
                        # A TCP probe only proves the socket is listening.
                        # Probe vLLM's /health endpoint instead, and give
                        # the 405B weights time to load via a startup
                        # probe so readiness failures during load are not
                        # treated as a serving failure.
                        startupProbe:
                          httpGet:
                            path: /health
                            port: 8080
                          periodSeconds: 10
                          failureThreshold: 180  # up to ~30 minutes to load
                        readinessProbe:
                          httpGet:
                            path: /health
                            port: 8080
                          periodSeconds: 10
                        volumeMounts:
                          - mountPath: /dev/shm
                            name: dshm
                    volumes:
                    - name: dshm
                      emptyDir:
                        medium: Memory
                        sizeLimit: 15Gi
                workerReplicas: 1
                workerTemplate:
                  spec:
                    containers:
                      - name: worker
                        image: vllm/vllm-openai:latest
                        command:
                          - sh
                          - -c
                          - "vllm serve meta-llama/Llama-3.1-405B-Instruct --tensor-parallel-size 8 --pipeline-parallel-size 2 --nnodes 2 --node-rank 1 --master-addr $(ENTRY_ADDRESS) --distributed-executor-backend mp --headless"
                        resources:
                          limits:
                            nvidia.com/gpu: "8"
                            memory: 1124Gi
                            ephemeral-storage: 800Gi
                          requests:
                            ephemeral-storage: 800Gi
                            cpu: 125
                        env:
                          - name: HUGGING_FACE_HUB_TOKEN
                            valueFrom:
                              secretKeyRef:
                                name: hf-token
                                key: HUGGING_FACE_HUB_TOKEN
                        volumeMounts:
                          - mountPath: /dev/shm
                            name: dshm
                    volumes:
                    - name: dshm
                      emptyDir:
                        medium: Memory
                        sizeLimit: 15Gi
        ```

    === "Ray"
        ```yaml
        apiVersion: workload.serving.volcano.sh/v1alpha1
        kind: ModelServing
        metadata:
          name: llama-multinode
          namespace: default
        spec:
          schedulerName: volcano
          replicas: 1  # group replicas
          template:
            restartGracePeriodSeconds: 60
            gangPolicy:
              minRoleReplicas:
                llama-405b: 1
            roles:
              - name: llama-405b
                replicas: 2
                entryTemplate:
                  spec:
                    containers:
                      - name: leader
                        image: vllm/vllm-openai:latest
                        env:
                          - name: HUGGING_FACE_HUB_TOKEN
                            valueFrom:
                              secretKeyRef:
                                name: hf-token
                                key: HUGGING_FACE_HUB_TOKEN
                        command:
                          - sh
                          - -c
                          - "bash /vllm-workspace/examples/ray_serving/multi-node-serving.sh leader --ray_cluster_size=2;
                            vllm serve meta-llama/Llama-3.1-405B-Instruct --port 8080 --tensor-parallel-size 8 --pipeline-parallel-size 2 --distributed-executor-backend ray"
                        resources:
                          limits:
                            nvidia.com/gpu: "8"
                            memory: 1124Gi
                            ephemeral-storage: 800Gi
                          requests:
                            ephemeral-storage: 800Gi
                            cpu: 125
                        ports:
                          - containerPort: 8080
                        # A TCP probe only proves the socket is listening.
                        # Probe vLLM's /health endpoint instead, and give
                        # the 405B weights time to load via a startup
                        # probe so readiness failures during load are not
                        # treated as a serving failure.
                        startupProbe:
                          httpGet:
                            path: /health
                            port: 8080
                          periodSeconds: 10
                          failureThreshold: 180  # up to ~30 minutes to load
                        readinessProbe:
                          httpGet:
                            path: /health
                            port: 8080
                          periodSeconds: 10
                        volumeMounts:
                          - mountPath: /dev/shm
                            name: dshm
                    volumes:
                    - name: dshm
                      emptyDir:
                        medium: Memory
                        sizeLimit: 15Gi
                workerReplicas: 1
                workerTemplate:
                  spec:
                    containers:
                      - name: worker
                        image: vllm/vllm-openai:latest
                        command:
                          - sh
                          - -c
                          - "bash /vllm-workspace/examples/ray_serving/multi-node-serving.sh worker --ray_address=$(ENTRY_ADDRESS)"
                        resources:
                          limits:
                            nvidia.com/gpu: "8"
                            memory: 1124Gi
                            ephemeral-storage: 800Gi
                          requests:
                            ephemeral-storage: 800Gi
                            cpu: 125
                        env:
                          - name: HUGGING_FACE_HUB_TOKEN
                            valueFrom:
                              secretKeyRef:
                                name: hf-token
                                key: HUGGING_FACE_HUB_TOKEN
                        volumeMounts:
                          - mountPath: /dev/shm
                            name: dshm
                    volumes:
                    - name: dshm
                      emptyDir:
                        medium: Memory
                        sizeLimit: 15Gi
        ```

```bash
kubectl apply -f modelserving.yaml
```

Kthena will:

- Create a `ModelServing` object.
- Derive a `PodGroup` for Volcano gang scheduling.
- Create the leader and worker pods for each `ServingGroup` and `Role`.

---

## 4. Verifying the Deployment

### 4.1 Check ModelServing Status

Use the snippet from the Kthena docs:

```bash
kubectl get modelserving -oyaml | grep status -A 10
```

You should see something like:

```yaml
status:
  availableReplicas: 1
  conditions:
    - type: Available
      status: "True"
      reason: AllGroupsReady
      message: All Serving groups are ready
    - type: Progressing
      status: "False"
      ...
  replicas: 1
  updatedReplicas: 1
```

### 4.2 Check Pods

List pods for your deployment:

```bash
kubectl get pod -owide -l modelserving.volcano.sh/name=llama-multinode
```

Example output (from docs):

```text
NAMESPACE   NAME                                   READY   STATUS    RESTARTS   AGE   IP            NODE           ...
default     llama-multinode-0-llama-405b-0-0    1/1     Running   0          15m   10.244.0.56   192.168.5.12   ...
default     llama-multinode-0-llama-405b-0-1    1/1     Running   0          15m   10.244.0.58   192.168.5.43   ...
default     llama-multinode-0-llama-405b-1-0    1/1     Running   0          15m   10.244.0.57   192.168.5.58   ...
default     llama-multinode-0-llama-405b-1-1    1/1     Running   0          15m   10.244.0.53   192.168.5.36   ...
```

Pod name pattern:

- `llama-multinode-<group-idx>-<role-name>-<replica-idx>-<ordinal>`.

The first index identifies the `ServingGroup`, followed by the role name (`llama-405b`), role replica index, and pod index.

---

## 5. Accessing the vLLM OpenAI-Compatible API

Save the following Service as `service.yaml` to expose the entry pods:

```yaml
apiVersion: v1
kind: Service
metadata:
  name: llama-multinode-openai
  namespace: default
spec:
  selector:
    modelserving.volcano.sh/name: llama-multinode
    modelserving.volcano.sh/entry: "true"
  ports:
    - name: http
      port: 80
      targetPort: 8080
  type: ClusterIP
```

Apply the Service, then port-forward from your local machine:

```bash
kubectl apply -f service.yaml
kubectl port-forward svc/llama-multinode-openai 30080:80 -n default
```

Then:

- List models:

  ```bash
  curl -s http://localhost:30080/v1/models
  ```

- Send a completion request (mirroring vLLM production stack docs):

  ```bash
  curl -X POST http://localhost:30080/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
      "model": "meta-llama/Llama-3.1-405B-Instruct",
      "prompt": "Once upon a time,",
      "max_tokens": 10
    }'
  ```

You should see an OpenAI-style response from vLLM.

---

## 6. Model-Aware Routing with `ModelServer` and `ModelRoute`

The Service in the previous section is a plain Kubernetes Service: it
spreads connections across the entry pods without looking at the request.
It does not know which model a request names, which pod already holds a
matching prefix/KV cache, or how loaded each pod is. That is what the
Kthena Router adds. Two custom resources configure it:

- `ModelServer` declares the backend: which pods serve the model (selected
  by label), on which port, and with which inference engine.
- `ModelRoute` declares the routing rule: requests whose `model` field
  matches `spec.modelName` are forwarded to the named `ModelServer`(s).
  Rules are evaluated in order, targets can carry weights for canary or
  A/B splits, and a request that matches no rule returns HTTP 404.

The example below fronts the `llama-multinode` deployment from this guide.
It reuses the same entry-pod labels as the Service selector in section 5,
so only leader pods (which run the OpenAI-compatible API server) receive
routed traffic, never the headless workers. `spec.modelName` is a virtual
name clients send; `ModelServer.spec.model` is the real model vLLM was
started with, and the router rewrites the request's `model` field to it
before forwarding.

Save as `routing.yaml`:

```yaml
apiVersion: networking.serving.volcano.sh/v1alpha1
kind: ModelServer
metadata:
  name: llama-405b
  namespace: default
spec:
  workloadSelector:
    matchLabels:
      modelserving.volcano.sh/name: llama-multinode
      modelserving.volcano.sh/entry: "true"
  workloadPort:
    port: 8080
  model: "meta-llama/Llama-3.1-405B-Instruct"
  inferenceEngine: "vLLM"
---
apiVersion: networking.serving.volcano.sh/v1alpha1
kind: ModelRoute
metadata:
  name: llama-405b
  namespace: default
spec:
  modelName: "llama-405b"
  rules:
    - name: "default"
      targetModels:
        - modelServerName: "llama-405b"
```

Apply it and confirm the router can see both objects and the entry pods
they select:

```bash
kubectl apply -f routing.yaml
kubectl get modelserver,modelroute -n default
kubectl get pods -n default \
  -l modelserving.volcano.sh/name=llama-multinode,modelserving.volcano.sh/entry=true
```

The pod list should contain only entry (leader) pods. If it is empty, the
labels do not match what `ModelServing` put on the pods, and the router
has no backend to select — check the labels on a running pod with
`kubectl get pod <pod-name> -n default --show-labels` before debugging
the route itself.

### 6.1 Verifying requests go through the router

With the default Helm values the router is exposed as the `kthena-router`
Service in `kthena-system` (Service port 80). Port-forward it:

```bash
kubectl port-forward -n kthena-system svc/kthena-router 8080:80
```

Then send a request using the virtual model name. This name only exists
in the `ModelRoute` — vLLM itself was started as
`meta-llama/Llama-3.1-405B-Instruct` — so a successful response, with the
real model name echoed in the `model` field, proves the request was
matched and rewritten by the router rather than hitting a pod directly:

```bash
curl -s http://localhost:8080/v1/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "llama-405b",
    "prompt": "Once upon a time,",
    "max_tokens": 10
  }'
```

As a negative check, an unknown model name should be rejected by the
router with HTTP 404 instead of being forwarded anywhere:

```bash
curl -s -o /dev/null -w "%{http_code}\n" http://localhost:8080/v1/completions \
  -H "Content-Type: application/json" \
  -d '{"model": "no-such-model", "prompt": "hi", "max_tokens": 1}'
# 404
```

Note that this minimal route gives you model-name routing. The router's
prefix-cache/KV-cache-aware pod scoring additionally depends on the
router's scheduler plugin configuration and on prefix caching being
active in the vLLM engine; adding a `ModelRoute` alone does not turn
either on. See the
[Kthena router routing guide](https://kthena.volcano.sh/docs/user-guide/router-routing)
for weighted, header-based, LoRA-aware, and prefill/decode-disaggregated
routing patterns.

---

## 7. Scaling and Gang-Scheduling Failures

Three different knobs in the example look like "replicas", and they scale
different things:

| Knob | What it adds | Effect |
| --- | --- | --- |
| `spec.replicas` | Whole `ServingGroup`s | Independent copies of the deployment; scale this for more throughput |
| `roles[].replicas` (with `workerReplicas`) | Role instances inside a group | More entry+worker pod sets serving the same model |
| `--tensor-parallel-size` / `--pipeline-parallel-size` | GPUs per instance | A bigger/faster single instance, not more instances; TP x PP must fit the GPUs the instance spans (here 8 x 2 = 16 GPUs across 2 nodes), and changing it means changing `--nnodes`/`workerReplicas` to match |

Raising TP/PP does not add request capacity the way replicas do: every
replica holds its own copy of the weights and its own KV cache, so
throughput and total cache capacity grow with replicas, while TP/PP
change how one instance's work is split across GPUs.

Gang scheduling is all-or-nothing: with `schedulerName: volcano`,
`gangPolicy.minRoleReplicas` sets how many role replicas must be
schedulable at once before any of their pods start. In this example
`minRoleReplicas: {llama-405b: 1}` means at least one full entry+worker
pair — 2 pods, 16 GPUs in total — must fit simultaneously. If the
cluster cannot place that minimum, the pods stay `Pending` together
instead of starting partially and deadlocking on the distributed
bootstrap. When that happens, check the derived `PodGroup` and the pod
events before changing the manifest:

```bash
kubectl get podgroup -n default
kubectl describe pod <pending-pod-name> -n default
kubectl get events -n default --sort-by=.lastTimestamp | tail -20
```

The usual causes are insufficient free GPUs on nodes that can each fit
an 8-GPU pod, or a `minRoleReplicas` value larger than the capacity you
actually have. Lowering the minimum below one full role replica is not
an option for a multi-node instance — a leader without its worker can
never finish bootstrapping — so the fix is more capacity, a smaller
model/parallelism layout, or fewer replicas competing for the same
GPUs.

---

## 8. Clean Up

To remove the deployment and its resources:

```bash
kubectl delete -f routing.yaml
kubectl delete -f service.yaml
kubectl delete modelserving llama-multinode -n default
```

If you’re done with the entire stack:

```bash
helm uninstall kthena -n kthena-system   # or your Kthena release name
helm uninstall volcano -n volcano-system
```

For prefill-decode disaggregation and the full set of routing patterns, see the [Kthena documentation](https://kthena.volcano.sh/docs/user-guide/router-routing).
