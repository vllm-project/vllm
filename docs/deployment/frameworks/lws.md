# LWS

LeaderWorkerSet (LWS) is a Kubernetes API that aims to address common deployment patterns of AI/ML inference workloads.
A major use case is for multi-host/multi-node distributed inference.

vLLM can be deployed with [LWS](https://github.com/kubernetes-sigs/lws) on Kubernetes for distributed model serving.

## Prerequisites

- At least two Kubernetes nodes, each with 8 GPUs, are required.
- Install LWS by following the instructions found [here](https://lws.sigs.k8s.io/docs/installation/).

## Deploy and Serve

The 405B example below downloads a gated model, so create a Kubernetes
Secret for the Hugging Face token first, in the same namespace you will
deploy to. Do not put the token value itself in `lws.yaml` or in version
control; both the leader and worker containers read it from the Secret:

```bash
kubectl create secret generic hf-token-secret \
    --from-literal=token='<your-hf-token>'
```

Use your cluster's secret-management tooling instead of the literal above
if you have one. The token's account also needs access to the gated model
repository, or the download fails even though the Secret exists.

Deploy the following yaml file `lws.yaml` (we have examples that use multiprocessing or Ray):

??? code "lws.yaml"
    === "Multiprocessing (default)"
        ```yaml
        apiVersion: leaderworkerset.x-k8s.io/v1
        kind: LeaderWorkerSet
        metadata:
          name: vllm
        spec:
          replicas: 1
          leaderWorkerTemplate:
            size: 2
            restartPolicy: RecreateGroupOnPodRestart
            leaderTemplate:
              metadata:
                labels:
                  role: leader
              spec:
                containers:
                  - name: vllm-leader
                    image: docker.io/vllm/vllm-openai:latest
                    env:
                      - name: HF_TOKEN
                        valueFrom:
                          secretKeyRef:
                            name: hf-token-secret
                            key: token
                    command:
                      - sh
                      - -c
                      - "vllm serve meta-llama/Meta-Llama-3.1-405B-Instruct --tensor-parallel-size 8 --pipeline-parallel-size $(LWS_GROUP_SIZE) --nnodes $(LWS_GROUP_SIZE) --node-rank $(LWS_WORKER_INDEX) --master-addr $(LWS_LEADER_ADDRESS) --port 8080"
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
                    startupProbe:
                      httpGet:
                        path: /health
                        port: 8080
                      periodSeconds: 10
                      failureThreshold: 180
                    readinessProbe:
                      httpGet:
                        path: /health
                        port: 8080
                      periodSeconds: 10
                      failureThreshold: 3
                    volumeMounts:
                      - mountPath: /dev/shm
                        name: dshm
                volumes:
                - name: dshm
                  emptyDir:
                    medium: Memory
                    sizeLimit: 15Gi
            workerTemplate:
              spec:
                containers:
                  - name: vllm-worker
                    image: docker.io/vllm/vllm-openai:latest
                    command:
                      - sh
                      - -c
                      - "vllm serve meta-llama/Meta-Llama-3.1-405B-Instruct --tensor-parallel-size 8 --pipeline-parallel-size $(LWS_GROUP_SIZE) --nnodes $(LWS_GROUP_SIZE) --node-rank $(LWS_WORKER_INDEX) --master-addr $(LWS_LEADER_ADDRESS) --headless"
                    resources:
                      limits:
                        nvidia.com/gpu: "8"
                        memory: 1124Gi
                        ephemeral-storage: 800Gi
                      requests:
                        ephemeral-storage: 800Gi
                        cpu: 125
                    env:
                      - name: HF_TOKEN
                        valueFrom:
                          secretKeyRef:
                            name: hf-token-secret
                            key: token
                    volumeMounts:
                      - mountPath: /dev/shm
                        name: dshm
                volumes:
                - name: dshm
                  emptyDir:
                    medium: Memory
                    sizeLimit: 15Gi
        ---
        apiVersion: v1
        kind: Service
        metadata:
          name: vllm-leader
        spec:
          ports:
            - name: http
              port: 8080
              protocol: TCP
              targetPort: 8080
          selector:
            leaderworkerset.sigs.k8s.io/name: vllm
            role: leader
          type: ClusterIP
        ```

    === "Ray"
        ```yaml
        apiVersion: leaderworkerset.x-k8s.io/v1
        kind: LeaderWorkerSet
        metadata:
          name: vllm
        spec:
          replicas: 1
          leaderWorkerTemplate:
            size: 2
            restartPolicy: RecreateGroupOnPodRestart
            leaderTemplate:
              metadata:
                labels:
                  role: leader
              spec:
                containers:
                  - name: vllm-leader
                    image: docker.io/vllm/vllm-openai:latest
                    env:
                      - name: HF_TOKEN
                        valueFrom:
                          secretKeyRef:
                            name: hf-token-secret
                            key: token
                    command:
                      - sh
                      - -c
                      - "bash /vllm-workspace/examples/ray_serving/multi-node-serving.sh leader --ray_cluster_size=$(LWS_GROUP_SIZE);
                        vllm serve meta-llama/Meta-Llama-3.1-405B-Instruct --port 8080 --tensor-parallel-size 8 --pipeline-parallel-size 2 --distributed-executor-backend ray"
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
                    startupProbe:
                      httpGet:
                        path: /health
                        port: 8080
                      periodSeconds: 10
                      failureThreshold: 180
                    readinessProbe:
                      httpGet:
                        path: /health
                        port: 8080
                      periodSeconds: 10
                      failureThreshold: 3
                    volumeMounts:
                      - mountPath: /dev/shm
                        name: dshm
                volumes:
                - name: dshm
                  emptyDir:
                    medium: Memory
                    sizeLimit: 15Gi
            workerTemplate:
              spec:
                containers:
                  - name: vllm-worker
                    image: docker.io/vllm/vllm-openai:latest
                    command:
                      - sh
                      - -c
                      - "bash /vllm-workspace/examples/ray_serving/multi-node-serving.sh worker --ray_address=$(LWS_LEADER_ADDRESS)"
                    resources:
                      limits:
                        nvidia.com/gpu: "8"
                        memory: 1124Gi
                        ephemeral-storage: 800Gi
                      requests:
                        ephemeral-storage: 800Gi
                        cpu: 125
                    env:
                      - name: HF_TOKEN
                        valueFrom:
                          secretKeyRef:
                            name: hf-token-secret
                            key: token
                    volumeMounts:
                      - mountPath: /dev/shm
                        name: dshm
                volumes:
                - name: dshm
                  emptyDir:
                    medium: Memory
                    sizeLimit: 15Gi
        ---
        apiVersion: v1
        kind: Service
        metadata:
          name: vllm-leader
        spec:
          ports:
            - name: http
              port: 8080
              protocol: TCP
              targetPort: 8080
          selector:
            leaderworkerset.sigs.k8s.io/name: vllm
            role: leader
          type: ClusterIP
        ```

```bash
kubectl apply -f lws.yaml
```

Verify the status of the pods:

```bash
kubectl get pods
```

Should get an output similar to this:

```bash
NAME       READY   STATUS    RESTARTS   AGE
vllm-0     1/1     Running   0          2s
vllm-0-1   1/1     Running   0          2s
```

Verify that the distributed tensor-parallel inference works:

=== "Multiprocessing (default)"
    ```bash
    kubectl logs vllm-0 | grep -i "Model loading"
    kubectl logs vllm-0-1 | grep -i "Model loading"
    ```

    Should get something similar to this:

    POD 0 (PP Rank 0)

    ```text
    (Worker_PP0_TP0 pid=601) INFO 04-28 08:16:58 [gpu_model_runner.py:4820] Model loading took 3.82 GiB memory and 157.996399 seconds
    ```

    POD 1 (PP Rank 1)

    ```text
    (Worker_PP1_TP0 pid=396) INFO 04-28 08:17:09 [gpu_model_runner.py:4820] Model loading took 3.82 GiB memory and 168.878781 seconds
    ```

=== "Ray"
    ```bash
    kubectl logs vllm-0 | grep -i "Loading model weights took"
    ```

    Should get something similar to this:

    ```text
    INFO 05-08 03:20:24 model_runner.py:173] Loading model weights took 0.1189 GB
    (RayWorkerWrapper pid=169, ip=10.20.0.197) INFO 05-08 03:20:28 model_runner.py:173] Loading model weights took 0.1189 GB
    ```

## Access ClusterIP service

```bash
# Listen on port 8080 locally, forwarding to the targetPort of the service's port 8080 in a pod selected by the service
kubectl port-forward svc/vllm-leader 8080:8080
```

The output should be similar to the following:

```text
Forwarding from 127.0.0.1:8080 -> 8080
Forwarding from [::1]:8080 -> 8080
```

## Serve the model

Open another terminal and send a request

```text
curl http://localhost:8080/v1/completions \
-H "Content-Type: application/json" \
-d '{
    "model": "meta-llama/Meta-Llama-3.1-405B-Instruct",
    "prompt": "San Francisco is a",
    "max_tokens": 7,
    "temperature": 0
}'
```

The output should be similar to the following

??? console "Output"
    ```text
    {
      "id": "cmpl-1bb34faba88b43f9862cfbfb2200949d",
      "object": "text_completion",
      "created": 1715138766,
      "model": "meta-llama/Meta-Llama-3.1-405B-Instruct",
      "choices": [
        {
          "index": 0,
          "text": " top destination for foodies, with",
          "logprobs": null,
          "finish_reason": "length",
          "stop_reason": null
        }
      ],
      "usage": {
        "prompt_tokens": 5,
        "total_tokens": 12,
        "completion_tokens": 7
      }
    }
    ```

## Sizing and tuning

The resource values in the example (`memory: 1124Gi`,
`ephemeral-storage: 800Gi`, `cpu: 125` requested) describe a large
8-GPU node class, not a requirement of LWS itself. Before applying,
check them against your nodes' allocatable resources
(`kubectl describe node <node>`): a request or limit above what a node
can offer leaves the group `Pending`, and because the two pods form one
group, one unschedulable pod blocks the whole replica. In particular:

- `ephemeral-storage` has to cover the container image plus whatever
  the pod writes to the node's disk. With no model-cache volume (as in
  the example), the downloaded checkpoint lands in ephemeral storage on
  each node, which is why the example reserves so much of it. Mounting
  a persistent volume at `/root/.cache/huggingface` (the Hugging Face
  cache directory used in the [Kubernetes guide](../k8s.md)) on both
  the leader and the worker lets restarts reuse the download instead
  of re-fetching it, and then ephemeral storage only needs to cover
  the image and runtime scratch space. Each pod needs its own cache
  volume or a shared filesystem that supports concurrent access from
  both nodes; do not assume a single `ReadWriteOnce` claim can attach
  to two nodes.
- Host `memory` is separate from GPU memory. The limit has to cover
  weight staging during load, the `/dev/shm` volume, and the Python
  processes on that node. If a pod is `OOMKilled` during loading,
  raise the memory limit (or lower the `/dev/shm` size) rather than
  changing GPU settings.
- GPU memory is governed by vLLM, not by these fields. With
  `--tensor-parallel-size 8` and `--pipeline-parallel-size 2`, each
  GPU holds a shard of the model and the KV cache gets what remains
  under `--gpu-memory-utilization`. If startup reports too little KV
  cache (or fails to fit one sequence), the levers, in order, are:
  cap `--max-model-len` to the longest context you actually serve
  instead of the model's full default, then adjust
  `--gpu-memory-utilization`, keeping some headroom for activation
  peaks. `--max-num-seqs` caps how many sequences run concurrently;
  lowering it trades throughput for lower per-step latency and less
  KV-cache pressure, while raising it only helps if the KV cache can
  hold that many active sequences. Prefix caching
  (`--enable-prefix-caching`, where it is not already the default for
  your version and model) reuses KV blocks for shared prompt
  prefixes; that cache is per-replica GPU memory, so it is empty
  again after any group restart and the first requests re-pay the
  prefill cost.

Treat the numbers above as a starting point for the 405B example and
re-measure on your hardware: watch the startup logs for the reported
KV-cache size and maximum concurrency, and size from those, not from
the YAML.

## Probes and startup time

Downloading and loading a 405B checkpoint takes far longer than the
15-second delay a plain TCP readiness probe would suggest, and a TCP
check only proves the port is open. The example therefore uses a
`startupProbe` against vLLM's `/health` endpoint with
`failureThreshold: 180` and `periodSeconds: 10`, giving the leader up
to 30 minutes (180 x 10s) to finish downloading and loading before
Kubernetes restarts the container; readiness and liveness checks do
not run until the startup probe first succeeds. Set the product
`failureThreshold x periodSeconds` above your worst observed cold
start (first pull on an empty cache, not a warm restart), or the
container is killed mid-load and the group restarts from scratch.

After startup, the `readinessProbe` on `/health` controls whether the
leader receives Service traffic; a failing readiness probe removes
the pod from the Service endpoints without restarting it. Note that
`/health` only checks that the server processes are alive. If you
also want the pod taken out of the Service when the engine cannot
generate (for example a hung collective), see the generation
readiness probe (`/health_generate`) in the
[Kubernetes guide](../k8s.md#generation-readiness-probe), and keep
`/health` for liveness.

Verify readiness end to end, not just pod status, before sending real
traffic:

```bash
kubectl get pods -w
curl http://localhost:8080/health
curl http://localhost:8080/v1/models
```

`/v1/models` should list `meta-llama/Meta-Llama-3.1-405B-Instruct`;
if it does not, clients sending that model name will be rejected even
though the pods are `Running`.

## Failure and restart behavior

`restartPolicy: RecreateGroupOnPodRestart` means the group is the
unit of recovery: if any pod in the group fails or its container
restarts, LWS deletes and recreates the leader and all workers
together, so collective communication re-initializes cleanly. The
practical consequences for this deployment are:

- There is no partial availability. One worker failure takes the
  whole replica down for a full cold start (image pull, model load,
  CUDA graph capture), and in-flight requests are lost. Run
  `replicas: 2` or more, behind the Service, if you need to survive a
  single group restart.
- A crash loop restarts the whole group every time, so check the
  failing pod's logs before it is recreated
  (`kubectl logs <pod> --previous` after a restart, and
  `kubectl describe pod <pod>` for `OOMKilled`, probe failures, or
  ephemeral-storage evictions). Fix the root cause first; raising
  probe thresholds only helps if the container was healthy but slow.
- Repeated `Pending` pods usually mean the resource requests above do
  not fit any node, or the two nodes cannot both be scheduled;
  `kubectl describe pod` shows the scheduler's reason.
- A model-cache volume (see above) is what makes group recreation
  cheap: without one, every restart re-downloads the checkpoint into
  ephemeral storage before loading can even start.
