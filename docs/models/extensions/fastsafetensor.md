Loading model weights with fastsafetensors
===================================================================

Using fastsafetensors library enables loading model weights to GPU memory by leveraging GPU direct storage. See [their GitHub repository](https://github.com/foundation-model-stack/fastsafetensors) for more details.

To enable this feature, use the `--load-format fastsafetensors` command-line argument

Transfer mode
-------------

`fastsafetensors_transfer` in `--model-loader-extra-config` selects how fastsafetensors moves the weights to the GPU. It is accepted only with `--load-format fastsafetensors`:

- `auto` (default): `buffered` when the initialized global process group has more than one rank, since opening the GDS driver creates a CUDA context on every visible GPU in each rank; otherwise GPUDirect Storage where the host supports it.
- `buffered`: never opens the GDS driver. fastsafetensors reads the files into host buffers and copies them to the GPU.

```bash
vllm serve <model> --load-format fastsafetensors \
    --model-loader-extra-config '{"fastsafetensors_transfer": "buffered"}'
```

On a host that cannot use GDS, for example one without `/dev/nvidia-fs0`, fastsafetensors loads with `buffered` transfer even when GDS is selected. Each load logs the transfer it used, with the requested and selected modes.

A single-rank process that sees several GPUs and opens the GDS driver also logs a warning: the driver can create a context on each visible GPU. Limit the visible GPUs to the load GPU, or use `buffered`, to avoid them.

vLLM requires fastsafetensors 0.5.0 or newer. On OpenZFS 2.3 and newer, its direct (`O_DIRECT`) reads are slower than page-cache reads; set `FASTSAFETENSORS_ODIRECT=0` there.
