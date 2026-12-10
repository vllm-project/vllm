# Registering a Model

vLLM relies on a model registry to determine how to run each model.
A list of pre-registered architectures can be found [here](../../models/supported_models.md).

If your model is not on this list, you must register it to vLLM.
This page provides detailed instructions on how to do so.

## Built-in models

To add a model directly to the vLLM library, start by forking our [GitHub repository](https://github.com/vllm-project/vllm) and then [build it from source](../../getting_started/installation/gpu.md#build-wheel-from-source).
This gives you the ability to modify the codebase and test your model.

After you have implemented your model (see [tutorial](basic.md)), put it into the [vllm/model_executor/models](../../../vllm/model_executor/models) directory.
Some newer models with hardware-specialized code live in their own package under [vllm/models](../../../vllm/models) instead; a plain model goes in `vllm/model_executor/models`.
Then, add your model class to `_VLLM_MODELS` in [vllm/model_executor/models/registry.py](../../../vllm/model_executor/models/registry.py) so that it is automatically registered upon importing vLLM.
Each entry is `"Architecture": (module, class, ModelInfo(...))`: the [ModelInfo](../../../vllm/models/model_info.py) declares what the class supports (`features` such as `lora`, `pp`, `multimodal`; `tasks`; `kind`; ...), so vLLM never imports the class to find out. `test_registry_imports` in `tests/models/test_registry.py` checks the declaration against the class's interfaces.
Finally, update our [list of supported models](../../models/supported_models.md) to promote your model!

!!! important
    The list of models in each section should be maintained in alphabetical order.

## Out-of-tree models

You can load an external model [using a plugin](../../design/plugin_system.md) without modifying the vLLM codebase.

To register the model, use the following code:

```python
# The entrypoint of your plugin
def register():
    from vllm import ModelRegistry
    from vllm.models.model_info import ModelInfo
    from your_code import YourModelForCausalLM

    ModelRegistry.register_model(
        "YourModelForCausalLM",
        YourModelForCausalLM,
        model_info=ModelInfo(features={"lora", "pp"}),
    )
```

`model_info` declares what the model supports. If you omit it, vLLM infers it from the class's interfaces; for a lazy `"module:Class"` string that means importing the class in the vLLM process on first lookup, so pass `model_info` there.

If your model imports modules that initialize CUDA, consider lazy-importing it to avoid errors like `RuntimeError: Cannot re-initialize CUDA in forked subprocess`:

```python
# The entrypoint of your plugin
def register():
    from vllm import ModelRegistry
    from vllm.models.model_info import ModelInfo

    ModelRegistry.register_model(
        "YourModelForCausalLM",
        "your_code:YourModelForCausalLM",
        model_info=ModelInfo(features={"lora", "pp"}),
    )
```

!!! important
    If your model is a multimodal model, ensure the model class implements the [SupportsMultiModal][vllm.model_executor.models.interfaces.SupportsMultiModal] interface and declares `"multimodal"` in `features`.
    Read more about that [here](multimodal.md).
