# Server Arguments

The `vllm serve` command is used to launch the OpenAI-compatible server.

## CLI Arguments

The `vllm serve` command is used to launch the OpenAI-compatible server.
To see the available options, take a look at the [CLI Reference](../cli/README.md)!

### JSON argument aliases

Short aliases keep their single dash, including when setting nested JSON fields.
For example, these forms are equivalent:

```bash
vllm serve MODEL -cc.mode=none
vllm serve MODEL --compilation-config.mode=none
```

The spelling `--cc.mode=none` is not a registered option. If the first
unrecognized option is a short alias with an extra dash, the parser's error
message lists the registered spellings. The same rule applies to `-ac` /
`--attention-config`.

## Configuration file

You can load CLI arguments via a [YAML](https://yaml.org/) config file.
The argument names must be the long form of those outlined [above](serve_args.md).

For example:

```yaml
# config.yaml

model: meta-llama/Llama-3.1-8B-Instruct
host: "127.0.0.1"
port: 6379
uvicorn-log-level: "info"
```

To use the above config file:

```bash
vllm serve --config config.yaml
```

### Generate a configuration from vLLM Recipes

[vLLM Recipes](https://recipes.vllm.ai/) can be converted into `config.yaml`
and `env.sh`. See the
[Recipes conversion tool README](https://github.com/vllm-project/vllm/blob/main/tools/recipes/README.md) for usage.

Source the generated environment before starting vLLM:

```bash
source env.sh
vllm serve --config config.yaml
```

!!! note
    In case an argument is supplied simultaneously using command line and the config file, the value from the command line will take precedence.
    The order of priorities is `command line > config file values > defaults`.
    e.g. `vllm serve SOME_MODEL --config config.yaml`, SOME_MODEL takes precedence over `model` in config file.
