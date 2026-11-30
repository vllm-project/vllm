# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Report what `vllm serve` loads before and while it builds the app.

Runs in a fresh interpreter so `sys.modules` accurately reflects whether
`model_hosting_container_standards` or the built-in SageMaker plugin module
was imported anywhere on the launch path.
"""

import json
import sys

PACKAGE = "model_hosting_container_standards"
PLUGIN_MODULE = "vllm.entrypoints.serve.sagemaker"


def main() -> None:
    import vllm.entrypoints.cli.serve  # noqa: F401
    from vllm.entrypoints.common.cli_args import make_arg_parser
    from vllm.entrypoints.launchers.app import build_app
    from vllm.utils.argparse_utils import FlexibleArgumentParser

    parser = FlexibleArgumentParser()
    serve_parser = parser.add_subparsers().add_parser("serve")
    make_arg_parser(serve_parser)
    args = serve_parser.parse_args(sys.argv[1:])

    app = build_app(args, supported_tasks=())
    print(
        json.dumps(
            {
                "loaded": sorted(
                    name for name in sys.modules if name.startswith(PACKAGE)
                ),
                "sagemaker_modules": sorted(
                    name for name in sys.modules if name.startswith(PLUGIN_MODULE)
                ),
                "middleware": [
                    middleware.cls.__module__ for middleware in app.user_middleware
                ],
                "paths": sorted(
                    {route.path for route in app.routes if hasattr(route, "path")}
                ),
                "plugins": [p.name for p in getattr(app.state, "endpoint_plugins", [])],
            }
        )
    )


if __name__ == "__main__":
    main()
