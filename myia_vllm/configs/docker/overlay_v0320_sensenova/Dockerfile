FROM vllm/vllm-openai@sha256:befccf0e7e4089aa23926bb6f887a85c0d46c2a99e6de5c5ffdf5cb7957c5b34
RUN --mount=type=bind,source=.,target=/overlay,ro python3 -I /overlay/install_overlay.py
