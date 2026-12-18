#!/bin/sh

[ "${_CI_INFRA_OTEL_INITIALIZED:-0}" = "1" ] && return 0

# No-op fallbacks keep every generated wrapper safe when setup is unavailable.
ci_otel_start() { :; }
ci_otel_finish() { :; }
ci_otel_run() { shift 2; env "$@"; return $?; }

if [ -z "${CI_INFRA_OTEL_DIR:-}" ]; then
  echo "vLLM CI OTel: helper directory is unset; tracing disabled" >&2 || :
  return 0
fi
export CI_INFRA_OTEL_DIR

_CI_INFRA_OTEL_OWNS_RUNTIME=0
if [ -z "${CI_INFRA_OTEL_RUNTIME_DIR:-}" ]; then
  CI_INFRA_OTEL_RUNTIME_DIR="$(mktemp -d 2>/dev/null || :)"
  [ -n "${CI_INFRA_OTEL_RUNTIME_DIR}" ] && _CI_INFRA_OTEL_OWNS_RUNTIME=1
fi
CI_INFRA_OTEL_SPOOL_DIR="${CI_INFRA_OTEL_SPOOL_DIR:-${CI_INFRA_OTEL_RUNTIME_DIR}/spans}"
export CI_INFRA_OTEL_RUNTIME_DIR CI_INFRA_OTEL_SPOOL_DIR

_CI_INFRA_OTEL_PYTHON="$(command -v python3 2>/dev/null || :)"
if [ -z "${CI_INFRA_OTEL_RUNTIME_DIR}" ] ||
  [ -z "${_CI_INFRA_OTEL_PYTHON}" ] ||
  [ ! -f "${CI_INFRA_OTEL_DIR}/ci_otel.py" ] ||
  ! mkdir -p "${CI_INFRA_OTEL_SPOOL_DIR}" ||
  ! PYTHONDONTWRITEBYTECODE=1 \
    PYTHONPATH="${CI_INFRA_OTEL_DIR}${PYTHONPATH:+:${PYTHONPATH}}" \
    "${_CI_INFRA_OTEL_PYTHON}" -c "import ci_otel" >/dev/null 2>&1; then
  echo "vLLM CI OTel: tracing unavailable; test command will run normally" >&2 || :
  if [ "${_CI_INFRA_OTEL_OWNS_RUNTIME}" = "1" ]; then
    rm -rf -- "${CI_INFRA_OTEL_RUNTIME_DIR}" || :
  fi
  return 0
fi

_CI_INFRA_OTEL_SHIM_DIR="${CI_INFRA_OTEL_RUNTIME_DIR}/bin"
if mkdir -p "${_CI_INFRA_OTEL_SHIM_DIR}"; then
  _CI_INFRA_OTEL_SHIM="${_CI_INFRA_OTEL_SHIM_DIR}/pytest"
  if [ ! -e "${_CI_INFRA_OTEL_SHIM}" ] && [ ! -L "${_CI_INFRA_OTEL_SHIM}" ]; then
    ln -s "${CI_INFRA_OTEL_DIR}/ci_pytest.sh" "${_CI_INFRA_OTEL_SHIM}" || :
  fi
  if [ -L "${_CI_INFRA_OTEL_SHIM}" ] &&
    [ "$(readlink "${_CI_INFRA_OTEL_SHIM}" 2>/dev/null || :)" = \
      "${CI_INFRA_OTEL_DIR}/ci_pytest.sh" ]; then
    case ":${CI_INFRA_OTEL_SHIM_PATHS:-}:" in
      *":${_CI_INFRA_OTEL_SHIM_DIR}:"*) ;;
      *)
        CI_INFRA_OTEL_SHIM_PATHS="${CI_INFRA_OTEL_SHIM_PATHS:+${CI_INFRA_OTEL_SHIM_PATHS}:}${_CI_INFRA_OTEL_SHIM_DIR}"
        PATH="${_CI_INFRA_OTEL_SHIM_DIR}:${PATH}"
        ;;
    esac
    export CI_INFRA_OTEL_SHIM_PATHS PATH
    hash -r 2>/dev/null || :
  fi
fi

_ci_otel_python() {
  if command -v timeout >/dev/null 2>&1; then
    PYTHONDONTWRITEBYTECODE=1 timeout 2s "${_CI_INFRA_OTEL_PYTHON}" "$@"
  else
    PYTHONDONTWRITEBYTECODE=1 "${_CI_INFRA_OTEL_PYTHON}" "$@"
  fi
}

# The Docker test commands run as root, while /workdir is owned by the
# Buildkite checkout user. Run the GPU sampler as that unprivileged identity so
# any future project-code import cannot leave root-owned files in the checkout.
# Other root shells default to nobody, which can write only its own spool.
_CI_INFRA_OTEL_NOBODY_ID=65534

_ci_otel_restricted_k8s_pod() {
  case "${BUILDKITE_AGENT_META_DATA_QUEUE:-}" in
    b200-k8s | b200-k8s-hami | mithril-h100-pool | h100-k8s-hami) ;;
    *) return 1 ;;
  esac
  [ -n "${KUBERNETES_SERVICE_HOST:-}" ] || return 1
  [ ! -e /workdir ] && [ ! -e "${_CI_INFRA_OTEL_WORKSPACE_DIR}" ] || return 1
  # Isolated Kubernetes GPU pods allow only IPC_LOCK and SYS_RESOURCE. They
  # cannot chown the spool or switch users. Require the pod's full restrictions.
  awk '
    $1 == "CapBnd:" { caps = ($2 == "0000000001004000") }
    $1 == "NoNewPrivs:" { nnp = ($2 == 1) }
    $1 == "Seccomp:" { filter = ($2 == 2) }
    END { exit !(caps && nnp && filter) }
  ' /proc/self/status 2>/dev/null
}

_ci_otel_prepare_gpu_user() {
  _CI_INFRA_GPU_UID=""
  _CI_INFRA_GPU_GID=""
  _CI_INFRA_GPU_RESTRICTED_POD=0
  [ "$(id -u 2>/dev/null || :)" = "0" ] || return 0
  _CI_INFRA_OTEL_WORKSPACE_DIR="${CI_INFRA_OTEL_WORKSPACE_DIR:-/workdir}"
  if _ci_otel_restricted_k8s_pod; then
    _CI_INFRA_GPU_RESTRICTED_POD=1
    return 0
  fi
  command -v setpriv >/dev/null 2>&1 || return 1

  _CI_INFRA_OTEL_GPU_OWNER=""
  if [ -d "${_CI_INFRA_OTEL_WORKSPACE_DIR}" ]; then
    # The owner fields are numeric and whitespace-free on GNU stat.
    # shellcheck disable=SC2046
    set -- $(stat -c '%u %g' -- "${_CI_INFRA_OTEL_WORKSPACE_DIR}" 2>/dev/null || :)
    if [ "$#" -eq 2 ]; then
      case "$1:$2" in
        *[!0-9:]* | 0:* | *:0) ;;
        *) _CI_INFRA_OTEL_GPU_OWNER="$1 $2" ;;
      esac
    fi
  fi
  # shellcheck disable=SC2086
  set -- ${_CI_INFRA_OTEL_GPU_OWNER:-${_CI_INFRA_OTEL_NOBODY_ID} ${_CI_INFRA_OTEL_NOBODY_ID}}

  _CI_INFRA_GPU_UID="$1"
  _CI_INFRA_GPU_GID="$2"
  chown "${_CI_INFRA_GPU_UID}:${_CI_INFRA_GPU_GID}" \
    "${CI_INFRA_OTEL_SPOOL_DIR}" || return 1
  chmod 0700 "${CI_INFRA_OTEL_SPOOL_DIR}" || return 1
  if [ "${_CI_INFRA_OTEL_OWNS_RUNTIME}" = "1" ]; then
    # Permit traversal to the private child spool, but not directory listing.
    chmod 0711 "${CI_INFRA_OTEL_RUNTIME_DIR}" || return 1
  fi
  # shellcheck disable=SC2016
  setpriv --reuid="${_CI_INFRA_GPU_UID}" \
    --regid="${_CI_INFRA_GPU_GID}" --clear-groups --no-new-privs \
    -- sh -c 'test -w "$1" && test -r "$2/ci_gpu.py" && test -r "$2/ci_otel.py"' \
    sh "${CI_INFRA_OTEL_SPOOL_DIR}" "${CI_INFRA_OTEL_DIR}"
}

ci_otel_start() {
  _CI_INFRA_OTEL_COMMAND_INDEX="$1"
  _CI_INFRA_OTEL_COMMAND_LABEL="${2:-command ${_CI_INFRA_OTEL_COMMAND_INDEX}}"
  _CI_INFRA_OTEL_CONTEXT="$(_ci_otel_python "${CI_INFRA_OTEL_DIR}/ci_otel.py" new-context)" ||
    return 0
  # The helper prints four whitespace-free fields.
  # shellcheck disable=SC2086
  set -- ${_CI_INFRA_OTEL_CONTEXT}
  [ "$#" -eq 4 ] || return 0

  _CI_INFRA_OTEL_TRACE_ID="$1"
  _CI_INFRA_OTEL_COMMAND_SPAN_ID="$2"
  _CI_INFRA_OTEL_PARENT_SPAN_ID="$3"
  _CI_INFRA_OTEL_START_NS="$4"
  CI_INFRA_TRACE_ID="${_CI_INFRA_OTEL_TRACE_ID}"
  CI_INFRA_COMMAND_SPAN_ID="${_CI_INFRA_OTEL_COMMAND_SPAN_ID}"
  export CI_INFRA_TRACE_ID CI_INFRA_COMMAND_SPAN_ID
  _CI_INFRA_OTEL_ACTIVE=1
  _CI_INFRA_GPU_PID=""
  if [ "${CI_INFRA_GPU_SAMPLING:-1}" != "0" ] &&
    [ -f "${CI_INFRA_OTEL_DIR}/ci_gpu.py" ] &&
    command -v nvidia-smi >/dev/null 2>&1; then
    if _ci_otel_prepare_gpu_user; then
      if [ -n "${_CI_INFRA_GPU_UID}" ]; then
        PYTHONDONTWRITEBYTECODE=1 setpriv \
          --reuid="${_CI_INFRA_GPU_UID}" --regid="${_CI_INFRA_GPU_GID}" \
          --clear-groups --no-new-privs -- \
          "${_CI_INFRA_OTEL_PYTHON}" "${CI_INFRA_OTEL_DIR}/ci_gpu.py" "$$" \
          </dev/null &
      elif [ "${_CI_INFRA_GPU_RESTRICTED_POD}" = "1" ]; then
        # Keep the restricted pod identity. Skip bytecode, PYTHON* and site hooks.
        "${_CI_INFRA_OTEL_PYTHON}" -BES "${CI_INFRA_OTEL_DIR}/ci_gpu.py" "$$" \
          </dev/null &
      else
        PYTHONDONTWRITEBYTECODE=1 \
          "${_CI_INFRA_OTEL_PYTHON}" "${CI_INFRA_OTEL_DIR}/ci_gpu.py" "$$" \
          </dev/null &
      fi
      _CI_INFRA_GPU_PID=$!
    else
      echo "vLLM CI OTel: non-root GPU sampler unavailable; sampling disabled" \
        >&2 || :
    fi
  fi
}

ci_otel_finish() {
  _CI_INFRA_OTEL_COMMAND_STATUS="${1:-0}"
  [ "${_CI_INFRA_OTEL_ACTIVE:-0}" = "1" ] || return 0
  _CI_INFRA_OTEL_ACTIVE=0
  _ci_otel_python "${CI_INFRA_OTEL_DIR}/ci_otel.py" record-command \
    "${_CI_INFRA_OTEL_TRACE_ID}" "${_CI_INFRA_OTEL_COMMAND_SPAN_ID}" \
    "${_CI_INFRA_OTEL_PARENT_SPAN_ID}" "${_CI_INFRA_OTEL_START_NS}" \
    "${_CI_INFRA_OTEL_COMMAND_INDEX}" "${_CI_INFRA_OTEL_COMMAND_STATUS}" \
    "${_CI_INFRA_OTEL_COMMAND_LABEL}" || :
  if [ -n "${_CI_INFRA_GPU_PID:-}" ]; then
    kill -TERM "${_CI_INFRA_GPU_PID}" 2>/dev/null || :
    _CI_INFRA_GPU_WAIT=0
    while kill -0 "${_CI_INFRA_GPU_PID}" 2>/dev/null &&
      [ "${_CI_INFRA_GPU_WAIT}" -lt 30 ]; do
      sleep 0.1
      _CI_INFRA_GPU_WAIT=$((_CI_INFRA_GPU_WAIT + 1))
    done
    kill -KILL "${_CI_INFRA_GPU_PID}" 2>/dev/null || :
    wait "${_CI_INFRA_GPU_PID}" 2>/dev/null || :
    _CI_INFRA_GPU_PID=""
  fi
  CI_INFRA_TRACE_ID=""
  CI_INFRA_COMMAND_SPAN_ID=""
  export CI_INFRA_TRACE_ID CI_INFRA_COMMAND_SPAN_ID
}

# Run a simple command with tracing. Only for commands that do not modify
# shell state (export, cd, etc.) — those need the explicit start/finish pair.
# Assignment-prefixed arguments (VAR=value) are routed through env so the
# shell does not try to execute the assignment as a program.
ci_otel_run() {
  _CI_INFRA_OTEL_RUN_INDEX="$1"
  _CI_INFRA_OTEL_RUN_LABEL="$2"
  shift 2
  ci_otel_start "${_CI_INFRA_OTEL_RUN_INDEX}" "${_CI_INFRA_OTEL_RUN_LABEL}" || :
  env "$@"
  _CI_INFRA_OTEL_RUN_STATUS=$?
  ci_otel_finish "${_CI_INFRA_OTEL_RUN_STATUS}" || :
  return "${_CI_INFRA_OTEL_RUN_STATUS}"
}

_ci_otel_on_exit() {
  _CI_INFRA_OTEL_EXIT_STATUS=$?
  trap - 0
  ci_otel_finish "${_CI_INFRA_OTEL_EXIT_STATUS}" || :
  # Above ci_otel.py's FLUSH_MAX_SECONDS, which bounds the upload itself.
  if command -v timeout >/dev/null 2>&1; then
    PYTHONDONTWRITEBYTECODE=1 timeout 25s \
      "${_CI_INFRA_OTEL_PYTHON}" "${CI_INFRA_OTEL_DIR}/ci_otel.py" flush || :
  else
    PYTHONDONTWRITEBYTECODE=1 \
      "${_CI_INFRA_OTEL_PYTHON}" "${CI_INFRA_OTEL_DIR}/ci_otel.py" flush || :
  fi
  if [ "${_CI_INFRA_OTEL_OWNS_RUNTIME}" = "1" ]; then
    rm -rf -- "${CI_INFRA_OTEL_RUNTIME_DIR}" || :
  fi
  exit "${_CI_INFRA_OTEL_EXIT_STATUS}"
}

trap _ci_otel_on_exit 0
_CI_INFRA_OTEL_INITIALIZED=1
:
