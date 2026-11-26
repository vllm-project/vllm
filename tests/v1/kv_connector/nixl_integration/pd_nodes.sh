# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#
# Sourced by the PD scripts to pick the NIXL backends and, optionally, run the
# prefill and decode servers on other nodes. Unset, nothing changes: the
# servers run locally with the connector's default backend (UCX).
#
#   NIXL_BACKENDS     comma-separated NIXL backends, e.g. LIBFABRIC.
#   PREFILL_NODE      host to start the prefill servers on over ssh.
#   DECODE_NODE       host to start the decode servers on over ssh.
#   PD_REMOTE_SETUP   shell command run on a node before its server starts,
#                     e.g. "source /path/to/env.sh".
#
# The proxy and the pytest client always run locally. A remote server binds
# and advertises its node's address, so the other node can reach its HTTP
# port and NIXL side channel.

NIXL_BACKENDS=${NIXL_BACKENDS:-}
PREFILL_NODE=${PREFILL_NODE:-}
DECODE_NODE=${DECODE_NODE:-}
PD_REMOTE_SETUP=${PD_REMOTE_SETUP:-}

# Prints the fields to append inside a NixlConnector kv-transfer-config,
# e.g. ,"kv_connector_extra_config":{"backends":["LIBFABRIC"]}.
nixl_extra_config() {
  if [[ -z "$NIXL_BACKENDS" ]]; then
    return 0
  fi
  local backends
  backends=$(sed 's/[^,][^,]*/"&"/g' <<< "$NIXL_BACKENDS")
  printf ',"kv_connector_extra_config":{"backends":[%s]}' "$backends"
}

# Prints the address of a node, as zmq binds an IP and not a host name.
_pd_node_ip() {
  getent ahostsv4 "$1" | awk 'NR == 1 { print $1 }'
}

PREFILL_NODE_IP=${PREFILL_NODE:+$(_pd_node_ip "$PREFILL_NODE")}
DECODE_NODE_IP=${DECODE_NODE:+$(_pd_node_ip "$DECODE_NODE")}

_pd_node() {
  case $1 in
    prefill) echo "$PREFILL_NODE" ;;
    decode) echo "$DECODE_NODE" ;;
    *) echo "Unknown PD role $1" >&2; return 1 ;;
  esac
}

# Prints the address the proxy and the tests reach the role's servers at.
pd_host() {
  case $1 in
    prefill) echo "${PREFILL_NODE_IP:-localhost}" ;;
    decode) echo "${DECODE_NODE_IP:-localhost}" ;;
    *) echo "Unknown PD role $1" >&2; return 1 ;;
  esac
}

# Prints a vllm serve command line that runs on the role's node: the command
# itself when the role is local, else an ssh command that runs it there. The
# command may start with VAR=value assignments.
pd_server_cmd() {
  local role=$1
  local cmd=$2
  local node ip
  node=$(_pd_node "$role")
  if [[ -z "$node" ]]; then
    echo "$cmd"
    return
  fi
  ip=$(pd_host "$role")
  # The role's node is this one: start it here, still on the node's address.
  if hostname -I | tr ' ' '\n' | grep -qxF "$ip"; then
    echo "VLLM_NIXL_SIDE_CHANNEL_HOST=$ip $cmd --host $ip"
    return
  fi
  local remote="cd $(printf %q "$PWD")"
  if [[ -n "$PD_REMOTE_SETUP" ]]; then
    remote+=" && $PD_REMOTE_SETUP"
  fi
  # A local server inherits the caller's environment; forward the settings a
  # remote one would otherwise lose, e.g. VLLM_SSM_CONV_STATE_LAYOUT.
  local forwarded var
  forwarded=$(compgen -e | grep -E '^(VLLM|NIXL|UCX|FI|NCCL)_' || true)
  remote+=" && exec env"
  for var in $forwarded; do
    remote+=" $(printf %q "$var=${!var}")"
  done
  remote+=" VLLM_NIXL_SIDE_CHANNEL_HOST=$ip bash -c $(printf %q "$cmd --host $ip")"
  printf 'ssh -n -o BatchMode=yes %q %q' "$node" "$remote"
}

# Starts a vllm serve command line in the background on the role's node.
pd_start_server() {
  eval "$(pd_server_cmd "$1" "$2") &"
}

# Stops the vLLM servers on the remote nodes and waits for them to exit.
pd_stop_remote_servers() {
  local node
  for node in $(printf '%s\n' "$PREFILL_NODE" "$DECODE_NODE" | sort -u); do
    # The scripts' own cleanup stops the servers on this node.
    if hostname -I | tr ' ' '\n' | grep -qxF "$(_pd_node_ip "$node")"; then
      continue
    fi
    # The [v] keeps pkill from matching this command's own shell.
    ssh -n -o BatchMode=yes "$node" '
      pkill -TERM -f "[v]llm serve"
      for _ in $(seq 60); do
        pgrep -f "[v]llm serve|^VLLM::" > /dev/null || exit 0
        sleep 1
      done
      pkill -9 -f "[v]llm serve|^VLLM::"
      sleep 5' || true
  done
}
