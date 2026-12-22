# -*- coding: utf-8 -*-
p = 'vllm/distributed/kv_transfer/kv_connector/v1/nixl/pull_scheduler.py'
data = open(p, 'rb').read()
crlf = b'\r\n' in data
old = ("            # Only one transfer per request: update_state_after_alloc\n"
       "            # skips registration once this is set, so counting here\n"
       "            # would strand the request in WAITING_FOR_REMOTE_KVS after\n"
       "            # preemption + cache eviction (reproduced by reviewer).")
old_b = old.replace('\n', '\r\n').encode('utf-8') if crlf else old.encode('utf-8')
new = ("            # Only one transfer per request: update_state_after_alloc\n"
       "            # skips registration once this is set, so counting here\n"
       "            # would strand the request in WAITING_FOR_REMOTE_KVS after\n"
       "            # preemption + cache eviction.")
new_b = new.replace('\n', '\r\n').encode('utf-8') if crlf else new.encode('utf-8')
assert old_b in data, "comment block not found"
data = data.replace(old_b, new_b)
open(p, 'wb').write(data)
print("comment fixed, CRLF:", crlf)
