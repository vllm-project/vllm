// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <arpa/inet.h>
#include <dlfcn.h>
#include <pthread.h>
#include <sched.h>
#include <stdlib.h>
#include <sys/mman.h>
#include <time.h>

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace vllm::uma_rdma {

// Minimal rdma-core LP64 ABI declarations for runtime
// dlopen("libibverbs.so.1"), avoiding any compile-time dependency on
// libibverbs-dev.
namespace ibv {

static_assert(sizeof(void*) == 8 && sizeof(long) == 8,
              "rdma-core ABI declarations require LP64");

constexpr int kAccessLocalWrite = 1 << 0;
constexpr int kAccessRemoteWrite = 1 << 1;
constexpr int kAccessRelaxedOrdering = 1 << 20;

constexpr int kPortActive = 4;
constexpr int kLinkLayerEthernet = 2;

constexpr int kQpTypeRC = 2;
constexpr int kQpsInit = 1;
constexpr int kQpsRtr = 2;
constexpr int kQpsRts = 3;

constexpr int kQpState = 1 << 0;
constexpr int kQpAccessFlags = 1 << 3;
constexpr int kQpPkeyIndex = 1 << 4;
constexpr int kQpPort = 1 << 5;
constexpr int kQpAv = 1 << 7;
constexpr int kQpPathMtu = 1 << 8;
constexpr int kQpTimeout = 1 << 9;
constexpr int kQpRetryCnt = 1 << 10;
constexpr int kQpRnrRetry = 1 << 11;
constexpr int kQpRqPsn = 1 << 12;
constexpr int kQpMaxQpRdAtomic = 1 << 13;
constexpr int kQpMinRnrTimer = 1 << 15;
constexpr int kQpSqPsn = 1 << 16;
constexpr int kQpMaxDestRdAtomic = 1 << 17;
constexpr int kQpDestQpn = 1 << 20;

constexpr int kWrRdmaWriteWithImm = 1;
constexpr int kSendSignaled = 1 << 1;
constexpr int kSendInline = 1 << 3;
constexpr int kWcSuccess = 0;

struct Device;
struct Pd;
struct Context;
struct Cq;
struct Qp;

struct Gid {
  uint8_t raw[16];
};

struct Sge {
  uint64_t addr;
  uint32_t length;
  uint32_t lkey;
};
static_assert(sizeof(Sge) == 16);

struct SendWr {
  uint64_t wr_id;
  SendWr* next;
  Sge* sg_list;
  int num_sge;
  int opcode;
  unsigned int send_flags;
  uint32_t imm_data;
  struct {
    uint64_t remote_addr;
    uint32_t rkey;
    uint32_t pad;
  } rdma;
  uint8_t tail_pad[128 - 56];
};
static_assert(sizeof(SendWr) == 128);
static_assert(offsetof(SendWr, imm_data) == 36);
static_assert(offsetof(SendWr, rdma) == 40);

struct RecvWr {
  uint64_t wr_id;
  RecvWr* next;
  Sge* sg_list;
  int num_sge;
  int pad;
};
static_assert(sizeof(RecvWr) == 32);

struct Wc {
  uint64_t wr_id;
  int status;
  int opcode;
  uint32_t vendor_err;
  uint32_t byte_len;
  uint32_t imm_data;
  uint8_t tail_pad[48 - 28];
};
static_assert(sizeof(Wc) == 48);
static_assert(offsetof(Wc, status) == 8);
static_assert(offsetof(Wc, imm_data) == 24);

struct ContextOps {
  uint8_t pad0[88];
  int (*poll_cq)(Cq* cq, int num_entries, Wc* wc);
  uint8_t pad1[200 - 96];
  int (*post_send)(Qp* qp, SendWr* wr, SendWr** bad_wr);
  int (*post_recv)(Qp* qp, RecvWr* wr, RecvWr** bad_wr);
  uint8_t pad2[256 - 216];
};
static_assert(sizeof(ContextOps) == 256);
static_assert(offsetof(ContextOps, poll_cq) == 88);
static_assert(offsetof(ContextOps, post_send) == 200);
static_assert(offsetof(ContextOps, post_recv) == 208);

struct Context {
  Device* device;
  ContextOps ops;
  uint8_t pad[336 - 264];
};
static_assert(sizeof(Context) == 336);
static_assert(offsetof(Context, ops) == 8);

struct Mr {
  Context* context;
  Pd* pd;
  void* addr;
  size_t length;
  uint32_t handle;
  uint32_t lkey;
  uint32_t rkey;
  uint32_t pad;
};
static_assert(sizeof(Mr) == 48);
static_assert(offsetof(Mr, lkey) == 36);
static_assert(offsetof(Mr, rkey) == 40);

struct Cq {
  Context* context;
  uint8_t pad[136 - 8];
};
static_assert(sizeof(Cq) == 136);

struct Qp {
  Context* context;
  uint8_t pad0[52 - 8];
  uint32_t qp_num;
  uint8_t pad1[168 - 56];
};
static_assert(sizeof(Qp) == 168);
static_assert(offsetof(Qp, qp_num) == 52);

struct PortAttr {
  int state;
  int max_mtu;
  int active_mtu;
  uint8_t pad0[34 - 12];
  uint16_t lid;
  uint8_t pad1[46 - 36];
  uint8_t link_layer;
  uint8_t pad2[56 - 47];
};
static_assert(sizeof(PortAttr) == 56);
static_assert(offsetof(PortAttr, active_mtu) == 8);
static_assert(offsetof(PortAttr, lid) == 34);
static_assert(offsetof(PortAttr, link_layer) == 46);

struct QpCap {
  uint32_t max_send_wr;
  uint32_t max_recv_wr;
  uint32_t max_send_sge;
  uint32_t max_recv_sge;
  uint32_t max_inline_data;
};
static_assert(sizeof(QpCap) == 20);

struct QpInitAttr {
  void* qp_context;
  Cq* send_cq;
  Cq* recv_cq;
  void* srq;
  QpCap cap;
  int qp_type;
  int sq_sig_all;
  int pad;
};
static_assert(sizeof(QpInitAttr) == 64);
static_assert(offsetof(QpInitAttr, cap) == 32);
static_assert(offsetof(QpInitAttr, qp_type) == 52);
static_assert(offsetof(QpInitAttr, sq_sig_all) == 56);

struct GlobalRoute {
  Gid dgid;
  uint32_t flow_label;
  uint8_t sgid_index;
  uint8_t hop_limit;
  uint8_t traffic_class;
  uint8_t pad;
};
static_assert(sizeof(GlobalRoute) == 24);
static_assert(offsetof(GlobalRoute, sgid_index) == 20);
static_assert(offsetof(GlobalRoute, hop_limit) == 21);

struct AhAttr {
  GlobalRoute grh;
  uint16_t dlid;
  uint8_t sl;
  uint8_t src_path_bits;
  uint8_t static_rate;
  uint8_t is_global;
  uint8_t port_num;
  uint8_t pad;
};
static_assert(sizeof(AhAttr) == 32);
static_assert(offsetof(AhAttr, dlid) == 24);
static_assert(offsetof(AhAttr, is_global) == 29);
static_assert(offsetof(AhAttr, port_num) == 30);

struct QpAttr {
  int qp_state;
  int cur_qp_state;
  int path_mtu;
  int path_mig_state;
  uint32_t qkey;
  uint32_t rq_psn;
  uint32_t sq_psn;
  uint32_t dest_qp_num;
  unsigned int qp_access_flags;
  QpCap cap;
  AhAttr ah_attr;
  AhAttr alt_ah_attr;
  uint16_t pkey_index;
  uint16_t alt_pkey_index;
  uint8_t en_sqd_async_notify;
  uint8_t sq_draining;
  uint8_t max_rd_atomic;
  uint8_t max_dest_rd_atomic;
  uint8_t min_rnr_timer;
  uint8_t port_num;
  uint8_t timeout;
  uint8_t retry_cnt;
  uint8_t rnr_retry;
  uint8_t alt_port_num;
  uint8_t alt_timeout;
  uint8_t pad0;
  uint32_t rate_limit;
  uint32_t pad1;
};
static_assert(sizeof(QpAttr) == 144);
static_assert(offsetof(QpAttr, ah_attr) == 56);
static_assert(offsetof(QpAttr, pkey_index) == 120);
static_assert(offsetof(QpAttr, max_rd_atomic) == 126);
static_assert(offsetof(QpAttr, port_num) == 129);
static_assert(offsetof(QpAttr, rnr_retry) == 132);

struct Api {
  void* lib = nullptr;
  Device** (*get_device_list)(int* num_devices) = nullptr;
  void (*free_device_list)(Device** list) = nullptr;
  const char* (*get_device_name)(Device* device) = nullptr;
  Context* (*open_device)(Device* device) = nullptr;
  int (*close_device)(Context* context) = nullptr;
  Pd* (*alloc_pd)(Context* context) = nullptr;
  int (*dealloc_pd)(Pd* pd) = nullptr;
  Mr* (*reg_mr)(Pd* pd, void* addr, size_t length, int access) = nullptr;
  Mr* (*reg_mr_iova2)(Pd* pd, void* addr, size_t length, uint64_t iova,
                      unsigned int access) = nullptr;
  int (*dereg_mr)(Mr* mr) = nullptr;
  Cq* (*create_cq)(Context* context, int cqe, void* cq_context, void* channel,
                   int comp_vector) = nullptr;
  int (*destroy_cq)(Cq* cq) = nullptr;
  Qp* (*create_qp)(Pd* pd, QpInitAttr* qp_init_attr) = nullptr;
  int (*destroy_qp)(Qp* qp) = nullptr;
  int (*modify_qp)(Qp* qp, QpAttr* attr, int attr_mask) = nullptr;
  int (*query_gid)(Context* context, uint8_t port_num, int index,
                   Gid* gid) = nullptr;
  int (*query_port)(Context* context, uint8_t port_num,
                    PortAttr* port_attr) = nullptr;

  static const Api& get() {
    static Api api = load();
    return api;
  }

  bool ok() const { return lib != nullptr; }

 private:
  static Api load() {
    Api a;
    a.lib = dlopen("libibverbs.so.1", RTLD_LAZY | RTLD_LOCAL);
    if (!a.lib) a.lib = dlopen("libibverbs.so", RTLD_LAZY | RTLD_LOCAL);
    if (!a.lib) return a;
    auto sym = [&](auto& fn, const char* name) -> bool {
      fn = reinterpret_cast<std::remove_reference_t<decltype(fn)>>(
          dlsym(a.lib, name));
      return fn != nullptr;
    };
    bool ok = sym(a.get_device_list, "ibv_get_device_list") &&
              sym(a.free_device_list, "ibv_free_device_list") &&
              sym(a.get_device_name, "ibv_get_device_name") &&
              sym(a.open_device, "ibv_open_device") &&
              sym(a.close_device, "ibv_close_device") &&
              sym(a.alloc_pd, "ibv_alloc_pd") &&
              sym(a.dealloc_pd, "ibv_dealloc_pd") &&
              sym(a.reg_mr, "ibv_reg_mr") && sym(a.dereg_mr, "ibv_dereg_mr") &&
              sym(a.create_cq, "ibv_create_cq") &&
              sym(a.destroy_cq, "ibv_destroy_cq") &&
              sym(a.create_qp, "ibv_create_qp") &&
              sym(a.destroy_qp, "ibv_destroy_qp") &&
              sym(a.modify_qp, "ibv_modify_qp") &&
              sym(a.query_gid, "ibv_query_gid") &&
              sym(a.query_port, "ibv_query_port");
    // Optional for relaxed ordering support on rdma-core >= 30.
    sym(a.reg_mr_iova2, "ibv_reg_mr_iova2");
    if (!ok) {
      dlclose(a.lib);
      a.lib = nullptr;
    }
    return a;
  }
};

inline int poll_cq(Cq* cq, int n, Wc* wc) {
  return cq->context->ops.poll_cq(cq, n, wc);
}
inline int post_send(Qp* qp, SendWr* wr, SendWr** bad) {
  return qp->context->ops.post_send(qp, wr, bad);
}
inline int post_recv(Qp* qp, RecvWr* wr, RecvWr** bad) {
  return qp->context->ops.post_recv(qp, wr, bad);
}

}  // namespace ibv

constexpr uint32_t kSlots = 4;
constexpr uint32_t kSlotMask = kSlots - 1;
constexpr uint32_t kRqDepth = 256;
constexpr uint32_t kSqDepth = 256;
constexpr uint32_t kSqSigInterval = 32;
constexpr uint32_t kMaxChannels = 8;
constexpr uint32_t kHandshakeMagic = 0x56554D41u;  // "VUMA"

struct alignas(64) TxDesc {
  uint64_t seq;
  uint32_t nbytes;
  uint32_t pad;
};

struct alignas(64) SyncState {
  TxDesc tx[kSlots];
  alignas(64) uint64_t rx_seq;
  alignas(64) uint64_t gpu_seq;
};

struct RailWireMeta {
  uint32_t qpn;
  uint16_t lid;
  uint16_t pad;
  uint8_t gid[16];
  uint32_t recv_rkey;
  uint32_t pad2;
  uint64_t recv_addr;
};

struct HandshakeMeta {
  uint32_t magic;
  uint32_t num_channels;
  RailWireMeta channels[kMaxChannels];
};

struct Rail {
  ibv::Context* ctx = nullptr;
  ibv::Pd* pd = nullptr;
  ibv::Cq* scq = nullptr;
  ibv::Cq* rcq = nullptr;
  ibv::Qp* qp = nullptr;
  ibv::Mr* send_mr = nullptr;
  ibv::Mr* recv_mr = nullptr;
  int active_mtu = 3;  // 1024 default
  int gid_index = 3;
  uint8_t link_layer = ibv::kLinkLayerEthernet;
  ibv::Gid local_gid{};
  uint16_t local_lid = 0;
  uint32_t peer_qpn = 0;
  uint32_t peer_rkey = 0;
  uint64_t peer_addr = 0;
  uint32_t sq_unsignaled = 0;
  uint32_t sq_pending_sig = 0;
  uint32_t rq_posted = 0;
  uint32_t max_inline = 0;
  uint64_t rx_seen = 0;
  bool owns_dev = true;

  static ibv::Mr* reg_mr_compat(const ibv::Api& api, ibv::Pd* pd, void* buf,
                                size_t bytes, int access) {
    if (api.reg_mr_iova2 && (access & ibv::kAccessRelaxedOrdering)) {
      ibv::Mr* mr = api.reg_mr_iova2(pd, buf, bytes,
                                     reinterpret_cast<uint64_t>(buf), access);
      if (mr) return mr;
      access &= ~ibv::kAccessRelaxedOrdering;
    }
    return api.reg_mr(pd, buf, bytes, access & ~ibv::kAccessRelaxedOrdering);
  }

  void open(const std::string& name, int gid_idx, void* send_buf,
            void* recv_buf, size_t buf_bytes, Rail* share_from = nullptr) {
    try {
      open_impl(name, gid_idx, send_buf, recv_buf, buf_bytes, share_from);
    } catch (...) {
      close();
      throw;
    }
  }

  void open_impl(const std::string& name, int gid_idx, void* send_buf,
                 void* recv_buf, size_t buf_bytes, Rail* share_from) {
    const auto& api = ibv::Api::get();
    if (!api.ok()) throw std::runtime_error("libibverbs.so.1 not available");
    gid_index = gid_idx;
    if (share_from != nullptr) {
      owns_dev = false;
      ctx = share_from->ctx;
      pd = share_from->pd;
      send_mr = share_from->send_mr;
      recv_mr = share_from->recv_mr;
      active_mtu = share_from->active_mtu;
      link_layer = share_from->link_layer;
      local_gid = share_from->local_gid;
      local_lid = share_from->local_lid;
    } else {
      owns_dev = true;
      int num_devs = 0;
      ibv::Device** list = api.get_device_list(&num_devs);
      if (!list) throw std::runtime_error("ibv_get_device_list failed");
      ibv::Device* dev = nullptr;
      for (int i = 0; i < num_devs; ++i) {
        if (name == api.get_device_name(list[i])) {
          dev = list[i];
          break;
        }
      }
      if (!dev) {
        api.free_device_list(list);
        throw std::runtime_error("RDMA device not found: " + name);
      }
      ctx = api.open_device(dev);
      api.free_device_list(list);
      if (!ctx) throw std::runtime_error("ibv_open_device failed: " + name);

      ibv::PortAttr port_attr{};
      if (api.query_port(ctx, 1, &port_attr) != 0 ||
          port_attr.state != ibv::kPortActive) {
        throw std::runtime_error("RDMA port 1 not active on " + name);
      }
      active_mtu = port_attr.active_mtu;
      link_layer = port_attr.link_layer;
      local_lid = port_attr.lid;
      if (link_layer == ibv::kLinkLayerEthernet) {
        if (api.query_gid(ctx, 1, gid_index, &local_gid) != 0) {
          throw std::runtime_error("ibv_query_gid failed on " + name);
        }
      }
      pd = api.alloc_pd(ctx);
      if (!pd) throw std::runtime_error("ibv_alloc_pd failed");

      int access = ibv::kAccessLocalWrite | ibv::kAccessRemoteWrite |
                   ibv::kAccessRelaxedOrdering;
      send_mr = reg_mr_compat(api, pd, send_buf, buf_bytes, access);
      recv_mr = reg_mr_compat(api, pd, recv_buf, buf_bytes, access);
      if (!send_mr || !recv_mr) {
        throw std::runtime_error("ibv_reg_mr failed on " + name);
      }
    }

    scq = api.create_cq(ctx, kSqDepth, nullptr, nullptr, 0);
    rcq = api.create_cq(ctx, kRqDepth, nullptr, nullptr, 0);
    if (!scq || !rcq) throw std::runtime_error("ibv_create_cq failed");

    ibv::QpInitAttr init_attr{};
    init_attr.send_cq = scq;
    init_attr.recv_cq = rcq;
    init_attr.qp_type = ibv::kQpTypeRC;
    init_attr.sq_sig_all = 0;
    init_attr.cap.max_send_wr = kSqDepth;
    init_attr.cap.max_recv_wr = kRqDepth;
    init_attr.cap.max_send_sge = 1;
    init_attr.cap.max_recv_sge = 1;
    init_attr.cap.max_inline_data = 256;
    qp = api.create_qp(pd, &init_attr);
    if (!qp) {
      init_attr.cap.max_inline_data = 0;
      qp = api.create_qp(pd, &init_attr);
    }
    if (!qp) throw std::runtime_error("ibv_create_qp failed");
    max_inline = init_attr.cap.max_inline_data;

    ibv::QpAttr attr{};
    attr.qp_state = ibv::kQpsInit;
    attr.pkey_index = 0;
    attr.port_num = 1;
    attr.qp_access_flags = ibv::kAccessLocalWrite | ibv::kAccessRemoteWrite;
    int mask =
        ibv::kQpState | ibv::kQpPkeyIndex | ibv::kQpPort | ibv::kQpAccessFlags;
    if (api.modify_qp(qp, &attr, mask) != 0) {
      throw std::runtime_error("ibv_modify_qp INIT failed");
    }
  }

  RailWireMeta local_meta(void* recv_buf) const {
    RailWireMeta m{};
    m.qpn = qp->qp_num;
    m.lid = local_lid;
    std::memcpy(m.gid, local_gid.raw, 16);
    m.recv_rkey = recv_mr->rkey;
    m.recv_addr = reinterpret_cast<uint64_t>(recv_buf);
    return m;
  }

  void connect(const RailWireMeta& peer) {
    const auto& api = ibv::Api::get();
    peer_qpn = peer.qpn;
    peer_rkey = peer.recv_rkey;
    peer_addr = peer.recv_addr;

    ibv::QpAttr rtr{};
    rtr.qp_state = ibv::kQpsRtr;
    rtr.path_mtu = active_mtu;
    rtr.dest_qp_num = peer.qpn;
    rtr.rq_psn = 0;
    rtr.max_dest_rd_atomic = 1;
    rtr.min_rnr_timer = 12;
    rtr.ah_attr.port_num = 1;
    rtr.ah_attr.sl = 0;
    if (link_layer == ibv::kLinkLayerEthernet) {
      rtr.ah_attr.is_global = 1;
      rtr.ah_attr.grh.hop_limit = 64;
      rtr.ah_attr.grh.sgid_index = static_cast<uint8_t>(gid_index);
      std::memcpy(rtr.ah_attr.grh.dgid.raw, peer.gid, 16);
    } else {
      rtr.ah_attr.is_global = 0;
      rtr.ah_attr.dlid = peer.lid;
    }
    int rtr_mask = ibv::kQpState | ibv::kQpAv | ibv::kQpPathMtu |
                   ibv::kQpDestQpn | ibv::kQpRqPsn | ibv::kQpMaxDestRdAtomic |
                   ibv::kQpMinRnrTimer;
    if (api.modify_qp(qp, &rtr, rtr_mask) != 0) {
      throw std::runtime_error("ibv_modify_qp RTR failed");
    }

    ibv::QpAttr rts{};
    rts.qp_state = ibv::kQpsRts;
    rts.timeout = 14;
    rts.retry_cnt = 7;
    rts.rnr_retry = 7;
    rts.sq_psn = 0;
    rts.max_rd_atomic = 1;
    int rts_mask = ibv::kQpState | ibv::kQpTimeout | ibv::kQpRetryCnt |
                   ibv::kQpRnrRetry | ibv::kQpSqPsn | ibv::kQpMaxQpRdAtomic;
    if (api.modify_qp(qp, &rts, rts_mask) != 0) {
      throw std::runtime_error("ibv_modify_qp RTS failed");
    }
    replenish_rq(kRqDepth);
  }

  void replenish_rq(uint32_t target) {
    while (rq_posted < target) {
      ibv::RecvWr wr{};
      ibv::RecvWr* bad = nullptr;
      wr.wr_id = rq_posted;
      if (ibv::post_recv(qp, &wr, &bad) != 0) {
        throw std::runtime_error("ibv_post_recv failed");
      }
      ++rq_posted;
    }
  }

  void post_write_imm(uint64_t local_addr, size_t remote_offset,
                      uint32_t nbytes, uint32_t imm_host) {
    if (sq_pending_sig >= 4) {
      do {
        ibv::Wc wc[8];
        int n = ibv::poll_cq(scq, 8, wc);
        if (n < 0) {
          throw std::runtime_error("ibv_poll_cq(SCQ) failed");
        }
        for (int i = 0; i < n; ++i) {
          if (wc[i].status != ibv::kWcSuccess) {
            throw std::runtime_error("RDMA SQ completion error");
          }
          --sq_pending_sig;
        }
      } while (sq_pending_sig >= 12);
    }
    ibv::Sge sge{};
    sge.addr = local_addr;
    sge.length = nbytes;
    sge.lkey = send_mr->lkey;

    ibv::SendWr wr{};
    wr.wr_id = imm_host;
    wr.sg_list = &sge;
    wr.num_sge = 1;
    wr.opcode = ibv::kWrRdmaWriteWithImm;
    wr.imm_data = htonl(imm_host);
    wr.rdma.remote_addr = peer_addr + remote_offset;
    wr.rdma.rkey = peer_rkey;
    wr.send_flags = (nbytes <= max_inline)
                        ? static_cast<unsigned int>(ibv::kSendInline)
                        : 0u;
    if (++sq_unsignaled >= kSqSigInterval) {
      wr.send_flags |= static_cast<unsigned int>(ibv::kSendSignaled);
      sq_unsignaled = 0;
      ++sq_pending_sig;
    }
    ibv::SendWr* bad = nullptr;
    if (ibv::post_send(qp, &wr, &bad) != 0) {
      throw std::runtime_error("ibv_post_send failed");
    }
  }

  void close() {
    const auto& api = ibv::Api::get();
    if (!api.ok()) return;
    if (qp) {
      api.destroy_qp(qp);
      qp = nullptr;
    }
    if (scq) {
      api.destroy_cq(scq);
      scq = nullptr;
    }
    if (rcq) {
      api.destroy_cq(rcq);
      rcq = nullptr;
    }
    if (owns_dev) {
      if (send_mr) api.dereg_mr(send_mr);
      if (recv_mr) api.dereg_mr(recv_mr);
      if (pd) api.dealloc_pd(pd);
      if (ctx) api.close_device(ctx);
    }
    send_mr = recv_mr = nullptr;
    pd = nullptr;
    ctx = nullptr;
  }
};

// ---------------- GPU Device Helpers & Kernels ----------------

__device__ __forceinline__ void st_release_sys_u64(uint64_t* ptr,
                                                   uint64_t val) {
  asm volatile("st.release.sys.global.u64 [%0], %1;" ::"l"(ptr), "l"(val)
               : "memory");
}

__device__ __forceinline__ uint64_t ld_acquire_sys_u64(const uint64_t* ptr) {
  uint64_t val;
  asm volatile("ld.acquire.sys.global.u64 %0, [%1];"
               : "=l"(val)
               : "l"(ptr)
               : "memory");
  return val;
}

__device__ __forceinline__ uint4 ld_cv_u4(const uint4* ptr) {
  uint4 v;
  asm volatile("ld.global.cv.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(ptr));
  return v;
}

__device__ __forceinline__ uint8_t ld_cv_u8(const uint8_t* ptr) {
  uint32_t v;
  asm volatile("ld.global.cv.u8 %0, [%1];" : "=r"(v) : "l"(ptr));
  return static_cast<uint8_t>(v);
}

template <typename T>
__device__ __forceinline__ uint4 reduce_u4(uint4 a, uint4 b);

template <>
__device__ __forceinline__ uint4 reduce_u4<__nv_bfloat16>(uint4 a, uint4 b) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  auto add2 = [](uint32_t x, uint32_t y) -> uint32_t {
    float2 af =
        __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&x));
    float2 bf =
        __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&y));
    __nv_bfloat162 c = __floats2bfloat162_rn(af.x + bf.x, af.y + bf.y);
    return *reinterpret_cast<const uint32_t*>(&c);
  };
  return make_uint4(add2(a.x, b.x), add2(a.y, b.y), add2(a.z, b.z),
                    add2(a.w, b.w));
#else
  __trap();
  return a;
#endif
}

template <>
__device__ __forceinline__ uint4 reduce_u4<__half>(uint4 a, uint4 b) {
  auto add2 = [](uint32_t x, uint32_t y) -> uint32_t {
    float2 af = __half22float2(*reinterpret_cast<const __half2*>(&x));
    float2 bf = __half22float2(*reinterpret_cast<const __half2*>(&y));
    __half2 c = __floats2half2_rn(af.x + bf.x, af.y + bf.y);
    return *reinterpret_cast<const uint32_t*>(&c);
  };
  return make_uint4(add2(a.x, b.x), add2(a.y, b.y), add2(a.z, b.z),
                    add2(a.w, b.w));
}

template <>
__device__ __forceinline__ uint4 reduce_u4<float>(uint4 a, uint4 b) {
  float4 af = *reinterpret_cast<const float4*>(&a);
  float4 bf = *reinterpret_cast<const float4*>(&b);
  float4 cf = make_float4(af.x + bf.x, af.y + bf.y, af.z + bf.z, af.w + bf.w);
  return *reinterpret_cast<const uint4*>(&cf);
}

__global__ void k_copy_and_signal_1cta(const uint8_t* __restrict__ src,
                                       uint8_t* __restrict__ send_base,
                                       size_t slot_stride, uint32_t nbytes,
                                       SyncState* __restrict__ sync) {
  uint64_t seq = sync->gpu_seq + 1;
  uint32_t slot = static_cast<uint32_t>(seq & kSlotMask);
  uint8_t* dst = send_base + static_cast<size_t>(slot) * slot_stride;
  bool aligned16 = ((reinterpret_cast<uintptr_t>(src) & 15u) == 0);
  if (aligned16) {
    uint32_t nvec = nbytes >> 4;
    const uint4* s4 = reinterpret_cast<const uint4*>(src);
    uint4* d4 = reinterpret_cast<uint4*>(dst);
    for (uint32_t i = threadIdx.x; i < nvec; i += blockDim.x) {
      d4[i] = s4[i];
    }
    for (uint32_t i = (nvec << 4) + threadIdx.x; i < nbytes; i += blockDim.x) {
      dst[i] = src[i];
    }
  } else {
    for (uint32_t i = threadIdx.x; i < nbytes; i += blockDim.x) {
      dst[i] = src[i];
    }
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    sync->tx[slot].nbytes = nbytes;
    sync->gpu_seq = seq;
    __threadfence_system();
    st_release_sys_u64(&sync->tx[slot].seq, seq);
  }
}

__global__ void k_copy_grid(const uint8_t* __restrict__ src,
                            uint8_t* __restrict__ send_base, size_t slot_stride,
                            uint32_t nbytes,
                            const SyncState* __restrict__ sync) {
  uint64_t seq = sync->gpu_seq + 1;
  uint32_t slot = static_cast<uint32_t>(seq & kSlotMask);
  uint8_t* dst = send_base + static_cast<size_t>(slot) * slot_stride;
  uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
  uint32_t stride = gridDim.x * blockDim.x;
  bool aligned16 = ((reinterpret_cast<uintptr_t>(src) & 15u) == 0);
  if (aligned16) {
    uint32_t nvec = nbytes >> 4;
    const uint4* s4 = reinterpret_cast<const uint4*>(src);
    uint4* d4 = reinterpret_cast<uint4*>(dst);
    for (uint32_t i = tid; i < nvec; i += stride) {
      d4[i] = s4[i];
    }
    for (uint32_t i = (nvec << 4) + tid; i < nbytes; i += stride) {
      dst[i] = src[i];
    }
  } else {
    for (uint32_t i = tid; i < nbytes; i += stride) {
      dst[i] = src[i];
    }
  }
}

__global__ void k_signal_only(uint32_t nbytes, SyncState* __restrict__ sync) {
  uint64_t seq = sync->gpu_seq + 1;
  uint32_t slot = static_cast<uint32_t>(seq & kSlotMask);
  sync->tx[slot].nbytes = nbytes;
  sync->gpu_seq = seq;
  __threadfence_system();
  st_release_sys_u64(&sync->tx[slot].seq, seq);
}

__device__ __forceinline__ void gpu_pause() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
  asm volatile("nanosleep.u32 64;");
#endif
}

__global__ void k_wait_only(const SyncState* __restrict__ sync) {
  uint64_t seq = sync->gpu_seq;
  while (ld_acquire_sys_u64(&sync->rx_seq) < seq) {
    gpu_pause();
  }
}

template <typename T>
__global__ void k_wait_reduce_1cta(const uint8_t* __restrict__ local_src,
                                   const uint8_t* __restrict__ recv_base,
                                   size_t slot_stride,
                                   uint8_t* __restrict__ out, uint32_t nbytes,
                                   const SyncState* __restrict__ sync) {
  uint64_t seq = sync->gpu_seq;
  if (threadIdx.x == 0) {
    while (ld_acquire_sys_u64(&sync->rx_seq) < seq) {
      gpu_pause();
    }
  }
  __syncthreads();
  uint32_t slot = static_cast<uint32_t>(seq & kSlotMask);
  const uint4* s4 = reinterpret_cast<const uint4*>(local_src);
  const uint4* r4 = reinterpret_cast<const uint4*>(
      recv_base + static_cast<size_t>(slot) * slot_stride);
  uint4* o4 = reinterpret_cast<uint4*>(out);
  uint32_t nvec = nbytes >> 4;
  for (uint32_t i = threadIdx.x; i < nvec; i += blockDim.x) {
    o4[i] = reduce_u4<T>(s4[i], ld_cv_u4(r4 + i));
  }
}

template <typename T>
__global__ void k_reduce_grid(const uint8_t* __restrict__ local_src,
                              const uint8_t* __restrict__ recv_base,
                              size_t slot_stride, uint8_t* __restrict__ out,
                              uint32_t nbytes,
                              const SyncState* __restrict__ sync) {
  uint32_t slot = static_cast<uint32_t>(sync->gpu_seq & kSlotMask);
  const uint4* s4 = reinterpret_cast<const uint4*>(local_src);
  const uint4* r4 = reinterpret_cast<const uint4*>(
      recv_base + static_cast<size_t>(slot) * slot_stride);
  uint4* o4 = reinterpret_cast<uint4*>(out);
  uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
  uint32_t stride = gridDim.x * blockDim.x;
  uint32_t nvec = nbytes >> 4;
  for (uint32_t i = tid; i < nvec; i += stride) {
    o4[i] = reduce_u4<T>(s4[i], ld_cv_u4(r4 + i));
  }
}

__global__ void k_wait_all_gather_1cta(const uint8_t* __restrict__ local_src,
                                       const uint8_t* __restrict__ recv_base,
                                       size_t slot_stride,
                                       uint8_t* __restrict__ out,
                                       uint32_t nbytes, int rank,
                                       const SyncState* __restrict__ sync) {
  uint8_t* dst_local = out + static_cast<size_t>(rank) * nbytes;
  uint8_t* dst_peer = out + static_cast<size_t>(1 - rank) * nbytes;
  bool local_aligned16 = (((reinterpret_cast<uintptr_t>(local_src) |
                            reinterpret_cast<uintptr_t>(dst_local)) &
                           15u) == 0);
  // Copy local shard to output while waiting for peer RDMA write.
  if (local_aligned16) {
    uint32_t nvec = nbytes >> 4;
    const uint4* s4 = reinterpret_cast<const uint4*>(local_src);
    uint4* dl4 = reinterpret_cast<uint4*>(dst_local);
    for (uint32_t i = threadIdx.x; i < nvec; i += blockDim.x) {
      dl4[i] = s4[i];
    }
    for (uint32_t i = (nvec << 4) + threadIdx.x; i < nbytes; i += blockDim.x) {
      dst_local[i] = local_src[i];
    }
  } else {
    for (uint32_t i = threadIdx.x; i < nbytes; i += blockDim.x) {
      dst_local[i] = local_src[i];
    }
  }
  uint64_t seq = sync->gpu_seq;
  if (threadIdx.x == 0) {
    while (ld_acquire_sys_u64(&sync->rx_seq) < seq) {
      gpu_pause();
    }
  }
  __syncthreads();
  uint32_t slot = static_cast<uint32_t>(seq & kSlotMask);
  const uint8_t* recv_ptr = recv_base + static_cast<size_t>(slot) * slot_stride;
  bool peer_aligned16 = ((reinterpret_cast<uintptr_t>(dst_peer) & 15u) == 0);
  if (peer_aligned16) {
    uint32_t nvec = nbytes >> 4;
    const uint4* r4 = reinterpret_cast<const uint4*>(recv_ptr);
    uint4* dp4 = reinterpret_cast<uint4*>(dst_peer);
    for (uint32_t i = threadIdx.x; i < nvec; i += blockDim.x) {
      dp4[i] = ld_cv_u4(r4 + i);
    }
    for (uint32_t i = (nvec << 4) + threadIdx.x; i < nbytes; i += blockDim.x) {
      dst_peer[i] = ld_cv_u8(recv_ptr + i);
    }
  } else {
    for (uint32_t i = threadIdx.x; i < nbytes; i += blockDim.x) {
      dst_peer[i] = ld_cv_u8(recv_ptr + i);
    }
  }
}

__global__ void k_all_gather_grid(const uint8_t* __restrict__ local_src,
                                  const uint8_t* __restrict__ recv_base,
                                  size_t slot_stride, uint8_t* __restrict__ out,
                                  uint32_t nbytes, int rank,
                                  const SyncState* __restrict__ sync) {
  uint32_t slot = static_cast<uint32_t>(sync->gpu_seq & kSlotMask);
  uint8_t* dst_local = out + static_cast<size_t>(rank) * nbytes;
  uint8_t* dst_peer = out + static_cast<size_t>(1 - rank) * nbytes;
  const uint8_t* recv_ptr = recv_base + static_cast<size_t>(slot) * slot_stride;
  uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
  uint32_t stride = gridDim.x * blockDim.x;
  bool both_aligned16 = (((reinterpret_cast<uintptr_t>(local_src) |
                           reinterpret_cast<uintptr_t>(dst_local) |
                           reinterpret_cast<uintptr_t>(dst_peer)) &
                          15u) == 0);
  if (both_aligned16) {
    uint32_t nvec = nbytes >> 4;
    const uint4* s4 = reinterpret_cast<const uint4*>(local_src);
    const uint4* r4 = reinterpret_cast<const uint4*>(recv_ptr);
    uint4* dl4 = reinterpret_cast<uint4*>(dst_local);
    uint4* dp4 = reinterpret_cast<uint4*>(dst_peer);
    for (uint32_t i = tid; i < nvec; i += stride) {
      dl4[i] = s4[i];
      dp4[i] = ld_cv_u4(r4 + i);
    }
    for (uint32_t i = (nvec << 4) + tid; i < nbytes; i += stride) {
      dst_local[i] = local_src[i];
      dst_peer[i] = ld_cv_u8(recv_ptr + i);
    }
  } else {
    for (uint32_t i = tid; i < nbytes; i += stride) {
      dst_local[i] = local_src[i];
      dst_peer[i] = ld_cv_u8(recv_ptr + i);
    }
  }
}

class UmaRdmaComm {
 public:
  UmaRdmaComm(int rank, const std::vector<std::string>& hca_names,
              int gid_index, size_t max_bytes, uint32_t multi_channel_threshold,
              int cpu_core, int qps_per_rail)
      : rank_(rank),
        slot_stride_((max_bytes + 4095) & ~size_t(4095)),
        multi_threshold_(multi_channel_threshold),
        cpu_core_(cpu_core) {
    if (rank != 0 && rank != 1) {
      throw std::runtime_error("UmaRdmaComm supports world_size == 2 only");
    }
    if (hca_names.empty() || qps_per_rail < 1 ||
        hca_names.size() * qps_per_rail > kMaxChannels) {
      throw std::runtime_error("invalid hca_names / qps_per_rail");
    }
    num_rails_ = static_cast<uint32_t>(hca_names.size());
    qps_per_rail_ = static_cast<uint32_t>(qps_per_rail);
    num_channels_ = num_rails_ * qps_per_rail_;

    size_t data_bytes = slot_stride_ * kSlots;
    auto alloc_mapped = [](void** host_ptr, void** dev_ptr, size_t bytes) {
      if (cudaHostAlloc(host_ptr, bytes, cudaHostAllocMapped) != cudaSuccess) {
        throw std::runtime_error("cudaHostAlloc(Mapped) failed");
      }
      std::memset(*host_ptr, 0, bytes);
      if (cudaHostGetDevicePointer(dev_ptr, *host_ptr, 0) != cudaSuccess) {
        throw std::runtime_error("cudaHostGetDevicePointer failed");
      }
    };
    try {
      alloc_mapped(reinterpret_cast<void**>(&send_host_),
                   reinterpret_cast<void**>(&send_dev_), data_bytes);
      alloc_mapped(reinterpret_cast<void**>(&recv_host_),
                   reinterpret_cast<void**>(&recv_dev_), data_bytes);
      alloc_mapped(reinterpret_cast<void**>(&sync_host_),
                   reinterpret_cast<void**>(&sync_dev_), sizeof(SyncState));

      for (uint32_t q = 0; q < qps_per_rail_; ++q) {
        for (uint32_t r = 0; r < num_rails_; ++r) {
          uint32_t ch = q * num_rails_ + r;
          Rail* share = (q == 0) ? nullptr : &channels_[r];
          channels_[ch].open(hca_names[r], gid_index, send_host_, recv_host_,
                             data_bytes, share);
        }
      }
    } catch (...) {
      close();
      throw;
    }
  }

  ~UmaRdmaComm() { close(); }

  std::string local_handshake() const {
    HandshakeMeta meta{};
    meta.magic = kHandshakeMagic;
    meta.num_channels = num_channels_;
    for (uint32_t ch = 0; ch < num_channels_; ++ch) {
      meta.channels[ch] = channels_[ch].local_meta(recv_host_);
    }
    return std::string(reinterpret_cast<const char*>(&meta), sizeof(meta));
  }

  void connect(const std::string& peer_bytes) {
    if (peer_bytes.size() != sizeof(HandshakeMeta)) {
      throw std::runtime_error("invalid UmaRdma handshake size");
    }
    HandshakeMeta peer{};
    std::memcpy(&peer, peer_bytes.data(), sizeof(peer));
    if (peer.magic != kHandshakeMagic || peer.num_channels != num_channels_) {
      throw std::runtime_error("mismatched UmaRdma peer handshake");
    }
    for (uint32_t ch = 0; ch < num_channels_; ++ch) {
      channels_[ch].connect(peer.channels[ch]);
    }
    running_.store(true, std::memory_order_release);
    proxy_thread_ = std::thread([this]() {
      try {
        proxy_loop();
      } catch (const std::exception& e) {
        fprintf(stderr, "UmaRdma proxy error: %s\n", e.what());
      }
    });
  }

  void close() {
    if (running_.exchange(false, std::memory_order_acq_rel)) {
      if (proxy_thread_.joinable()) proxy_thread_.join();
    }
    for (int ch = static_cast<int>(num_channels_) - 1; ch >= 0; --ch) {
      channels_[ch].close();
    }
    if (send_host_) {
      cudaFreeHost(send_host_);
      send_host_ = send_dev_ = nullptr;
    }
    if (recv_host_) {
      cudaFreeHost(recv_host_);
      recv_host_ = recv_dev_ = nullptr;
    }
    if (sync_host_) {
      cudaFreeHost(sync_host_);
      sync_host_ = sync_dev_ = nullptr;
    }
  }

  size_t max_bytes() const { return slot_stride_; }

  template <typename T>
  void all_reduce(const void* inp, void* out, uint32_t nbytes,
                  cudaStream_t stream) {
    const auto* src = reinterpret_cast<const uint8_t*>(inp);
    auto* dst = reinterpret_cast<uint8_t*>(out);
    if (nbytes <= 40960) {
      k_copy_and_signal_1cta<<<1, 512, 0, stream>>>(
          src, send_dev_, slot_stride_, nbytes, sync_dev_);
      k_wait_reduce_1cta<T><<<1, 512, 0, stream>>>(src, recv_dev_, slot_stride_,
                                                   dst, nbytes, sync_dev_);
    } else {
      uint32_t blocks = std::min<uint32_t>(64, ((nbytes >> 4) + 255) / 256);
      k_copy_grid<<<blocks, 256, 0, stream>>>(src, send_dev_, slot_stride_,
                                              nbytes, sync_dev_);
      k_signal_only<<<1, 1, 0, stream>>>(nbytes, sync_dev_);
      k_wait_only<<<1, 1, 0, stream>>>(sync_dev_);
      k_reduce_grid<T><<<blocks, 256, 0, stream>>>(src, recv_dev_, slot_stride_,
                                                   dst, nbytes, sync_dev_);
    }
  }

  void all_gather(const void* inp, void* out, uint32_t nbytes,
                  cudaStream_t stream) {
    const auto* src = reinterpret_cast<const uint8_t*>(inp);
    auto* dst = reinterpret_cast<uint8_t*>(out);
    if (nbytes <= 40960) {
      k_copy_and_signal_1cta<<<1, 512, 0, stream>>>(
          src, send_dev_, slot_stride_, nbytes, sync_dev_);
      k_wait_all_gather_1cta<<<1, 512, 0, stream>>>(
          src, recv_dev_, slot_stride_, dst, nbytes, rank_, sync_dev_);
    } else {
      uint32_t blocks = std::min<uint32_t>(64, ((nbytes >> 4) + 255) / 256);
      k_copy_grid<<<blocks, 256, 0, stream>>>(src, send_dev_, slot_stride_,
                                              nbytes, sync_dev_);
      k_signal_only<<<1, 1, 0, stream>>>(nbytes, sync_dev_);
      k_wait_only<<<1, 1, 0, stream>>>(sync_dev_);
      k_all_gather_grid<<<blocks, 256, 0, stream>>>(
          src, recv_dev_, slot_stride_, dst, nbytes, rank_, sync_dev_);
    }
  }

  template <typename T>
  void reduce_scatter(const void* inp, void* out, uint32_t half_bytes,
                      cudaStream_t stream) {
    const auto* base = reinterpret_cast<const uint8_t*>(inp);
    const uint8_t* peer_half =
        base + static_cast<size_t>(1 - rank_) * half_bytes;
    const uint8_t* local_half = base + static_cast<size_t>(rank_) * half_bytes;
    auto* dst = reinterpret_cast<uint8_t*>(out);
    if (half_bytes <= 40960) {
      k_copy_and_signal_1cta<<<1, 512, 0, stream>>>(
          peer_half, send_dev_, slot_stride_, half_bytes, sync_dev_);
      k_wait_reduce_1cta<T><<<1, 512, 0, stream>>>(
          local_half, recv_dev_, slot_stride_, dst, half_bytes, sync_dev_);
    } else {
      uint32_t blocks = std::min<uint32_t>(64, ((half_bytes >> 4) + 255) / 256);
      k_copy_grid<<<blocks, 256, 0, stream>>>(
          peer_half, send_dev_, slot_stride_, half_bytes, sync_dev_);
      k_signal_only<<<1, 1, 0, stream>>>(half_bytes, sync_dev_);
      k_wait_only<<<1, 1, 0, stream>>>(sync_dev_);
      k_reduce_grid<T><<<blocks, 256, 0, stream>>>(
          local_half, recv_dev_, slot_stride_, dst, half_bytes, sync_dev_);
    }
  }

 private:
  void proxy_loop() {
    if (cpu_core_ >= 0 && cpu_core_ < CPU_SETSIZE) {
      cpu_set_t set;
      CPU_ZERO(&set);
      CPU_SET(cpu_core_, &set);
      pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
    }
    uint64_t expected_seq = 1;
    uint32_t idle_spins = 0;
    auto* tx_ptr = sync_host_->tx;
    auto* rx_seq_ptr =
        reinterpret_cast<std::atomic<uint64_t>*>(&sync_host_->rx_seq);

    while (running_.load(std::memory_order_relaxed)) {
      uint32_t slot = static_cast<uint32_t>(expected_seq & kSlotMask);
      auto* slot_seq_ptr =
          reinterpret_cast<std::atomic<uint64_t>*>(&tx_ptr[slot].seq);
      if (slot_seq_ptr->load(std::memory_order_acquire) < expected_seq) {
        if (idle_spins >= 20000000u) {
          timespec ts{0, 50000};
          nanosleep(&ts, nullptr);
        } else {
          ++idle_spins;
        }
        continue;
      }
      idle_spins = 0;
      uint32_t nbytes = tx_ptr[slot].nbytes;
      size_t slot_off = static_cast<size_t>(slot) * slot_stride_;
      uint64_t local_base = reinterpret_cast<uint64_t>(send_host_ + slot_off);
      uint32_t active_ch =
          (nbytes >= multi_threshold_ && nbytes >= num_channels_ * 64u)
              ? num_channels_
              : 1u;
      uint32_t actual_ch = 1;
      if (active_ch == 1) {
        channels_[0].post_write_imm(local_base, slot_off, nbytes,
                                    static_cast<uint32_t>(expected_seq));
      } else {
        uint32_t chunk = (((nbytes + active_ch - 1) / active_ch) + 63u) & ~63u;
        uint32_t off = 0;
        actual_ch = 0;
        for (uint32_t ch = 0; ch < active_ch && off < nbytes; ++ch) {
          uint32_t len = (ch + 1 == active_ch) ? (nbytes - off)
                                               : std::min(chunk, nbytes - off);
          channels_[ch].post_write_imm(local_base + off, slot_off + off, len,
                                       static_cast<uint32_t>(expected_seq));
          off += len;
          ++actual_ch;
        }
      }
      while (true) {
        bool done = true;
        for (uint32_t ch = 0; ch < actual_ch; ++ch) {
          if (channels_[ch].rx_seen < expected_seq) {
            ibv::Wc wc[4];
            int n = ibv::poll_cq(channels_[ch].rcq, 4, wc);
            if (n < 0) {
              fprintf(stderr, "UmaRdma RQ poll error ch=%u\n", ch);
              return;
            }
            for (int i = 0; i < n; ++i) {
              if (wc[i].status != ibv::kWcSuccess) {
                fprintf(stderr, "UmaRdma RQ error ch=%u status=%d\n", ch,
                        wc[i].status);
                return;
              }
              --channels_[ch].rq_posted;
              uint32_t imm = ntohl(wc[i].imm_data);
              int32_t delta = static_cast<int32_t>(
                  imm - static_cast<uint32_t>(expected_seq));
              uint64_t s = static_cast<uint64_t>(
                  static_cast<int64_t>(expected_seq) + delta);
              if (s > channels_[ch].rx_seen) channels_[ch].rx_seen = s;
            }
            if (channels_[ch].rq_posted <= kRqDepth - 64) {
              channels_[ch].replenish_rq(kRqDepth);
            }
            if (channels_[ch].rx_seen < expected_seq) done = false;
          }
        }
        if (done) break;
        if (!running_.load(std::memory_order_relaxed)) return;
      }
      rx_seq_ptr->store(expected_seq, std::memory_order_release);
      ++expected_seq;
    }
  }

  int rank_;
  uint32_t num_rails_ = 0;
  uint32_t qps_per_rail_ = 1;
  uint32_t num_channels_ = 0;
  size_t slot_stride_;
  uint32_t multi_threshold_;
  int cpu_core_;

  uint8_t* send_host_ = nullptr;
  uint8_t* send_dev_ = nullptr;
  uint8_t* recv_host_ = nullptr;
  uint8_t* recv_dev_ = nullptr;
  SyncState* sync_host_ = nullptr;
  SyncState* sync_dev_ = nullptr;

  Rail channels_[kMaxChannels];
  std::atomic<bool> running_{false};
  std::thread proxy_thread_;
};

}  // namespace vllm::uma_rdma
