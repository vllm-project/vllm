// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

#include <Python.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <thread>
#include <vector>

namespace {

struct WeightIdx {
  double w;
  int32_t idx;
};

inline bool cmp_weight_desc(const WeightIdx& a, const WeightIdx& b) {
  const bool na = std::isnan(a.w);
  const bool nb = std::isnan(b.w);
  if (na != nb) {
    return !na;
  }
  if (na) {
    return a.idx < b.idx;
  }
  if (a.w != b.w) {
    return a.w > b.w;
  }
  return a.idx < b.idx;
}

void balanced_packing_1d(const double* weight, int num_groups, int num_packs,
                         int64_t* pack_index, int64_t* rank_in_pack,
                         std::vector<WeightIdx>& items,
                         std::vector<double>& pack_w,
                         std::vector<int64_t>& pack_c) {
  const int groups_per_pack = num_groups / num_packs;
  if (groups_per_pack == 1) {
    for (int i = 0; i < num_groups; ++i) {
      pack_index[i] = i;
      rank_in_pack[i] = 0;
    }
    return;
  }

  items.resize(static_cast<size_t>(num_groups));
  for (int i = 0; i < num_groups; ++i) {
    items[i] = {weight[i], i};
  }
  std::stable_sort(items.begin(), items.end(), cmp_weight_desc);

  pack_w.assign(static_cast<size_t>(num_packs), 0.0);
  pack_c.assign(static_cast<size_t>(num_packs), 0);

  for (int i = 0; i < num_groups; ++i) {
    const int g = items[i].idx;
    int best = 0;
    double best_w = pack_w[0];
    if (!std::isnan(best_w)) {
      for (int p = 1; p < num_packs; ++p) {
        if (std::isnan(pack_w[p]) || pack_w[p] < best_w) {
          best_w = pack_w[p];
          best = p;
          if (std::isnan(best_w)) {
            break;
          }
        }
      }
    }
    pack_index[g] = best;
    rank_in_pack[g] = pack_c[best];
    pack_w[best] += weight[g];
    pack_c[best] += 1;
    if (pack_c[best] == groups_per_pack) {
      pack_w[best] = std::numeric_limits<double>::infinity();
    }
  }
}

void replicate_experts_1d(const double* weight, int num_log, int num_phy,
                          int64_t* phy2log, int64_t* logcnt) {
  for (int i = 0; i < num_phy; ++i) {
    phy2log[i] = i;
  }
  for (int i = 0; i < num_log; ++i) {
    logcnt[i] = 1;
  }
  for (int i = num_log; i < num_phy; ++i) {
    int best = 0;
    double best_val = weight[0] / static_cast<double>(logcnt[0]);
    if (!std::isnan(best_val)) {
      for (int j = 1; j < num_log; ++j) {
        const double v = weight[j] / static_cast<double>(logcnt[j]);
        if (std::isnan(v) || v > best_val) {
          best_val = v;
          best = j;
          if (std::isnan(best_val)) {
            break;
          }
        }
      }
    }
    phy2log[i] = best;
    logcnt[best] += 1;
  }
}

void preserve_intragpu_slots_1d(int64_t* out, const int64_t* old_row,
                                int num_phy, int num_gpus,
                                std::vector<int64_t>& new_copy,
                                std::vector<uint8_t>& used_new,
                                std::vector<uint8_t>& preserved) {
  const int spg = num_phy / num_gpus;
  new_copy.resize(static_cast<size_t>(spg));
  for (int g = 0; g < num_gpus; ++g) {
    const int start = g * spg;
    std::copy_n(out + start, spg, new_copy.data());
    used_new.assign(static_cast<size_t>(spg), 0);
    preserved.assign(static_cast<size_t>(spg), 0);
    const int64_t* old_loc = old_row + start;
    for (int s = 0; s < spg; ++s) {
      const int64_t target = old_loc[s];
      for (int j = 0; j < spg; ++j) {
        if (!used_new[j] && new_copy[j] == target) {
          out[start + s] = target;
          used_new[j] = 1;
          preserved[s] = 1;
          break;
        }
      }
    }
    int src = 0;
    for (int dst = 0; dst < spg; ++dst) {
      if (preserved[dst]) {
        continue;
      }
      while (src < spg && used_new[src]) {
        ++src;
      }
      if (src >= spg) {
        break;
      }
      out[start + dst] = new_copy[src++];
    }
  }
}

void rebalance_layer_range(const float* weight, const int64_t* old_map,
                           int64_t* out_map, int start_layer, int end_layer,
                           int num_logical, int num_phy, int num_groups,
                           int num_nodes, int num_gpus) {
  const int group_size = num_logical / num_groups;
  const int groups_per_node = num_groups / num_nodes;
  const int log_per_node = num_logical / num_nodes;
  const int phy_per_node = num_phy / num_nodes;
  const int gpus_per_node = num_gpus / num_nodes;
  const int phy_per_gpu = num_phy / num_gpus;

  std::vector<double> tpg(static_cast<size_t>(num_groups));
  std::vector<int64_t> g_pack(static_cast<size_t>(num_groups));
  std::vector<int64_t> g_rank(static_cast<size_t>(num_groups));
  std::vector<int64_t> mlog2log(static_cast<size_t>(num_logical));
  std::vector<double> node_w(static_cast<size_t>(log_per_node));
  std::vector<int64_t> phy2mlog(static_cast<size_t>(phy_per_node));
  std::vector<int64_t> logcnt(static_cast<size_t>(log_per_node));
  std::vector<double> phy_w(static_cast<size_t>(phy_per_node));
  std::vector<int64_t> p_pack(static_cast<size_t>(phy_per_node));
  std::vector<int64_t> p_rank(static_cast<size_t>(phy_per_node));

  std::vector<WeightIdx> items;
  std::vector<double> pack_w;
  std::vector<int64_t> pack_c;
  std::vector<int64_t> new_copy;
  std::vector<uint8_t> used_new;
  std::vector<uint8_t> preserved;

  for (int l = start_layer; l < end_layer; ++l) {
    const float* wl = weight + static_cast<size_t>(l) * num_logical;
    int64_t* out = out_map + static_cast<size_t>(l) * num_phy;

    for (int g = 0; g < num_groups; ++g) {
      double sum = 0.0;
      for (int k = 0; k < group_size; ++k) {
        sum += static_cast<double>(wl[g * group_size + k]);
      }
      tpg[g] = static_cast<double>(static_cast<float>(sum));
    }
    balanced_packing_1d(tpg.data(), num_groups, num_nodes, g_pack.data(),
                        g_rank.data(), items, pack_w, pack_c);
    for (int g = 0; g < num_groups; ++g) {
      const int64_t base =
          (g_pack[g] * groups_per_node + g_rank[g]) * group_size;
      for (int k = 0; k < group_size; ++k) {
        mlog2log[static_cast<size_t>(base + k)] =
            static_cast<int64_t>(g) * group_size + k;
      }
    }

    for (int node = 0; node < num_nodes; ++node) {
      for (int i = 0; i < log_per_node; ++i) {
        node_w[i] = static_cast<double>(wl[mlog2log[node * log_per_node + i]]);
      }
      replicate_experts_1d(node_w.data(), log_per_node, phy_per_node,
                           phy2mlog.data(), logcnt.data());
      for (int i = 0; i < phy_per_node; ++i) {
        const int64_t m = phy2mlog[i];
        phy_w[i] = node_w[m] / static_cast<double>(logcnt[m]);
      }
      balanced_packing_1d(phy_w.data(), phy_per_node, gpus_per_node,
                          p_pack.data(), p_rank.data(), items, pack_w, pack_c);
      for (int i = 0; i < phy_per_node; ++i) {
        const int64_t slot = static_cast<int64_t>(node) * phy_per_node +
                             p_pack[i] * phy_per_gpu + p_rank[i];
        out[slot] = mlog2log[node * log_per_node + phy2mlog[i]];
      }
    }

    if (old_map != nullptr) {
      preserve_intragpu_slots_1d(
          out, old_map + static_cast<size_t>(l) * num_phy, num_phy, num_gpus,
          new_copy, used_new, preserved);
    }
  }
}

}  // namespace

extern "C" {

static PyObject* rebalance_experts_default(PyObject* /*self*/, PyObject* args) {
  Py_buffer weight_buf{};
  Py_buffer out_buf{};
  PyObject* old_obj = nullptr;
  PyObject* out_obj = nullptr;
  int num_layers = 0;
  int num_logical = 0;
  int num_phy = 0;
  int num_groups = 0;
  int num_nodes = 0;
  int num_gpus = 0;

  if (!PyArg_ParseTuple(args, "y*iiiiiiOO", &weight_buf, &num_layers,
                        &num_logical, &num_phy, &num_groups, &num_nodes,
                        &num_gpus, &old_obj, &out_obj)) {
    return nullptr;
  }

  if (PyObject_GetBuffer(out_obj, &out_buf, PyBUF_WRITABLE) != 0) {
    PyBuffer_Release(&weight_buf);
    return nullptr;
  }

  Py_buffer old_buf{};
  bool has_old = false;
  if (old_obj != Py_None) {
    if (PyObject_GetBuffer(old_obj, &old_buf, PyBUF_SIMPLE) != 0) {
      PyBuffer_Release(&weight_buf);
      PyBuffer_Release(&out_buf);
      return nullptr;
    }
    has_old = true;
  }

  auto release_all = [&]() {
    PyBuffer_Release(&weight_buf);
    if (has_old) {
      PyBuffer_Release(&old_buf);
    }
    PyBuffer_Release(&out_buf);
  };

  if (num_layers < 0 || num_logical <= 0 || num_phy < num_logical ||
      num_groups <= 0 || num_nodes <= 0 || num_gpus <= 0 ||
      num_logical % num_groups != 0 || num_groups % num_nodes != 0 ||
      num_gpus % num_nodes != 0 || num_phy % num_gpus != 0) {
    release_all();
    PyErr_SetString(PyExc_ValueError, "Invalid EPLB topology dimensions");
    return nullptr;
  }

  const size_t need_weight =
      static_cast<size_t>(num_layers) * num_logical * sizeof(float);
  const size_t need_out =
      static_cast<size_t>(num_layers) * num_phy * sizeof(int64_t);
  if (static_cast<size_t>(weight_buf.len) != need_weight ||
      static_cast<size_t>(out_buf.len) != need_out ||
      (has_old && static_cast<size_t>(old_buf.len) != need_out)) {
    release_all();
    PyErr_SetString(PyExc_ValueError, "Mismatched EPLB buffer sizes");
    return nullptr;
  }

  if (num_layers > 0) {
    const auto* weight = static_cast<const float*>(weight_buf.buf);
    const auto* old_map =
        has_old ? static_cast<const int64_t*>(old_buf.buf) : nullptr;
    auto* out_map = static_cast<int64_t*>(out_buf.buf);

    Py_BEGIN_ALLOW_THREADS int n_threads = 1;
    if (static_cast<size_t>(num_layers) * num_phy >= 8192) {
      const unsigned hw = std::thread::hardware_concurrency();
      n_threads =
          std::min(num_layers, std::min(static_cast<int>(hw ? hw : 1), 4));
    }
    if (n_threads <= 1) {
      rebalance_layer_range(weight, old_map, out_map, 0, num_layers,
                            num_logical, num_phy, num_groups, num_nodes,
                            num_gpus);
    } else {
      std::vector<std::thread> workers;
      workers.reserve(static_cast<size_t>(n_threads - 1));
      const int chunk = (num_layers + n_threads - 1) / n_threads;
      for (int t = 1; t < n_threads; ++t) {
        const int s = t * chunk;
        if (s >= num_layers) {
          break;
        }
        const int e = std::min(s + chunk, num_layers);
        workers.emplace_back(rebalance_layer_range, weight, old_map, out_map, s,
                             e, num_logical, num_phy, num_groups, num_nodes,
                             num_gpus);
      }
      rebalance_layer_range(weight, old_map, out_map, 0,
                            std::min(chunk, num_layers), num_logical, num_phy,
                            num_groups, num_nodes, num_gpus);
      for (auto& th : workers) {
        th.join();
      }
    }
    Py_END_ALLOW_THREADS
  }

  release_all();
  Py_RETURN_NONE;
}

static PyMethodDef eplb_C_methods[] = {
    {"rebalance_experts_default", rebalance_experts_default, METH_VARARGS,
     "rebalance_experts_default(weight, num_layers, num_logical, num_replicas,"
     " num_groups, num_nodes, num_gpus, old_phy2log, out) -> None\n"
     "\n"
     "Run DefaultEplbPolicy hierarchical packing, replication, and optional\n"
     "intra-GPU slot preservation with the GIL released."},
    {nullptr, nullptr, 0, nullptr},
};

static struct PyModuleDef eplb_C_module = {
    PyModuleDef_HEAD_INIT,
    "eplb_C",
    "GIL-releasing CPU helpers for EPLB placement planning",
    -1,
    eplb_C_methods,
    nullptr,
    nullptr,
    nullptr,
    nullptr,
};

PyMODINIT_FUNC PyInit_eplb_C(void) { return PyModule_Create(&eplb_C_module); }

}  // extern "C"
