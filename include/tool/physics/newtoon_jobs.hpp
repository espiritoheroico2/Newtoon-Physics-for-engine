// Newtoon Physics - JobSystem: pool de threads PERSISTENTE + ConstraintColorGraph (Graph Coloring para solver paralelo).
// ParallelFor divide [0,n) em blocos; abaixo do `grain` roda no proprio thread (sem custo de sincronizacao).
#pragma once
#include "newtoon_types.hpp"

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <queue>
#include <stdexcept>
#include <thread>
#include <type_traits>
#include <vector>

namespace Newtoon {

namespace detail {

class ParallelBatch {
 public:
  explicit ParallelBatch(size_t pending) : remaining_(pending) {}

  void Done() {
    if (remaining_.fetch_sub(1) == 1) {
      std::lock_guard<std::mutex> l(doneM_);
      doneCv_.notify_all();
    }
  }

  void Forget(size_t count) {
    if (count == 0) return;
    if (remaining_.fetch_sub(count) == count) {
      std::lock_guard<std::mutex> l(doneM_);
      doneCv_.notify_all();
    }
  }

  void RecordError() {
    std::lock_guard<std::mutex> l(errM_);
    if (!firstError_) firstError_ = std::current_exception();
  }

  void Wait() {
    std::unique_lock<std::mutex> l(doneM_);
    doneCv_.wait(l, [&] { return remaining_.load() == 0; });
  }

  void RethrowFirst() {
    std::exception_ptr e;
    {
      std::lock_guard<std::mutex> l(errM_);
      e = firstError_;
    }
    if (e) std::rethrow_exception(e);
  }

 private:
  std::atomic<size_t> remaining_;
  std::mutex doneM_;
  std::condition_variable doneCv_;
  std::mutex errM_;
  std::exception_ptr firstError_;
};

struct BatchDoneGuard {
  ParallelBatch& batch;
  ~BatchDoneGuard() { batch.Done(); }
};

}  // namespace detail

// PARTICIONAMENTO POR CORES (Graph Coloring - inspirado no Box2D v3 / Jolt)
// Garante que contatos na mesma cor nunca compartilhem o mesmo corpo dinamico.
// BuildDense indexa apenas os corpos participantes do solver (O(ativos), cabendo no cache L1 em vez de zerar megabytes para N corpos).
class ConstraintColorGraph {
 public:
  static constexpr uint32_t kMaxColors = 16;
  std::vector<uint32_t> buckets[kMaxColors];

  template <typename ContactT>
  void BuildDense(const std::vector<ContactT>& contacts, uint32_t firstDynamicSlot, size_t solverBodyCount) {
    const size_t dynCount = solverBodyCount > firstDynamicSlot ? (solverBodyCount - firstDynamicSlot) : 0;
    const size_t wordsPerColor = (dynCount + 63) / 64;
    bitsets_.assign(kMaxColors * wordsPerColor, 0ULL);
    for (uint32_t c = 0; c < kMaxColors; ++c) {
      buckets[c].clear();
    }
    if (contacts.empty()) return;

    const uint32_t contactCount = static_cast<uint32_t>(contacts.size());
    for (uint32_t i = 0; i < contactCount; ++i) {
      const uint32_t sa = contacts[i].sa;
      const uint32_t sb = contacts[i].sb;
      const bool dynA = sa >= firstDynamicSlot;
      const bool dynB = sb >= firstDynamicSlot;
      const uint32_t da = dynA ? (sa - firstDynamicSlot) : 0u;
      const uint32_t db = dynB ? (sb - firstDynamicSlot) : 0u;

      uint32_t assigned = kMaxColors - 1;
      for (uint32_t c = 0; c < kMaxColors - 1; ++c) {
        uint64_t* bits = wordsPerColor > 0 ? &bitsets_[c * wordsPerColor] : nullptr;
        const bool conflictA = dynA && ((bits[da >> 6] & (1ULL << (da & 63))) != 0);
        const bool conflictB = dynB && ((bits[db >> 6] & (1ULL << (db & 63))) != 0);
        if (!conflictA && !conflictB) {
          if (dynA) bits[da >> 6] |= (1ULL << (da & 63));
          if (dynB) bits[db >> 6] |= (1ULL << (db & 63));
          assigned = c;
          break;
        }
      }
      buckets[assigned].push_back(i);
    }
  }

  // Colore apenas um subconjunto de contatos (ex.: ilhas grandes acima do limiar, WS-05/4.1.D).
  template <typename ContactT>
  void BuildDenseSubset(const std::vector<ContactT>& contacts, const std::vector<uint32_t>& subset,
                        uint32_t firstDynamicSlot, size_t solverBodyCount) {
    const size_t dynCount = solverBodyCount > firstDynamicSlot ? (solverBodyCount - firstDynamicSlot) : 0;
    const size_t wordsPerColor = (dynCount + 63) / 64;
    bitsets_.assign(kMaxColors * wordsPerColor, 0ULL);
    for (uint32_t c = 0; c < kMaxColors; ++c) {
      buckets[c].clear();
    }
    if (subset.empty()) return;

    for (const uint32_t i : subset) {
      const uint32_t sa = contacts[i].sa;
      const uint32_t sb = contacts[i].sb;
      const bool dynA = sa >= firstDynamicSlot;
      const bool dynB = sb >= firstDynamicSlot;
      const uint32_t da = dynA ? (sa - firstDynamicSlot) : 0u;
      const uint32_t db = dynB ? (sb - firstDynamicSlot) : 0u;

      uint32_t assigned = kMaxColors - 1;
      for (uint32_t c = 0; c < kMaxColors - 1; ++c) {
        uint64_t* bits = wordsPerColor > 0 ? &bitsets_[c * wordsPerColor] : nullptr;
        const bool conflictA = dynA && ((bits[da >> 6] & (1ULL << (da & 63))) != 0);
        const bool conflictB = dynB && ((bits[db >> 6] & (1ULL << (db & 63))) != 0);
        if (!conflictA && !conflictB) {
          if (dynA) bits[da >> 6] |= (1ULL << (da & 63));
          if (dynB) bits[db >> 6] |= (1ULL << (db & 63));
          assigned = c;
          break;
        }
      }
      buckets[assigned].push_back(i);
    }
  }

  template <typename ContactT>
  void Build(const std::vector<ContactT>& contacts, const std::vector<Rigidbody>& rb, size_t bodyCount) {
    const size_t wordsPerColor = (bodyCount + 63) / 64;
    bitsets_.assign(kMaxColors * wordsPerColor, 0ULL);
    for (uint32_t c = 0; c < kMaxColors; ++c) {
      buckets[c].clear();
    }
    const uint32_t contactCount = static_cast<uint32_t>(contacts.size());
    for (uint32_t i = 0; i < contactCount; ++i) {
      const Entity a = contacts[i].a;
      const Entity b = contacts[i].b;
      const bool dynA = (a < bodyCount) && rb[a].IsDynamic();
      const bool dynB = (b < bodyCount) && rb[b].IsDynamic();
      uint32_t assigned = kMaxColors - 1;
      for (uint32_t c = 0; c < kMaxColors - 1; ++c) {
        uint64_t* bits = &bitsets_[c * wordsPerColor];
        const bool conflictA = dynA && ((bits[a >> 6] & (1ULL << (a & 63))) != 0);
        const bool conflictB = dynB && ((bits[b >> 6] & (1ULL << (b & 63))) != 0);
        if (!conflictA && !conflictB) {
          if (dynA) bits[a >> 6] |= (1ULL << (a & 63));
          if (dynB) bits[b >> 6] |= (1ULL << (b & 63));
          assigned = c;
          break;
        }
      }
      buckets[assigned].push_back(i);
    }
  }

  size_t AllocatedBytes() const noexcept {
    size_t total = bitsets_.capacity() * sizeof(uint64_t);
    for (const auto& b : buckets) total += b.capacity() * sizeof(uint32_t);
    return total;
  }

 private:
  std::vector<uint64_t> bitsets_;
};

// Backend de paralelismo injetavel. A Newtoon nao sabe de threads: quem usa a biblioteca escolhe o executor
// (a engine instala o seu pool persistente; sem nada instalado, o padrao e serial e continua correto).
//   forBlocks: executa body(ctx, b, e) em blocos disjuntos de [0, n), com blocos de tamanho >= grain.
//              Deve propagar excecoes lancadas pelo corpo para quem chamou.
//   workers:   numero de threads extras disponiveis (0 = tudo roda no chamador).
struct ParallelBackend {
  void (*forBlocks)(void* state, size_t n, size_t grain, void (*body)(void* ctx, size_t b, size_t e), void* ctx);
  size_t (*workers)(void* state);
  void* state;
};

namespace detail {
inline void SerialForBlocks(void*, size_t n, size_t, void (*body)(void*, size_t, size_t), void* ctx) {
  if (n) body(ctx, 0, n);
}
inline size_t SerialWorkers(void*) { return 0; }
}  // namespace detail

// Backend ativo (global do processo). Trocar entre quadros e responsabilidade de quem chama.
inline ParallelBackend& ActiveParallelBackend() {
  static ParallelBackend backend{&detail::SerialForBlocks, &detail::SerialWorkers, nullptr};
  return backend;
}
inline void SetParallelBackend(const ParallelBackend& backend) { ActiveParallelBackend() = backend; }

class JobSystem {
 public:
  static JobSystem& Get() {
    static JobSystem js;
    return js;
  }
  size_t WorkerCount() const {
    const ParallelBackend& b = ActiveParallelBackend();
    return b.workers(b.state);
  }

  template <class F>
  void ParallelFor(size_t n, size_t grain, F&& fn) {
    if (n == 0) return;
    if (grain == 0) throw std::invalid_argument("JobSystem::ParallelFor: grain deve ser > 0");
    using Fn = std::remove_reference_t<F>;
    // Ponte sem alocacao: o corpo e chamado por ponteiro para o functor original (vive ate o fim da chamada).
    auto thunk = [](void* c, size_t b, size_t e) { (*static_cast<Fn*>(c))(b, e); };
    const ParallelBackend& b = ActiveParallelBackend();
    b.forBlocks(b.state, n, grain, thunk, const_cast<void*>(static_cast<const void*>(std::addressof(fn))));
  }

  JobSystem(const JobSystem&) = delete;
  JobSystem& operator=(const JobSystem&) = delete;

 private:
  JobSystem() = default;
};

}  // namespace Newtoon
