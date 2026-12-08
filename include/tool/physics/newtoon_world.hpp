// Newtoon Physics - PhysicsWorld 3D Otimizado (WS-02):
// - Estruturas compactas (Rigidbody 120 B, Collider 88 B, Transform 40 B, Shape 96 B, AABB 24 B, SymMat3 24 B)
// - PhysicsBodyStorage SoA hot/cold para o solver + ContactSimdBatch4 AoSoA 4-wide SSE2 em registradores
// - Hash incremental de 64 bits (8 B/corpo no lugar de ShapeInput 160 B/corpo) + flags compactas (1 B/corpo)
// - Contratos explicitos de tamanho/dt, sanitizacao NaN/Inf e suporte a Collider::enabled sem corromper Morton codes.
#pragma once
#include "newtoon_bvh.hpp"
#include "newtoon_convex.hpp"
#include "newtoon_jobs.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

namespace Newtoon {

class PhysicsWorld {
 public:
  Vec3 gravity{0.f, -9.81f, 0.f};
  float fixedDt = 1.f / 60.f;
  int maxStepsPerFrame = 5;
  size_t maxBroadphasePairs = 2u << 20;   // teto global de pares da broad-phase (evita OOM em sobreposicao quadratica)
  bool broadphaseCapped = false;          // true se o ultimo passo atingiu maxBroadphasePairs
  int solverIterations = 10;
  float baumgarte = 0.2f, slop = 0.005f, restitutionThreshold = 1.f;
  bool enableWarmStarting = true;
  float warmStartFactor = 0.85f;
  bool enableIslands = true;
  bool enableInterpolation = true;
  float stepBudgetMs = 0.f;
  bool enableAdaptiveStep = false;
  float slowSpeed = 0.25f;
  float slowAngular = 1.5f;
  int slowHoldSteps = 30;
  bool emitStayEvents = true;
  bool enableSoftConstraints = true;
  // Em Debug (ou testes de integridade) mantem varredura de verificacao kVerifyStride; em Release usa o PhysicsActivityRegistry O(A+K+D).
#ifndef NDEBUG
  bool enableExternalVerifyProbe = true;
#else
  bool enableExternalVerifyProbe = false;
#endif
  float contactHertz = 30.f;
  float contactDampingRatio = 1.f;
  std::vector<PhysicsMaterial> materials{PhysicsMaterial{}};

  struct Stats {
    int bodies = 0, awake = 0, pairs = 0, contacts = 0, steps = 0, idleSteps = 0, broadphaseBuilds = 0, broadphaseRefits = 0;
    int islands = 0, warmStartedContacts = 0;
    // Escopo B (doc 51): corpos dinamicos acordados, abaixo do limiar de velocidade, com timer de sono correndo.
    int restingBodies = 0;
    int sanitizedBodies = 0;
    size_t droppedEvents = 0;
    bool hitStepLimit = false;
    bool slowStepping = false;
    bool contractError = false;
    int colorsUsed = 0, largestColorBucket = 0, fallbackContacts = 0;
    float integrateMs = 0.f, prepareMs = 0.f, broadphaseMs = 0.f, narrowphaseMs = 0.f, solverMs = 0.f, ccdMs = 0.f, finishMs = 0.f;
    // Sub-fases do solver (so medicao, doc 51 secao 9): somam dentro de solverMs.
    float solverBuildMs = 0.f, solverPreMs = 0.f, solverWarmMs = 0.f, solverIterMs = 0.f, solverPostMs = 0.f;
    // Overhead dentro de SolveIslandsHybrid (so medicao, doc 51 secao 9.3).
    float hybridSetupMs = 0.f, hybridSmallMs = 0.f, hybridColorMs = 0.f, hybridBatchMs = 0.f, hybridAoSoAMs = 0.f, hybridFlushMs = 0.f;
  } stats;

  const std::string& LastError() const noexcept { return lastError_; }

  // Memoria interna retida pelos buffers do PhysicsWorld (auditoria WS-01/WS-02/WS-03).
  size_t AllocatedBytes() const noexcept {
    size_t b = materials.capacity() * sizeof(PhysicsMaterial);
    b += solverStorage_.AllocatedBytes();
    b += colorGraph_.AllocatedBytes();
    b += activity_.AllocatedBytes();
    b += regMask_.capacity() * sizeof(uint8_t);
    b += prepStamp_.capacity() * sizeof(uint32_t);
    b += activeIndices_.capacity() * sizeof(Entity);
    b += prepList_.capacity() * sizeof(Entity);
    b += prepChanged_.capacity() * sizeof(Entity);
    b += scanActOff_.capacity() * sizeof(size_t) + scanPrepOff_.capacity() * sizeof(size_t) + prepOff_.capacity() * sizeof(size_t);
    b += broadOff_.capacity() * sizeof(size_t) + broadCount_.capacity() * sizeof(size_t);
    b += bodyFlags_.capacity() * sizeof(uint8_t) + wasActive_.capacity() * sizeof(uint8_t);
    b += shapeHashes_.capacity() * sizeof(uint64_t);
    b += cache_.capacity() * sizeof(Shape);
    b += boxes_.capacity() * sizeof(AABB);
    b += valid_.capacity() * sizeof(char);
    b += staticBvh_.AllocatedBytes() + dynamicBvh_.AllocatedBytes() + kinematicBvh_.AllocatedBytes();
    b += (staticEntities_.capacity() + dynamicEntities_.capacity() + kinematicEntities_.capacity() +
          staticChanged_.capacity() + dynamicChanged_.capacity() + kinematicChanged_.capacity()) *
         sizeof(Entity);
    b += pairs_.capacity() * sizeof(std::pair<Entity, Entity>);
    b += broadLinear_.capacity() * sizeof(std::pair<Entity, Entity>);
    b += broadOverflow_.capacity() * sizeof(BroadOverflowEntry);
    b += narrowResults_.capacity() * sizeof(NarrowResult);
    b += contacts_.capacity() * sizeof(Contact);
    for (const auto& cb : colorBatches_) b += cb.capacity() * sizeof(ContactSimdBatch4);
    b += curPairs_.capacity() * sizeof(PairEntry) + prevPairs_.capacity() * sizeof(PairEntry);
    b += warmCache_.capacity() * sizeof(WarmEntry) + nextWarmCache_.capacity() * sizeof(WarmEntry);
    b += warmPts_.capacity() * sizeof(WarmPoint) + nextWarmPts_.capacity() * sizeof(WarmPoint);
    b += consPairs_.capacity() * sizeof(size_t) + consContacts_.capacity() * sizeof(size_t);
    b += solverSlot_.capacity() * sizeof(uint32_t) + solverStamp_.capacity() * sizeof(uint32_t);
    b += entityToActive_.capacity() * sizeof(uint32_t) + activeMapStamp_.capacity() * sizeof(uint32_t);
    b += islandParent_.capacity() * sizeof(uint32_t);
    b += islandRank_.capacity() + islandAwake_.capacity() + islandSeen_.capacity() + islandKeep_.capacity();
    b += prevPoses_.capacity() * sizeof(Pose);
    b += events_.AllocatedBytes();
    return b;
  }

  // Passos fixos executados no ultimo Simulate (para o profiler/console).
  int lastStepCount() const noexcept { return stats.steps; }

  float Alpha() const noexcept {
    const float d = fixedDt * static_cast<float>(stepScale_);
    return d > 0.f ? std::clamp(acc_ / d, 0.f, 1.f) : 0.f;
  }

  void GetInterpolatedTransforms(const std::vector<Transform>& current, std::vector<Transform>& out) const {
    const size_t n = current.size();
    out.resize(n);
    const float a = Alpha();
    if (prevPoses_.size() != n || a >= 1.f - 1e-5f) {
      out = current;
      return;
    }
    JobSystem::Get().ParallelFor(n, 4096, [&](size_t b, size_t e) {
      for (size_t i = b; i < e; ++i) {
        const Pose& p = prevPoses_[i];
        const Transform& c = current[i];
        if (SameVec(p.position, c.position) && p.rotation.x == c.rotation.x && p.rotation.y == c.rotation.y &&
            p.rotation.z == c.rotation.z && p.rotation.w == c.rotation.w) {
          out[i] = c;
          continue;
        }
        out[i].position = Lerp(p.position, c.position, a);
        out[i].rotation = Quat::Nlerp(p.rotation, c.rotation, a);
        out[i].scale = c.scale;
      }
    });
  }

  ColliderLodConfig collisionLod;
  SimulationLodConfig simLod;
  const std::vector<PhysicsIsland>& SolverIslands() const noexcept { return solverIslands_; }
  void setCollisionFocus(const Vec3& pos) {
    if (!pos.IsFinite()) return;
    collisionFocus_ = pos;
    hasCollisionFocus_ = true;
  }
  void clearCollisionFocus() { hasCollisionFocus_ = false; }
  bool hasCollisionFocus() const { return hasCollisionFocus_; }
  size_t ActiveHullPoints(Entity e) const { return e < cache_.size() && cache_[e].hull ? cache_[e].hull->points.size() : 0; }

  const EventRingBuffer& GetCollisionEvents() const noexcept { return events_; }
  void ClearEvents() noexcept { events_.Clear(); }
  void SetEventCapacity(size_t cap) { events_.SetCapacity(cap); }

  // API explicita do PhysicsActivityRegistry (WS-03): notifica mutacoes externas em O(1) sem varredura O(N).
  void NotifyBodyDirty(Entity e) {
    if (e == kNoEntity) return;
    if (e >= regMask_.size()) regMask_.resize(static_cast<size_t>(e) + 1, 0);
    if ((regMask_[e] & kRegDirty) == 0) {
      regMask_[e] |= kRegDirty;
      activity_.dirtyBodies.push_back(e);
    }
  }
  void NotifyBodyAwake(Entity e) {
    if (e == kNoEntity) return;
    if (e >= regMask_.size()) regMask_.resize(static_cast<size_t>(e) + 1, 0);
    if ((regMask_[e] & kRegNewlyActive) == 0) {
      regMask_[e] |= kRegNewlyActive;
      activity_.newlyActivated.push_back(e);
    }
    NotifyBodyDirty(e);
  }
  void NotifyBodyKinematic(Entity e) { NotifyBodyAwake(e); }
  void NotifyBodyChanged(Entity e) { NotifyBodyAwake(e); }
  const PhysicsActivityRegistry& ActivityRegistry() const noexcept { return activity_; }

  // Contrato explicito (WS-02): valida igualdade estrita entre tf, rb e col e finitude de dt.
  // Retorna false e preenche stats.contractError + LastError() em vez de truncar silenciosamente pelo menor vetor.
  bool Simulate(std::vector<Transform>& tf, std::vector<Rigidbody>& rb, const std::vector<Collider>& col, float dt) {
    stats = Stats{};
    if (tf.size() != rb.size() || tf.size() != col.size()) {
      stats.contractError = true;
      lastError_ = "PhysicsWorld::Simulate: tamanhos divergentes entre Transform, Rigidbody e Collider";
      return false;
    }
    if (!std::isfinite(dt) || dt < 0.f || !std::isfinite(fixedDt) || fixedDt <= 0.f ||
        !std::isfinite(stepBudgetMs) || stepBudgetMs < 0.f || maxStepsPerFrame <= 0) {
      stats.contractError = true;
      lastError_ = "PhysicsWorld::Simulate: configuracao numerica invalida (dt/fixedDt/stepBudgetMs/maxStepsPerFrame)";
      return false;
    }
    broadphaseCapped = false;
    lastError_.clear();

    const size_t n = tf.size();
    stats.bodies = static_cast<int>(n);
    if (enableInterpolation && prevPoses_.size() != n) {
      prevPoses_.resize(n);
      for (size_t i = 0; i < n; ++i) prevPoses_[i] = {tf[i].position, tf[i].rotation};
    } else if (!enableInterpolation && !prevPoses_.empty()) {
      std::vector<Pose>().swap(prevPoses_);
    }

    acc_ += std::clamp(dt, 0.f, 0.25f);
    int steps = 0;
    bool budgetHit = false;
    const auto simStart = std::chrono::steady_clock::now();
    for (;;) {
      const bool slow = enableAdaptiveStep && slowHold_ >= slowHoldSteps && WorldStillSlow(rb);
      const float stepDt = slow ? fixedDt * 2.f : fixedDt;
      if (!(acc_ >= stepDt && steps < maxStepsPerFrame)) break;
      stepScale_ = slow ? 2 : 1;
      Step(tf, rb, col, n, stepDt);
      acc_ -= stepDt;
      ++steps;
      stats.slowStepping = slow;
      if (stepBudgetMs > 0.f && acc_ >= stepDt &&
          std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - simStart).count() >= stepBudgetMs) {
        budgetHit = true;
        break;
      }
    }
    // Corte por limite/orcamento: descarta so os passos INTEIROS atrasados e mantem a fracao (acc_ < stepDt),
    // assim Alpha() continua coerente e nao zera (antes zerava e um quadro desenhava a pose anterior).
    const float cutDt = fixedDt * static_cast<float>(stepScale_);
    if (budgetHit || steps == maxStepsPerFrame) {
      stats.hitStepLimit = budgetHit || acc_ >= cutDt;
      if (acc_ >= cutDt) acc_ = std::fmod(acc_, cutDt);
    }
    stats.steps = steps;
    if (steps == 0 && cache_.size() != n) {
      if (Prepare(tf, rb, col, n)) ++stats.broadphaseBuilds;
      else ++stats.broadphaseRefits;
    }
    return true;
  }

  bool Rebuild(const std::vector<Transform>& tf, const std::vector<Rigidbody>& rb, const std::vector<Collider>& col) {
    if (tf.size() != rb.size() || tf.size() != col.size()) {
      stats.contractError = true;
      lastError_ = "PhysicsWorld::Rebuild: tamanhos divergentes entre Transform, Rigidbody e Collider";
      return false;
    }
    lastError_.clear();
    Prepare(tf, rb, col, tf.size(), true);
    return true;
  }

  bool queryTriggersByDefault = true;

  RaycastHit Raycast(const Vec3& origin, const Vec3& dirIn, float maxDistance, const RaycastFilter& filter) const {
    RaycastHit best;
    if (!origin.IsFinite() || !dirIn.IsFinite() || !std::isfinite(maxDistance) || maxDistance <= 0.f) return best;
    const Vec3 d = Normalized(dirIn);
    if (d.SqrMagnitude() < 0.5f) return best;
    float maxT = maxDistance;
    auto visit = [&](Entity e, float& mt) {
      float t;
      Vec3 nrm;
      if (RayBody(e, origin, d, mt, filter, t, nrm)) {
        mt = t;
        best.hit = true;
        best.distance = t;
        best.entity = e;
        best.normal = nrm;
        best.point = origin + d * t;
      }
    };
    staticBvh_.RayQuery(origin, d, maxT, visit);
    dynamicBvh_.RayQuery(origin, d, maxT, visit);
    kinematicBvh_.RayQuery(origin, d, maxT, visit);
    return best;
  }
  RaycastHit Raycast(const Vec3& origin, const Vec3& dir, float maxDistance, Entity ignore = kNoEntity) const {
    RaycastFilter f;
    f.ignore = ignore;
    return Raycast(origin, dir, maxDistance, f);
  }

  size_t RaycastAll(const Vec3& origin, const Vec3& dirIn, float maxDistance, const RaycastFilter& filter,
                    std::vector<RaycastHit>& out) const {
    out.clear();
    if (!origin.IsFinite() || !dirIn.IsFinite() || !std::isfinite(maxDistance) || maxDistance <= 0.f) return 0;
    const Vec3 d = Normalized(dirIn);
    if (d.SqrMagnitude() < 0.5f) return 0;
    float maxT = maxDistance;
    auto visit = [&](Entity e, float& mt) {
      float t;
      Vec3 nrm;
      if (!RayBody(e, origin, d, mt, filter, t, nrm)) return;
      RaycastHit h;
      h.hit = true;
      h.distance = t;
      h.entity = e;
      h.normal = nrm;
      h.point = origin + d * t;
      out.push_back(h);
    };
    staticBvh_.RayQuery(origin, d, maxT, visit);
    dynamicBvh_.RayQuery(origin, d, maxT, visit);
    kinematicBvh_.RayQuery(origin, d, maxT, visit);
    std::sort(out.begin(), out.end(), [](const RaycastHit& a, const RaycastHit& b) {
      return a.distance < b.distance || (a.distance == b.distance && a.entity < b.entity);
    });
    return out.size();
  }

  size_t RaycastNonAlloc(const Vec3& origin, const Vec3& dirIn, float maxDistance, const RaycastFilter& filter,
                         RaycastHit* buffer, size_t capacity) const {
    if (!origin.IsFinite() || !dirIn.IsFinite() || !std::isfinite(maxDistance) || maxDistance <= 0.f) return 0;
    const Vec3 d = Normalized(dirIn);
    if (buffer == nullptr || capacity == 0 || d.SqrMagnitude() < 0.5f) return 0;
    size_t count = 0;
    float maxT = maxDistance;
    auto visit = [&](Entity e, float& mt) {
      float t;
      Vec3 nrm;
      if (!RayBody(e, origin, d, mt, filter, t, nrm)) return;
      RaycastHit h;
      h.hit = true;
      h.distance = t;
      h.entity = e;
      h.normal = nrm;
      h.point = origin + d * t;
      size_t pos = count < capacity ? count : capacity - 1;
      if (count == capacity && !(t < buffer[pos].distance)) return;
      if (count < capacity) ++count;
      while (pos > 0 && buffer[pos - 1].distance > t) {
        buffer[pos] = buffer[pos - 1];
        --pos;
      }
      buffer[pos] = h;
    };
    staticBvh_.RayQuery(origin, d, maxT, visit);
    dynamicBvh_.RayQuery(origin, d, maxT, visit);
    kinematicBvh_.RayQuery(origin, d, maxT, visit);
    return count;
  }

  void RaycastBatch(const Vec3* origins, const Vec3* directions, size_t count, float maxDistance, const RaycastFilter& filter,
                    RaycastHit* out, size_t grain = 64) const {
    if (count == 0 || !origins || !directions || !out) return;
    JobSystem::Get().ParallelFor(count, std::max<size_t>(grain, 1), [&](size_t b, size_t e) {
      for (size_t i = b; i < e; ++i) out[i] = Raycast(origins[i], directions[i], maxDistance, filter);
    });
  }

  RaycastHit RaycastBruteForce(const Vec3& origin, const Vec3& dirIn, float maxDistance, const RaycastFilter& filter) const {
    RaycastHit best;
    if (!origin.IsFinite() || !dirIn.IsFinite() || !std::isfinite(maxDistance) || maxDistance <= 0.f) return best;
    const Vec3 d = Normalized(dirIn);
    if (d.SqrMagnitude() < 0.5f) return best;
    float maxT = maxDistance;
    for (size_t i = 0; i < cache_.size(); ++i) {
      float t;
      Vec3 nrm;
      if (RayBody(static_cast<Entity>(i), origin, d, maxT, filter, t, nrm)) {
        maxT = t;
        best.hit = true;
        best.distance = t;
        best.entity = static_cast<Entity>(i);
        best.normal = nrm;
        best.point = origin + d * t;
      }
    }
    return best;
  }

  size_t BodyCount() const noexcept { return cache_.size(); }
  const PhysicsBodyStorage& SolverStorage() const noexcept { return solverStorage_; }

 private:
  enum ShapeFlags : uint8_t {
    kShapeValid = 1u << 0,
    kShapeSphere = 1u << 1,
    kShapeCyl = 1u << 2,
    kShapeTrigger = 1u << 3,
  };

  // Shape compacta (96 B vs. 160 B anteriores): sem duplicar AABB box (ja guardada em boxes_[i]).
  struct Shape {
    Mat3 R;
    Vec3 c;
    Vec3 e;
    const ConvexHull* hull = nullptr;
    float hs[3] = {1.f, 1.f, 1.f};
    float r = 0.f;
    float hh = 0.f;
    uint32_t layer = 0;
    uint8_t flags = 0;

    bool IsValid() const noexcept { return (flags & kShapeValid) != 0; }
    bool IsSphere() const noexcept { return (flags & kShapeSphere) != 0; }
    bool IsCyl() const noexcept { return (flags & kShapeCyl) != 0; }
    bool IsTrigger() const noexcept { return (flags & kShapeTrigger) != 0; }
  };

  struct Pose {
    Vec3 position;
    Quat rotation;
  };

  static float CylHalfHeight(const Collider& c) noexcept { return c.halfHeight >= 0.f ? c.halfHeight : c.extents.y; }

  struct Contact {
    Entity a = kNoEntity, b = kNoEntity;
    uint32_t sa = 0, sb = 0;  // slots densos em solverStorage_
    Vec3 p, n;
    float depth = 0.f;
    float e = 0.f, mu = 0.f;
    Vec3 t1, t2;
    Vec3 jwaN, jwbN, wwaN, wwbN;
    Vec3 jwaT1, jwbT1, wwaT1, wwbT1;
    Vec3 jwaT2, jwbT2, wwaT2, wwbT2;
    float invMassA = 0.f, invMassB = 0.f;
    float normalMass = 0.f, tangentMass = 0.f, tangentMass2 = 0.f;
    float bias = 0.f, impulseSoftScale = 0.f;
    float jn = 0.f, jt1 = 0.f, jt2 = 0.f;
    uint32_t pair = 0;
  };

  struct PairInfo {
    Entity a = kNoEntity, b = kNoEntity;
    Vec3 p, n;
    float depth = 0.f, impulse = 0.f;
    bool trigger = false;
  };

  struct Pt {
    Vec3 p, n;
    float depth;
  };

  static constexpr size_t kMaxManifoldPoints = 8;

  // Hash incremental de 64 bits (SplitMix64) substituindo ShapeInput de 160 B por 8 B/corpo (-152 MB em 1M corpos).
  static uint64_t Mix64(uint64_t h, uint64_t v) noexcept {
    v += 0x9e3779b97f4a7c15ULL;
    v = (v ^ (v >> 30)) * 0xbf58476d1ce4e5b9ULL;
    v = (v ^ (v >> 27)) * 0x94d049bb133111ebULL;
    v = v ^ (v >> 31);
    return (h ^ v) * 0x100000001b3ULL;
  }
  static uint64_t FloatBits(float f) noexcept {
    if (f == 0.f) return 0u;  // unifica +0.0f e -0.0f
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    return u;
  }
  static uint64_t PairFloatBits(float a, float b) noexcept { return (FloatBits(a) << 32) | FloatBits(b); }

  static uint64_t HashShapeInput(const Transform& t, const Rigidbody& r, const Collider& c) noexcept {
    uint64_t h = 0xcbf29ce484222325ULL;
    h = Mix64(h, PairFloatBits(t.position.x, t.position.y));
    h = Mix64(h, PairFloatBits(t.position.z, t.rotation.x));
    h = Mix64(h, PairFloatBits(t.rotation.y, t.rotation.z));
    h = Mix64(h, PairFloatBits(t.rotation.w, c.radius));
    h = Mix64(h, PairFloatBits(c.extents.x, c.extents.y));
    h = Mix64(h, PairFloatBits(c.extents.z, c.offset.x));
    h = Mix64(h, PairFloatBits(c.offset.y, c.offset.z));
    h = Mix64(h, PairFloatBits(r.inverseInertiaLocal.x, r.inverseInertiaLocal.y));
    h = Mix64(h, PairFloatBits(r.inverseInertiaLocal.z, c.halfHeight));
    h = Mix64(h, PairFloatBits(c.hullScale.x, c.hullScale.y));
    h = Mix64(h, FloatBits(c.hullScale.z));
    h = Mix64(h, reinterpret_cast<uintptr_t>(c.hull));
    h = Mix64(h, reinterpret_cast<uintptr_t>(c.hullLods));
    const uint64_t meta = (static_cast<uint64_t>(c.layer) << 32) | (static_cast<uint64_t>(c.materialId) << 16) |
                          (static_cast<uint64_t>(c.type) << 8) | (c.isTrigger ? 1ULL : 0ULL) |
                          (c.enabled ? 2ULL : 0ULL) | (r.IsDynamic() ? 4ULL : 0ULL) | (r.isKinematic ? 8ULL : 0ULL);
    return Mix64(h, meta);
  }

  static uint8_t ComputeBodyFlags(const Rigidbody& r, const Collider& c) noexcept {
    uint8_t f = 0;
    if (r.IsDynamic()) f |= kBodyDynamic;
    if (r.isKinematic) f |= kBodyKinematic;
    if (r.isSleeping) f |= kBodySleeping;
    if (c.enabled) f |= kBodyEnabled;
    if (c.hullLods != nullptr) f |= kBodyHasLod;
    return f;
  }

  const ConvexHull* PickHull(const Transform& t, const Collider& c) const {
    if (c.type != ShapeType::CustomConvex) return nullptr;
    const ConvexHull* h = c.hull;
    if (c.hullLods) {
      if (hasCollisionFocus_) h = c.hullLods->Pick(chooseColliderLod((t.position - collisionFocus_).Magnitude(), collisionLod));
      else if (!h) h = c.hullLods->Max();
    }
    return h && h->Solid() ? h : nullptr;
  }

  static Shape MakeShape(const Transform& t, const Collider& c, const Rigidbody& r, bool active, const ConvexHull* hull,
                         AABB& outBox) {
    Shape s;
    if (active && c.enabled) s.flags |= kShapeValid;
    if (c.isTrigger) s.flags |= kShapeTrigger;
    s.layer = c.layer;

    if (!t.position.IsFinite() || !t.rotation.IsFinite()) {
      s.flags &= ~kShapeValid;
      outBox = {{1.f, 1.f, 1.f}, {-1.f, -1.f, -1.f}};
      return s;
    }

    if (hull) {
      s.R = t.rotation.ToMat3();
      s.c = t.position;
      s.hull = hull;
      s.hs[0] = std::fabs(c.hullScale.x);
      s.hs[1] = std::fabs(c.hullScale.y);
      s.hs[2] = std::fabs(c.hullScale.z);
      const Vec3 lc = (hull->bounds.min + hull->bounds.max) * 0.5f, he = (hull->bounds.max - hull->bounds.min) * 0.5f;
      const Vec3 hc{lc.x * s.hs[0], lc.y * s.hs[1], lc.z * s.hs[2]};
      s.e = {he.x * s.hs[0], he.y * s.hs[1], he.z * s.hs[2]};
      const Vec3 wc = s.c + s.R * hc;
      const Vec3 ex{std::fabs(s.R.r[0].x) * s.e.x + std::fabs(s.R.r[0].y) * s.e.y + std::fabs(s.R.r[0].z) * s.e.z,
                    std::fabs(s.R.r[1].x) * s.e.x + std::fabs(s.R.r[1].y) * s.e.y + std::fabs(s.R.r[1].z) * s.e.z,
                    std::fabs(s.R.r[2].x) * s.e.x + std::fabs(s.R.r[2].y) * s.e.y + std::fabs(s.R.r[2].z) * s.e.z};
      outBox = {wc - ex, wc + ex};
    } else if (c.type == ShapeType::Sphere) {
      s.flags |= kShapeSphere;
      s.r = std::max(c.radius, 1e-4f);
      s.e = {s.r, s.r, s.r};
      s.c = t.position;
      const bool rotateOffset = c.offset.SqrMagnitude() != 0.f;
      const bool anisotropicInertia = r.IsDynamic() &&
                                      (r.inverseInertiaLocal.x != r.inverseInertiaLocal.y ||
                                       r.inverseInertiaLocal.y != r.inverseInertiaLocal.z);
      if (rotateOffset || anisotropicInertia) s.R = t.rotation.ToMat3();
      if (rotateOffset) s.c += s.R * c.offset;
      outBox = {s.c - s.e, s.c + s.e};
    } else if (c.type == ShapeType::Cylinder) {
      s.flags |= kShapeCyl;
      s.r = std::max(c.radius, 1e-4f);
      s.hh = std::max(CylHalfHeight(c), 1e-4f);
      s.e = {s.r, s.hh, s.r};
      s.R = t.rotation.ToMat3();
      s.c = t.position + s.R * c.offset;
      float ex[3];
      for (int k = 0; k < 3; ++k) {
        const float ay = std::fabs(At(s.R.r[k], 1));
        ex[k] = ay * s.hh + s.r * std::sqrt(std::max(0.f, 1.f - ay * ay));
      }
      outBox = {s.c - Vec3{ex[0], ex[1], ex[2]}, s.c + Vec3{ex[0], ex[1], ex[2]}};
    } else {
      s.R = t.rotation.ToMat3();
      s.c = t.position + s.R * c.offset;
      s.e = {std::max(c.extents.x, 1e-4f), std::max(c.extents.y, 1e-4f), std::max(c.extents.z, 1e-4f)};
      const Vec3 ex{std::fabs(s.R.r[0].x) * s.e.x + std::fabs(s.R.r[0].y) * s.e.y + std::fabs(s.R.r[0].z) * s.e.z,
                    std::fabs(s.R.r[1].x) * s.e.x + std::fabs(s.R.r[1].y) * s.e.y + std::fabs(s.R.r[1].z) * s.e.z,
                    std::fabs(s.R.r[2].x) * s.e.x + std::fabs(s.R.r[2].y) * s.e.y + std::fabs(s.R.r[2].z) * s.e.z};
      outBox = {s.c - ex, s.c + ex};
    }
    return s;
  }

  static bool SameVec(const Vec3& a, const Vec3& b) noexcept { return a.x == b.x && a.y == b.y && a.z == b.z; }
  static bool SameBox(const AABB& a, const AABB& b) noexcept { return SameVec(a.min, b.min) && SameVec(a.max, b.max); }

  bool ShapeInputsChanged(const std::vector<Transform>& tf, const std::vector<Rigidbody>& rb,
                          const std::vector<Collider>& col, size_t n) const {
    if (shapeHashes_.size() != n) return true;
    std::atomic<bool> changed{false};
    JobSystem::Get().ParallelFor(n, 8192, [&](size_t b, size_t e) {
      if (changed.load(std::memory_order_relaxed)) return;
      for (size_t i = b; i < e; ++i) {
        if (shapeHashes_[i] != HashShapeInput(tf[i], rb[i], col[i])) {
          changed.store(true, std::memory_order_relaxed);
          return;
        }
      }
    });
    return changed.load();
  }

  bool PrepareBodies(const std::vector<Transform>& tf, const std::vector<Rigidbody>& rb, const std::vector<Collider>& col,
                     size_t n, const std::vector<Entity>* list, bool forceFull = false) {
    const bool recomputeAll = forceFull || !staticBuilt_ || bvhBodyCount_ != n || cache_.size() != n ||
                              shapeHashes_.size() != n || boxes_.size() != n || bodyFlags_.size() != n || valid_.size() != n;
    if (recomputeAll) {
      cache_.resize(n);
      boxes_.resize(n);
      shapeHashes_.resize(n);
      bodyFlags_.resize(n, 0);
      wasActive_.assign(n, 1);
      valid_.assign(n, 1);
      list = nullptr;
    }

    constexpr size_t kPrepGrain = 512;
    const size_t count = list ? list->size() : n;
    const size_t numChunks = count > 0 ? (count + kPrepGrain - 1) / kPrepGrain : 0;

    std::atomic<bool> staticTopoChanged{false};
    std::atomic<bool> dynTopoChanged{false};
    std::atomic<bool> kinTopoChanged{false};
    prepOff_.assign(numChunks + 1, 0);

    // Se recomputeAll: calcula formas em paralelo e particiona StaticBVH / DynamicBVH / KinematicBVH (WS-04).
    if (recomputeAll) {
      JobSystem::Get().ParallelFor(n, kPrepGrain, [&](size_t b, size_t e) {
        for (size_t i = b; i < e; ++i) {
          AABB nb;
          cache_[i] = MakeShape(tf[i], col[i], rb[i], true, PickHull(tf[i], col[i]), nb);
          boxes_[i] = nb;
          shapeHashes_[i] = HashShapeInput(tf[i], rb[i], col[i]);
          bodyFlags_[i] = ComputeBodyFlags(rb[i], col[i]);
          valid_[i] = cache_[i].IsValid() ? 1 : 0;
        }
      });
      RebuildActivityRegistry(rb, col, n);
      staticEntities_.clear();
      dynamicEntities_.clear();
      kinematicEntities_.clear();
      for (size_t i = 0; i < n; ++i) {
        if (!valid_[i]) continue;
        const uint8_t bf = bodyFlags_[i];
        if (bf & kBodyDynamic) dynamicEntities_.push_back(static_cast<Entity>(i));
        else if (bf & kBodyKinematic) kinematicEntities_.push_back(static_cast<Entity>(i));
        else staticEntities_.push_back(static_cast<Entity>(i));
      }
      staticBvh_.BuildSubset(boxes_, valid_, staticEntities_, true);
      dynamicBvh_.BuildSubset(boxes_, valid_, dynamicEntities_, false);
      kinematicBvh_.BuildSubset(boxes_, valid_, kinematicEntities_, false);
      bvhBodyCount_ = n;
      dynRefitSteps_ = 0;
      kinRefitSteps_ = 0;
      staticBuilt_ = true;
      prepChanged_.clear();
      return true;
    }

    // Incremental sem vector<vector>: Passada 1 atualiza formas e detecta mudancas de caixa ou mobilidade.
    prepChangedFlags_.assign(count, 0);
    JobSystem::Get().ParallelFor(numChunks, 1, [&](size_t cb, size_t ce) {
      for (size_t c = cb; c < ce; ++c) {
        size_t localChanged = 0;
        const size_t b = c * kPrepGrain, e = std::min(count, b + kPrepGrain);
        for (size_t idx = b; idx < e; ++idx) {
          const size_t i = list ? static_cast<size_t>((*list)[idx]) : idx;
          const uint8_t oldFlags = bodyFlags_[i];
          const uint8_t newFlags = ComputeBodyFlags(rb[i], col[i]);
          bodyFlags_[i] = newFlags;
          const uint64_t h = HashShapeInput(tf[i], rb[i], col[i]);
          if (shapeHashes_[i] == h && !col[i].hullLods && oldFlags == newFlags) continue;
          const AABB oldBox = boxes_[i];
          const char oldValid = valid_[i];
          AABB nb;
          cache_[i] = MakeShape(tf[i], col[i], rb[i], true, PickHull(tf[i], col[i]), nb);
          boxes_[i] = nb;
          shapeHashes_[i] = h;
          const char newValid = cache_[i].IsValid() ? 1 : 0;
          valid_[i] = newValid;

          constexpr uint8_t kMobMask = kBodyDynamic | kBodyKinematic;
          if (oldValid != newValid || (oldFlags & kMobMask) != (newFlags & kMobMask)) {
            auto markMob = [&](uint8_t f, char v) {
              if (!v) return;
              if (f & kBodyDynamic) dynTopoChanged.store(true, std::memory_order_relaxed);
              else if (f & kBodyKinematic) kinTopoChanged.store(true, std::memory_order_relaxed);
              else staticTopoChanged.store(true, std::memory_order_relaxed);
            };
            markMob(oldFlags, oldValid);
            markMob(newFlags, newValid);
          } else if (newValid && !SameBox(oldBox, nb)) {
            prepChangedFlags_[idx] = 1;
            ++localChanged;
          }
        }
        prepOff_[c + 1] = localChanged;
      }
    });
    for (size_t c = 0; c < numChunks; ++c) prepOff_[c + 1] += prepOff_[c];
    prepChanged_.resize(prepOff_[numChunks]);
    if (!prepChanged_.empty()) {
      JobSystem::Get().ParallelFor(numChunks, 1, [&](size_t cb, size_t ce) {
        for (size_t c = cb; c < ce; ++c) {
          size_t out = prepOff_[c];
          const size_t b = c * kPrepGrain, e = std::min(count, b + kPrepGrain);
          for (size_t idx = b; idx < e; ++idx) {
            if (!prepChangedFlags_[idx]) continue;
            const Entity ent = list ? (*list)[idx] : static_cast<Entity>(idx);
            prepChanged_[out++] = ent;
          }
        }
      });
    }

    staticChanged_.clear();
    dynamicChanged_.clear();
    kinematicChanged_.clear();
    for (Entity e : prepChanged_) {
      const uint8_t bf = bodyFlags_[e];
      if (bf & kBodyDynamic) dynamicChanged_.push_back(e);
      else if (bf & kBodyKinematic) kinematicChanged_.push_back(e);
      else staticChanged_.push_back(e);
    }

    bool anyRebuilt = false;

    // 1) StaticBVH: intocada quando nenhum corpo estatico mudou (0.00 ms em 1M corpos!)
    if (staticTopoChanged.load(std::memory_order_relaxed)) {
      staticEntities_.clear();
      for (size_t i = 0; i < n; ++i) {
        if (valid_[i] && (bodyFlags_[i] & (kBodyDynamic | kBodyKinematic)) == 0)
          staticEntities_.push_back(static_cast<Entity>(i));
      }
      staticBvh_.BuildSubset(boxes_, valid_, staticEntities_, true);
      anyRebuilt = true;
    } else if (!staticChanged_.empty()) {
      if (!staticBvh_.RefitPartial(boxes_, valid_, staticChanged_)) {
        staticBvh_.BuildSubset(boxes_, valid_, staticEntities_, true);
        anyRebuilt = true;
      }
    }

    // 2) DynamicBVH: contem apenas corpos dinamicos (ex.: 5k folhas em cena de 1M), refit rapido ou rebuild a cada 60 passos
    constexpr size_t kDynRebuildInterval = 60;
    if (dynTopoChanged.load(std::memory_order_relaxed)) {
      dynamicEntities_.clear();
      for (size_t i = 0; i < n; ++i) {
        if (valid_[i] && (bodyFlags_[i] & kBodyDynamic) != 0) dynamicEntities_.push_back(static_cast<Entity>(i));
      }
      dynamicBvh_.BuildSubset(boxes_, valid_, dynamicEntities_, false);
      dynRefitSteps_ = 0;
      anyRebuilt = true;
    } else if (!dynamicChanged_.empty()) {
      if (dynamicBvh_.Empty() || dynRefitSteps_ >= kDynRebuildInterval || !dynamicBvh_.Refit(boxes_, valid_)) {
        dynamicBvh_.BuildSubset(boxes_, valid_, dynamicEntities_, false);
        dynRefitSteps_ = 0;
        anyRebuilt = true;
      } else {
        ++dynRefitSteps_;
      }
    }

    // 3) KinematicBVH: vazia e sem custo quando nao ha cinematicos
    if (kinTopoChanged.load(std::memory_order_relaxed)) {
      kinematicEntities_.clear();
      for (size_t i = 0; i < n; ++i) {
        if (valid_[i] && (bodyFlags_[i] & kBodyKinematic) != 0) kinematicEntities_.push_back(static_cast<Entity>(i));
      }
      kinematicBvh_.BuildSubset(boxes_, valid_, kinematicEntities_, false);
      kinRefitSteps_ = 0;
      anyRebuilt = true;
    } else if (!kinematicChanged_.empty()) {
      if (kinematicBvh_.Empty() || kinRefitSteps_ >= kDynRebuildInterval || !kinematicBvh_.Refit(boxes_, valid_)) {
        kinematicBvh_.BuildSubset(boxes_, valid_, kinematicEntities_, false);
        kinRefitSteps_ = 0;
        anyRebuilt = true;
      } else {
        ++kinRefitSteps_;
      }
    }

    return anyRebuilt;
  }

  bool Prepare(const std::vector<Transform>& tf, const std::vector<Rigidbody>& rb, const std::vector<Collider>& col,
               size_t n, bool forceFull = false) {
    return PrepareBodies(tf, rb, col, n, nullptr, forceFull);
  }

  bool WorldStillSlow(const std::vector<Rigidbody>& rb) {
    if (kinematicCount_ > 0) {
      slowHold_ = 0;
      return false;
    }
    const float lin2 = slowSpeed * slowSpeed * 4.f, ang2 = slowAngular * slowAngular * 4.f;
    std::atomic<bool> fast{false};
    JobSystem::Get().ParallelFor(activeIndices_.size(), 2048, [&](size_t b, size_t e) {
      if (fast.load(std::memory_order_relaxed)) return;
      for (size_t k = b; k < e; ++k) {
        const Rigidbody& r = rb[activeIndices_[k]];
        if (r.velocity.SqrMagnitude() > lin2 || r.angularVelocity.SqrMagnitude() > ang2) {
          fast.store(true, std::memory_order_relaxed);
          return;
        }
      }
    });
    if (fast.load()) {
      slowHold_ = 0;
      return false;
    }
    return true;
  }

  // Sanitiza NaN/Inf em velocidades/forcas/poses para impedir corrupcao em cascata da simulacao (WS-02).
  static bool SanitizeVelocityAndForces(Rigidbody& r) noexcept {
    bool fixed = false;
    if (!r.velocity.IsFinite()) {
      r.velocity = {};
      fixed = true;
    }
    if (!r.angularVelocity.IsFinite()) {
      r.angularVelocity = {};
      fixed = true;
    }
    if (!r.forceAccumulator.IsFinite()) {
      r.forceAccumulator = {};
      fixed = true;
    }
    if (!r.torqueAccumulator.IsFinite()) {
      r.torqueAccumulator = {};
      fixed = true;
    }
    return fixed;
  }

  static bool SanitizePose(Transform& t) noexcept {
    bool fixed = false;
    if (!t.position.IsFinite()) {
      t.position = {};
      fixed = true;
    }
    if (!t.rotation.IsFinite()) {
      t.rotation = {0.f, 0.f, 0.f, 1.f};
      fixed = true;
    }
    return fixed;
  }

  void Step(std::vector<Transform>& tf, std::vector<Rigidbody>& rb, const std::vector<Collider>& col, size_t n, float dt) {
    auto mark = std::chrono::steady_clock::now();
    auto lap = [&mark](float& acc) {
      const auto now = std::chrono::steady_clock::now();
      acc += std::chrono::duration<float, std::milli>(now - mark).count();
      mark = now;
    };

    auto isBodyActive = [&](size_t i) noexcept {
      if (!col[i].enabled) return false;
      const Rigidbody& r = rb[i];
      return (r.IsDynamic() && !r.isSleeping) || (r.isKinematic && r.velocity.SqrMagnitude() > 1e-8f);
    };

    const bool incremental = cache_.size() == n && shapeHashes_.size() == n && boxes_.size() == n &&
                             bodyFlags_.size() == n && wasActive_.size() == n && bvhBodyCount_ == n && staticBuilt_;
    if (wasActive_.size() != n) wasActive_.assign(n, 1);

    const bool useRegistryFastPath = incremental && !enableExternalVerifyProbe && registryReady_ && regMask_.size() >= n;
    if (useRegistryFastPath) {
      // Caminho rapido WS-03: custo estritamente O(A + K + D + L), sem tocar nos corpos estaticos/dormindo.
      if (prepStamp_.size() < n) prepStamp_.assign(n, 0);
      if (++prepEpoch_ == 0) {
        prepStamp_.assign(n, 0);
        prepEpoch_ = 1;
      }

      // 0.1) Promove corpos notificados externamente (NotifyBodyAwake / NotifyBodyChanged / NotifyBodyKinematic)
      for (Entity e : activity_.newlyActivated) {
        if (e < regMask_.size()) regMask_[e] &= static_cast<uint8_t>(~kRegNewlyActive);
        if (e >= n) continue;
        const Rigidbody& r = rb[e];
        const Collider& c = col[e];
        if (c.enabled && r.IsDynamic() && !r.isSleeping && (regMask_[e] & kRegAwake) == 0) {
          regMask_[e] |= kRegAwake;
          activity_.awakeBodies.push_back(e);
        }
        if (c.enabled && r.isKinematic && (regMask_[e] & kRegKin) == 0) {
          regMask_[e] |= kRegKin;
          activity_.movingKinematics.push_back(e);
        }
        if (c.hullLods != nullptr && (regMask_[e] & kRegLod) == 0) {
          regMask_[e] |= kRegLod;
          activity_.lodBodies.push_back(e);
        }
      }
      activity_.newlyActivated.clear();

      activeIndices_.clear();
      prepList_.clear();
      auto addPrep = [&](Entity e) noexcept {
        if (e < n && prepStamp_[e] != prepEpoch_) {
          prepStamp_[e] = prepEpoch_;
          prepList_.push_back(e);
        }
      };

      // 0.2) Compacta awakeBodies in-place e monta activeIndices_ (O(A))
      size_t awakeWrite = 0;
      for (size_t k = 0; k < activity_.awakeBodies.size(); ++k) {
        const Entity e = activity_.awakeBodies[k];
        if (e < n && col[e].enabled && rb[e].IsDynamic() && !rb[e].isSleeping) {
          activity_.awakeBodies[awakeWrite++] = e;
          activeIndices_.push_back(e);
          addPrep(e);
          wasActive_[e] = 1;
        } else if (e < n) {
          regMask_[e] &= static_cast<uint8_t>(~kRegAwake);
          if (wasActive_[e]) {
            addPrep(e);  // sincroniza pose final de repouso ou desativacao uma ultima vez
            wasActive_[e] = 0;
          }
        }
      }
      activity_.awakeBodies.resize(awakeWrite);

      // 0.3) Compacta movingKinematics (O(K))
      size_t kinWrite = 0;
      for (size_t k = 0; k < activity_.movingKinematics.size(); ++k) {
        const Entity e = activity_.movingKinematics[k];
        if (e < n && col[e].enabled && rb[e].isKinematic) {
          activity_.movingKinematics[kinWrite++] = e;
          addPrep(e);
          if (rb[e].velocity.SqrMagnitude() > 1e-8f) {
            activeIndices_.push_back(e);
            wasActive_[e] = 1;
          } else {
            wasActive_[e] = 0;
          }
        } else if (e < n) {
          regMask_[e] &= static_cast<uint8_t>(~kRegKin);
          if (wasActive_[e]) {
            addPrep(e);
            wasActive_[e] = 0;
          }
        }
      }
      activity_.movingKinematics.resize(kinWrite);
      kinematicCount_ = kinWrite;

      // 0.4) Drena dirtyBodies (O(D)) e lodBodies (O(L))
      for (Entity e : activity_.dirtyBodies) {
        if (e < regMask_.size()) regMask_[e] &= static_cast<uint8_t>(~kRegDirty);
        if (e < n) addPrep(e);
      }
      activity_.dirtyBodies.clear();

      size_t lodWrite = 0;
      for (size_t k = 0; k < activity_.lodBodies.size(); ++k) {
        const Entity e = activity_.lodBodies[k];
        if (e < n && col[e].hullLods != nullptr) {
          activity_.lodBodies[lodWrite++] = e;
          addPrep(e);
        } else if (e < n) {
          regMask_[e] &= static_cast<uint8_t>(~kRegLod);
        }
      }
      activity_.lodBodies.resize(lodWrite);
    } else {
      // Caminho Debug / sonda de integridade (kVerifyStride) ou primeiro passo antes do registro estar populado.
      constexpr size_t kScanGrain = 2048;
      constexpr uint32_t kVerifyStride = 32;
      const size_t numScan = n > 0 ? (n + kScanGrain - 1) / kScanGrain : 0;
      scanActOff_.assign(numScan + 1, 0);
      scanPrepOff_.assign(numScan + 1, 0);
      const uint32_t verifyPhase = stepCounter_++;
      std::atomic<size_t> kinematicTotal{0};
      const size_t scanParallelGrain = n < 65536 ? std::max<size_t>(numScan, 1) : 1;

      JobSystem::Get().ParallelFor(numScan, scanParallelGrain, [&](size_t cb, size_t ce) {
        for (size_t c = cb; c < ce; ++c) {
          size_t nAct = 0, nPrep = 0, kin = 0;
          const size_t b = c * kScanGrain, e = std::min(n, b + kScanGrain);
          for (size_t i = b; i < e; ++i) {
            if (incremental) {
              const uint8_t bf = bodyFlags_[i];
              const bool verifySlot = ((static_cast<uint32_t>(i) + verifyPhase) % kVerifyStride) == 0;
              if ((bf & (kBodyDynamic | kBodyKinematic | kBodyHasLod)) == 0 && !wasActive_[i] && !verifySlot) {
                continue;
              }
            }
            if (rb[i].isKinematic && col[i].enabled) ++kin;
            const bool a = isBodyActive(i);
            if (a) ++nAct;
            if (incremental) {
              const bool verifySlot = ((static_cast<uint32_t>(i) + verifyPhase) % kVerifyStride) == 0;
              if (a || wasActive_[i] || rb[i].isKinematic || (bodyFlags_[i] & kBodyHasLod) != 0 || verifySlot) ++nPrep;
            }
          }
          scanActOff_[c + 1] = nAct;
          scanPrepOff_[c + 1] = nPrep;
          if (kin > 0) kinematicTotal.fetch_add(kin, std::memory_order_relaxed);
        }
      });

      for (size_t c = 0; c < numScan; ++c) {
        scanActOff_[c + 1] += scanActOff_[c];
        scanPrepOff_[c + 1] += scanPrepOff_[c];
      }
      kinematicCount_ = kinematicTotal.load(std::memory_order_relaxed);
      activeIndices_.resize(scanActOff_[numScan]);
      prepList_.resize(scanPrepOff_[numScan]);

      if (numScan > 0) {
        JobSystem::Get().ParallelFor(numScan, scanParallelGrain, [&](size_t cb, size_t ce) {
          for (size_t c = cb; c < ce; ++c) {
            size_t aOut = scanActOff_[c], pOut = scanPrepOff_[c];
            const size_t b = c * kScanGrain, e = std::min(n, b + kScanGrain);
            for (size_t i = b; i < e; ++i) {
              if (incremental) {
                const uint8_t bf = bodyFlags_[i];
                const bool verifySlot = ((static_cast<uint32_t>(i) + verifyPhase) % kVerifyStride) == 0;
                if ((bf & (kBodyDynamic | kBodyKinematic | kBodyHasLod)) == 0 && !wasActive_[i] && !verifySlot) {
                  continue;
                }
              }
              const bool a = isBodyActive(i);
              if (a) activeIndices_[aOut++] = static_cast<Entity>(i);
              if (incremental) {
                const bool verifySlot = ((static_cast<uint32_t>(i) + verifyPhase) % kVerifyStride) == 0;
                if (a || wasActive_[i] || rb[i].isKinematic || (bodyFlags_[i] & kBodyHasLod) != 0 || verifySlot) {
                  prepList_[pOut++] = static_cast<Entity>(i);
                }
              }
              wasActive_[i] = a ? 1 : 0;
            }
          }
        });
      }
    }

    const bool hasActiveBody = !activeIndices_.empty();
    if (enableInterpolation && prevPoses_.size() == n) {
      if (incremental) {
        JobSystem::Get().ParallelFor(prepList_.size(), 2048, [&](size_t b, size_t e) {
          for (size_t k = b; k < e; ++k) {
            const Entity idx = prepList_[k];
            prevPoses_[idx] = {tf[idx].position, tf[idx].rotation};
          }
        });
      } else {
        for (size_t i = 0; i < n; ++i) prevPoses_[i] = {tf[i].position, tf[i].rotation};
      }
    }

    if (!hasActiveBody) {
      if (useRegistryFastPath) {
        if (!prepList_.empty()) {
          if (PrepareBodies(tf, rb, col, n, &prepList_)) ++stats.broadphaseBuilds;
          else ++stats.broadphaseRefits;
        }
      } else if (ShapeInputsChanged(tf, rb, col, n)) {
        if (Prepare(tf, rb, col, n)) ++stats.broadphaseBuilds;
        else ++stats.broadphaseRefits;
      }
      curPairs_.clear();
      for (const auto& kv : prevPairs_)
        PushEvent({kv.info.a, kv.info.b, {}, {}, 0.f, CollisionType::Exit, kv.info.trigger});
      prevPairs_.clear();
      ++stats.idleSteps;
      return;
    }

    // 1) Integracao de velocidades + sanitizacao NaN/Inf + Simulation LOD (WS-05/4.1.E)
    const uint32_t lodStep = lodTick_++;
    if (simLod.enabled) {
      const float fullR2 = simLod.fullRadius * simLod.fullRadius;
      const float redR2 = simLod.reducedRadius * simLod.reducedRadius;
      const float proxR2 = simLod.proxyRadius * simLod.proxyRadius;
      const uint32_t redDiv = std::max<uint32_t>(1u, simLod.reducedDivisor);
      const uint32_t proxDiv = std::max<uint32_t>(1u, simLod.proxyDivisor);
      lodFilteredActive_.clear();
      lodFilteredActive_.reserve(activeIndices_.size());
      for (Entity i : activeIndices_) {
        const Vec3 d = tf[i].position - simLod.focus;
        const float d2 = d.SqrMagnitude();
        if (d2 <= fullR2) {
          lodFilteredActive_.push_back(i);
        } else if (d2 <= redR2) {
          if ((lodStep % redDiv) == 0u) lodFilteredActive_.push_back(i);
        } else if (d2 <= proxR2) {
          // Proxy: integracao balistica leve a cada proxDiv passos, preservando velocidade e sem narrowphase/solver.
          if ((lodStep % proxDiv) == 0u && rb[i].IsDynamic() && !rb[i].isSleeping) {
            const float pdt = dt * static_cast<float>(proxDiv);
            Rigidbody& r = rb[i];
            const Vec3 g = r.overrideGravity ? r.gravity : gravity;
            if (r.useGravity && g.IsFinite()) r.velocity += g * (r.gravityScale * pdt);
            r.velocity *= 1.f / (1.f + std::max(0.f, r.linearDamping) * pdt);
            tf[i].position += r.velocity * pdt;
            SanitizePose(tf[i]);
          }
        }
        // > proxyRadius => Dormant: velocidade e estado preservados intactos na memoria com 0 custo de CPU.
      }
      activeIndices_.swap(lodFilteredActive_);
      if (activeIndices_.empty()) {
        ++stats.idleSteps;
        return;
      }
    }

    const size_t activeCount = activeIndices_.size();
    std::atomic<int> sanitizedTotal{0};
    JobSystem::Get().ParallelFor(activeCount, 512, [&](size_t b, size_t e) {
      int localSanitized = 0;
      const float fullR2 = simLod.fullRadius * simLod.fullRadius;
      const float redScale = static_cast<float>(std::max<uint32_t>(1u, simLod.reducedDivisor));
      for (size_t idx = b; idx < e; ++idx) {
        const Entity i = activeIndices_[idx];
        Rigidbody& r = rb[i];
        if (SanitizeVelocityAndForces(r) | SanitizePose(tf[i])) ++localSanitized;
        r.grounded = false;
        if (!r.IsDynamic()) {
          r.forceAccumulator = r.torqueAccumulator = {};
          continue;
        }
        const float effDt = (simLod.enabled && (tf[i].position - simLod.focus).SqrMagnitude() > fullR2) ? (dt * redScale) : dt;
        const Vec3 g = r.overrideGravity ? r.gravity : gravity;
        if (r.useGravity && g.IsFinite()) r.velocity += g * (r.gravityScale * effDt);
        r.velocity += r.forceAccumulator * (r.inverseMass * effDt);
        if (!r.freezeRotation && r.torqueAccumulator.SqrMagnitude() != 0.f) {
          r.angularVelocity += InvInertiaWorldSym(r, tf[i].rotation.ToMat3()) * r.torqueAccumulator * effDt;
        }
        r.forceAccumulator = r.torqueAccumulator = {};
        r.velocity *= 1.f / (1.f + std::max(0.f, r.linearDamping) * effDt);
        r.angularVelocity *= 1.f / (1.f + std::max(0.f, r.angularDamping) * effDt);
        if (r.freezeRotation) r.angularVelocity = {};
      }
      if (localSanitized > 0) sanitizedTotal.fetch_add(localSanitized, std::memory_order_relaxed);
    });
    stats.sanitizedBodies += sanitizedTotal.load(std::memory_order_relaxed);

    lap(stats.integrateMs);

    // 2) Formas + BVH (incremental)
    if (PrepareBodies(tf, rb, col, n, incremental ? &prepList_ : nullptr)) ++stats.broadphaseBuilds;
    else ++stats.broadphaseRefits;
    lap(stats.prepareMs);

    // 3) Broad-phase PARALELA em buffer linear plano (zero vector<vector>, WS-05/4.1.F)
    constexpr size_t kBroadGrain = 128;
    const size_t numBroadChunks = activeCount > 0 ? (activeCount + kBroadGrain - 1) / kBroadGrain : 0;
    const size_t chunkCap = broadChunkCap_;
    const size_t pairBudget = std::max<size_t>(1u, maxBroadphasePairs);
    if (chunkCap != 0 && numBroadChunks > std::numeric_limits<size_t>::max() / chunkCap) {
      broadphaseCapped = true;
      return;
    }
    const size_t requiredLinear = numBroadChunks * chunkCap;
    if (broadLinear_.size() < requiredLinear) broadLinear_.resize(requiredLinear);
    broadCount_.assign(numBroadChunks, 0);
    broadOverflow_.clear();
    std::mutex broadOverflowMtx;
    std::atomic<size_t> broadTotalEmitted{0};
    std::atomic<bool> broadHitCap{false};

    JobSystem::Get().ParallelFor(numBroadChunks, 1, [&](size_t cb, size_t ce) {
      for (size_t c = cb; c < ce; ++c) {
        std::pair<Entity, Entity>* dst = broadLinear_.data() + c * chunkCap;
        size_t cnt = 0;
        const size_t b = c * kBroadGrain;
        const size_t e = std::min(activeCount, b + kBroadGrain);
        for (size_t idx = b; idx < e; ++idx) {
          const Entity i = activeIndices_[idx];
          if (!valid_[i]) continue;
          auto emitPair = [&](Entity j) {
            if (broadTotalEmitted.fetch_add(1, std::memory_order_relaxed) >= pairBudget) {
              broadHitCap.store(true, std::memory_order_relaxed);
              return;
            }
            if (cnt < chunkCap) {
              dst[cnt++] = {i, j};
            } else {
              std::lock_guard<std::mutex> lk(broadOverflowMtx);
              broadOverflow_.push_back({static_cast<uint32_t>(c), {i, j}});
              ++cnt;
            }
          };
          const AABB& qi = boxes_[i];
          if (rb[i].IsDynamic()) {
            // dynamic x static: zero testes static x static e zero filtragem de atividade
            staticBvh_.Query(qi, emitPair);
            // dynamic x dynamic (arvore compacta de dinamicos)
            dynamicBvh_.Query(qi, [&](Entity j) {
              if (j == i) return;
              if (j < i && isBodyActive(j)) return;
              emitPair(j);
            });
            // dynamic x kinematic (pula imediatamente se nao ha cinematicos)
            if (!kinematicBvh_.Empty()) {
              kinematicBvh_.Query(qi, [&](Entity j) {
                if (j < i && isBodyActive(j)) return;
                emitPair(j);
              });
            }
          } else {
            // kinematic x dynamic, kinematic x static (triggers), kinematic x kinematic
            dynamicBvh_.Query(qi, [&](Entity j) {
              if (j < i && isBodyActive(j)) return;
              emitPair(j);
            });
            staticBvh_.Query(qi, emitPair);
            kinematicBvh_.Query(qi, [&](Entity j) {
              if (j == i) return;
              if (j < i && isBodyActive(j)) return;
              emitPair(j);
            });
          }
        }
        broadCount_[c] = cnt;
      }
    });

    size_t maxChunkCnt = 0;
    broadOff_.assign(numBroadChunks + 1, 0);
    for (size_t c = 0; c < numBroadChunks; ++c) {
      const size_t inSlice = std::min(broadCount_[c], chunkCap);
      maxChunkCnt = std::max(maxChunkCnt, broadCount_[c]);
      broadOff_[c + 1] = broadOff_[c] + inSlice;
    }
    if (broadHitCap.load(std::memory_order_relaxed)) broadphaseCapped = true;
    const size_t linearTotal = broadOff_[numBroadChunks];
    pairs_.resize(linearTotal + broadOverflow_.size());
    if (linearTotal > 0) {
      JobSystem::Get().ParallelFor(numBroadChunks, 4, [&](size_t cb, size_t ce) {
        for (size_t c = cb; c < ce; ++c) {
          const size_t inSlice = std::min(broadCount_[c], chunkCap);
          if (inSlice > 0) {
            std::memcpy(pairs_.data() + broadOff_[c], broadLinear_.data() + c * chunkCap,
                        inSlice * sizeof(std::pair<Entity, Entity>));
          }
        }
      });
    }
    if (!broadOverflow_.empty()) {
      // Deterministico mesmo em caso raro de overflow: ordena por chunk e cresce broadChunkCap_ para o proximo passo.
      std::stable_sort(broadOverflow_.begin(), broadOverflow_.end(),
                       [](const BroadOverflowEntry& x, const BroadOverflowEntry& y) { return x.chunk < y.chunk; });
      for (size_t k = 0; k < broadOverflow_.size(); ++k) pairs_[linearTotal + k] = broadOverflow_[k].pair;
      while (broadChunkCap_ < maxChunkCnt && broadChunkCap_ < 65536) broadChunkCap_ *= 2;
    }
    stats.pairs += static_cast<int>(pairs_.size());
    lap(stats.broadphaseMs);

    // 4) Narrow-phase PARALELA
    const size_t pairCount = pairs_.size();
    narrowResults_.resize(pairCount);
    JobSystem::Get().ParallelFor(pairCount, 128, [&](size_t b, size_t e) {
      std::vector<Pt> localPts;
      localPts.reserve(16);
      for (size_t idx = b; idx < e; ++idx) {
        auto& res = narrowResults_[idx];
        res.count = 0;
        const Entity a = pairs_[idx].first, bEnt = pairs_[idx].second;
        if (!Collide(cache_[a], cache_[bEnt], localPts)) continue;
        res.trig = (col[a].isTrigger || col[bEnt].isTrigger) ? 1 : 0;
        const uint8_t cnt = static_cast<uint8_t>(std::min<size_t>(localPts.size(), 8));
        res.count = cnt;
        for (uint8_t k = 0; k < cnt; ++k) res.pts[k] = localPts[k];
        localPts.clear();
      }
    });

    constexpr size_t kConsGrain = 256;
    const size_t numCons = pairCount > 0 ? (pairCount + kConsGrain - 1) / kConsGrain : 0;
    consPairs_.assign(numCons + 1, 0);
    consContacts_.assign(numCons + 1, 0);
    JobSystem::Get().ParallelFor(numCons, 1, [&](size_t cb, size_t ce) {
      for (size_t c = cb; c < ce; ++c) {
        size_t np = 0, nc = 0;
        const size_t b = c * kConsGrain, e = std::min(pairCount, b + kConsGrain);
        for (size_t idx = b; idx < e; ++idx) {
          const NarrowResult& r = narrowResults_[idx];
          if (r.count == 0) continue;
          ++np;
          if (!r.trig) nc += r.count;
        }
        consPairs_[c + 1] = np;
        consContacts_[c + 1] = nc;
      }
    });
    for (size_t c = 0; c < numCons; ++c) {
      consPairs_[c + 1] += consPairs_[c];
      consContacts_[c + 1] += consContacts_[c];
    }
    curPairs_.resize(consPairs_[numCons]);
    contacts_.resize(consContacts_[numCons]);
    JobSystem::Get().ParallelFor(numCons, 1, [&](size_t cb, size_t ce) {
      for (size_t c = cb; c < ce; ++c) {
        size_t pOut = consPairs_[c], cOut = consContacts_[c];
        const size_t b = c * kConsGrain, e = std::min(pairCount, b + kConsGrain);
        for (size_t idx = b; idx < e; ++idx) {
          const auto& res = narrowResults_[idx];
          if (res.count == 0) continue;
          const Entity a = pairs_[idx].first, b2 = pairs_[idx].second;
          const bool trig = res.trig != 0;
          PairInfo info;
          info.a = a;
          info.b = b2;
          info.trigger = trig;
          info.p = res.pts[0].p;
          info.n = res.pts[0].n;
          info.depth = res.pts[0].depth;
          if (!trig) {
            const PhysicsMaterial& ma = Mat(col[a].materialId);
            const PhysicsMaterial& mb = Mat(col[b2].materialId);
            const float mu = Combine(ma.frictionCombine, ma.friction, mb.friction);
            const float bounce = Combine(ma.bounceCombine, ma.bounciness, mb.bounciness);
            for (uint8_t kIdx = 0; kIdx < res.count; ++kIdx) {
              const Pt& pt = res.pts[kIdx];
              Contact k{};
              k.a = a;
              k.b = b2;
              k.p = pt.p;
              k.n = pt.n;
              k.depth = pt.depth;
              k.e = bounce;
              k.mu = mu;
              k.pair = static_cast<uint32_t>(pOut);
              contacts_[cOut++] = k;
            }
          }
          curPairs_[pOut++] = PairEntry{Key(a, b2), info};
        }
      }
    });

    for (size_t idx = 0; idx < pairCount; ++idx) {
      const auto& res = narrowResults_[idx];
      if (res.count == 0 || res.trig) continue;
      const Entity a = pairs_[idx].first, b = pairs_[idx].second;
      if (rb[a].isSleeping && isBodyActive(b)) {
        rb[a].WakeUp();
        NotifyBodyAwake(a);
      }
      if (rb[b].isSleeping && isBodyActive(a)) {
        rb[b].WakeUp();
        NotifyBodyAwake(b);
      }
      if (c0Up(res.pts[0].n) > 0.7f) {
        rb[b].grounded = true;
        rb[b].groundNormal = res.pts[0].n;
      }
      if (c0Up(res.pts[0].n) < -0.7f) {
        rb[a].grounded = true;
        rb[a].groundNormal = -res.pts[0].n;
      }
    }
    stats.contacts += static_cast<int>(contacts_.size());
    lap(stats.narrowphaseMs);

    // 5) Solver PARALELO sobre PhysicsBodyStorage SoA denso + ContactSimdBatch4 AoSoA (WS-02)
    ++frameStamp_;
    if (frameStamp_ == 0) {
      solverStamp_.assign(solverStamp_.size(), 0);
      activeMapStamp_.assign(activeMapStamp_.size(), 0);
      frameStamp_ = 1;
    }

    // Cronometro proprio para as sub-fases (nao mexe em `mark`, que pertence a lap()).
    auto subMark = std::chrono::steady_clock::now();
    auto subLap = [&subMark](float& acc) {
      const auto now = std::chrono::steady_clock::now();
      acc += std::chrono::duration<float, std::milli>(now - subMark).count();
      subMark = now;
    };
    if (!contacts_.empty()) {
      BuildSolverStorage(rb, n);
      subLap(stats.solverBuildMs);
      PreSolveDense(tf, dt);
      subLap(stats.solverPreMs);
      if (enableWarmStarting) ApplyWarmStartDense();
      subLap(stats.solverWarmMs);

      // WS-05/4.1.D: Agendamento hibrido por ilhas (ilhas pequenas rodam TODAS as iteracoes em 1 unica barreira
      // paralela residentes em cache L1; ilhas grandes usam Graph Coloring + ContactSimdBatch4 AoSoA SSE2).
      SolveIslandsHybrid(rb);
      subLap(stats.solverIterMs);

      nextWarmCache_.clear();
      nextWarmPts_.clear();
      for (const auto& c : contacts_) {
        curPairs_[c.pair].info.impulse += c.jn;
        if (enableWarmStarting && c.jn > 1e-6f) {
          const uint64_t k = Key(c.a, c.b);
          if (nextWarmCache_.empty() || nextWarmCache_.back().key != k) {
            nextWarmCache_.push_back({k, static_cast<uint32_t>(nextWarmPts_.size()), 0});
          }
          auto& we = nextWarmCache_.back();
          if (we.count < 8) {
            nextWarmPts_.push_back({c.p, c.n, c.jn, c.jt1, c.jt2});
            ++we.count;
          }
        }
      }
      std::sort(nextWarmCache_.begin(), nextWarmCache_.end(),
                [](const WarmEntry& x, const WarmEntry& y) { return x.key < y.key; });
      warmCache_.swap(nextWarmCache_);
      warmPts_.swap(nextWarmPts_);
      subLap(stats.solverPostMs);
    } else {
      warmCache_.clear();
      warmPts_.clear();
    }

    std::sort(curPairs_.begin(), curPairs_.end(), [](const PairEntry& x, const PairEntry& y) { return x.key < y.key; });
    lap(stats.solverMs);

    // 6) CCD
    JobSystem::Get().ParallelFor(activeCount, 512, [&](size_t b, size_t e) {
      for (size_t idx = b; idx < e; ++idx) {
        const Entity i = activeIndices_[idx];
        Rigidbody& r = rb[i];
        if (!r.useCCD || !r.IsDynamic() || r.isSleeping) continue;
        const float speed = r.velocity.Magnitude();
        const float reach = speed * dt;
        const float size = cache_[i].IsSphere() ? cache_[i].r : std::min({cache_[i].e.x, cache_[i].e.y, cache_[i].e.z});
        if (reach <= size) continue;
        const RaycastHit h = Raycast(cache_[i].c, r.velocity, reach + size, i);
        if (h.hit && !col[h.entity].isTrigger) {
          const float allow = std::max(0.f, h.distance - size);
          tf[i].position += Normalized(r.velocity) * std::min(allow, reach) - r.velocity * dt;
        }
      }
    });
    lap(stats.ccdMs);

    // 7) Integracao de posicoes e rotacoes
    JobSystem::Get().ParallelFor(activeCount, 512, [&](size_t b, size_t e) {
      const float fullR2 = simLod.fullRadius * simLod.fullRadius;
      const float redScale = static_cast<float>(std::max<uint32_t>(1u, simLod.reducedDivisor));
      for (size_t idx = b; idx < e; ++idx) {
        const Entity i = activeIndices_[idx];
        Rigidbody& r = rb[i];
        if (r.IsStatic() || (r.isSleeping && !r.isKinematic)) continue;
        const float effDt = (simLod.enabled && (tf[i].position - simLod.focus).SqrMagnitude() > fullR2) ? (dt * redScale) : dt;
        tf[i].position += r.velocity * effDt;
        const Vec3 w = r.angularVelocity;
        if (w.SqrMagnitude() > 1e-12f) {
          const Quat dq{w.x * effDt * 0.5f, w.y * effDt * 0.5f, w.z * effDt * 0.5f, 0.f};
          const Quat q = dq * tf[i].rotation;
          tf[i].rotation =
              Quat{tf[i].rotation.x + q.x, tf[i].rotation.y + q.y, tf[i].rotation.z + q.z, tf[i].rotation.w + q.w}
                  .Normalized();
        }
        SanitizePose(tf[i]);
      }
    });

    // 8) Sono + Ilhas (Union-Find denso sobre activeCount em vez de O(N))
    if (!enableIslands || n == 0) {
      for (size_t idx = 0; idx < activeCount; ++idx) {
        const Entity i = activeIndices_[idx];
        Rigidbody& r = rb[i];
        if (!r.IsDynamic() || r.isSleeping) {
          if (!r.isSleeping) ++stats.awake;
          continue;
        }
        const float thr2 = r.sleepThreshold * r.sleepThreshold;
        if (r.velocity.SqrMagnitude() < thr2 && r.angularVelocity.SqrMagnitude() < thr2) {
          r.sleepTimer += dt;
          if (r.sleepTimer > 0.5f) {
            r.isSleeping = true;
            r.velocity = r.angularVelocity = {};
          }
        } else {
          r.sleepTimer = 0.f;
        }
        if (!r.isSleeping) ++stats.awake;
      }
    } else {
      UpdateIslandsAndSleepDense(rb, n, dt);
    }

    if (enableAdaptiveStep) {
      std::atomic<bool> fast{false};
      const float lin2 = slowSpeed * slowSpeed, ang2 = slowAngular * slowAngular;
      JobSystem::Get().ParallelFor(activeCount, 2048, [&](size_t b, size_t e) {
        if (fast.load(std::memory_order_relaxed)) return;
        for (size_t k = b; k < e; ++k) {
          const Rigidbody& r = rb[activeIndices_[k]];
          if (r.velocity.SqrMagnitude() > lin2 || r.angularVelocity.SqrMagnitude() > ang2) {
            fast.store(true, std::memory_order_relaxed);
            return;
          }
        }
      });
      slowHold_ = (fast.load() || kinematicCount_ > 0) ? 0 : std::min(slowHold_ + 1, 1 << 20);
    }

    // 9) Eventos Enter/Stay/Exit por two-pointer merge O(P) em EventRingBuffer O(1)
    {
      size_t i = 0, j = 0;
      while (i < curPairs_.size() && j < prevPairs_.size()) {
        if (curPairs_[i].key < prevPairs_[j].key) {
          const auto& p = curPairs_[i++].info;
          PushEvent({p.a, p.b, p.p, p.n, p.impulse, CollisionType::Enter, p.trigger});
        } else if (prevPairs_[j].key < curPairs_[i].key) {
          const auto& p = prevPairs_[j++].info;
          PushEvent({p.a, p.b, {}, {}, 0.f, CollisionType::Exit, p.trigger});
        } else {
          const auto& p = curPairs_[i++].info;
          ++j;
          if (emitStayEvents) PushEvent({p.a, p.b, p.p, p.n, p.impulse, CollisionType::Stay, p.trigger});
        }
      }
      while (i < curPairs_.size()) {
        const auto& p = curPairs_[i++].info;
        PushEvent({p.a, p.b, p.p, p.n, p.impulse, CollisionType::Enter, p.trigger});
      }
      while (j < prevPairs_.size()) {
        const auto& p = prevPairs_[j++].info;
        PushEvent({p.a, p.b, {}, {}, 0.f, CollisionType::Exit, p.trigger});
      }
    }
    prevPairs_.swap(curPairs_);
    lap(stats.finishMs);
  }

  static float c0Up(const Vec3& n) noexcept { return n.y; }
  static uint64_t Key(Entity a, Entity b) noexcept {
    if (a > b) std::swap(a, b);
    return (static_cast<uint64_t>(a) << 32) | b;
  }
  const PhysicsMaterial& Mat(uint16_t id) const noexcept { return materials[id < materials.size() ? id : 0]; }
  void PushEvent(const CollisionEvent& ev) {
    if (events_.Push(ev)) ++stats.droppedEvents;
  }
  void RebuildActivityRegistry(const std::vector<Rigidbody>& rb, const std::vector<Collider>& col, size_t n) {
    activity_.Clear();
    regMask_.assign(n, 0);
    for (size_t i = 0; i < n; ++i) {
      uint8_t m = 0;
      if (col[i].enabled && rb[i].IsDynamic() && !rb[i].isSleeping) {
        m |= kRegAwake;
        activity_.awakeBodies.push_back(static_cast<Entity>(i));
      } else if (col[i].enabled && rb[i].isKinematic) {
        m |= kRegKin;
        activity_.movingKinematics.push_back(static_cast<Entity>(i));
      }
      if (col[i].hullLods != nullptr) {
        m |= kRegLod;
        activity_.lodBodies.push_back(static_cast<Entity>(i));
      }
      regMask_[i] = m;
    }
    registryReady_ = true;
  }

  static SymMat3 InvInertiaWorldSym(const Rigidbody& r, const Mat3& R) noexcept {
    SymMat3 out{};
    if (!r.IsDynamic() || r.freezeRotation) return out;
    const float dx = r.inverseInertiaLocal.x, dy = r.inverseInertiaLocal.y, dz = r.inverseInertiaLocal.z;
    const Vec3& r0 = R.r[0];
    const Vec3& r1 = R.r[1];
    const Vec3& r2 = R.r[2];
    out.m00 = r0.x * dx * r0.x + r0.y * dy * r0.y + r0.z * dz * r0.z;
    out.m01 = r0.x * dx * r1.x + r0.y * dy * r1.y + r0.z * dz * r1.z;
    out.m02 = r0.x * dx * r2.x + r0.y * dy * r2.y + r0.z * dz * r2.z;
    out.m11 = r1.x * dx * r1.x + r1.y * dy * r1.y + r1.z * dz * r1.z;
    out.m12 = r1.x * dx * r2.x + r1.y * dy * r2.y + r1.z * dz * r2.z;
    out.m22 = r2.x * dx * r2.x + r2.y * dy * r2.y + r2.z * dz * r2.z;
    return out;
  }

  // ------------------------------------------------------------------ narrow-phase
  static void ViewOf(const Shape& s, ConvexView& v) {
    if (s.hull) BuildConvexView(*s.hull, s.R, s.c, Vec3{s.hs[0], s.hs[1], s.hs[2]}, v);
    else if (s.IsCyl()) BuildCylinderView(s.R, s.c, s.r, s.hh, v);
    else BuildBoxView(s.R, s.c, s.e, v);
  }

  static bool CollideHull(const Shape& A, const Shape& B, std::vector<Pt>& out) {
    if (A.IsSphere() || B.IsSphere()) {
      const Shape& S = A.IsSphere() ? A : B;
      const Shape& X = A.IsSphere() ? B : A;
      ConvexView xv;
      ViewOf(X, xv);
      ConvexContact cc;
      if (!SphereConvexCollide(S.c, S.r, xv, cc)) return false;
      out.push_back({cc.p, A.IsSphere() ? cc.n : -cc.n, cc.depth});
      return true;
    }
    ConvexView av, bv;
    ViewOf(A, av);
    ViewOf(B, bv);
    ConvexContact cc[kConvexMaxContacts];
    const int n = ConvexCollide(av, bv, cc);
    for (int i = 0; i < n; ++i) out.push_back({cc[i].p, cc[i].n, cc[i].depth});
    return n > 0;
  }

  bool Collide(const Shape& A, const Shape& B, std::vector<Pt>& out) const {
    if (A.hull || B.hull || A.IsCyl() || B.IsCyl()) return CollideHull(A, B, out);
    if (A.IsSphere() && B.IsSphere()) return SphereSphere(A, B, out);
    if (A.IsSphere()) return SphereBox(A, B, out);
    if (B.IsSphere()) {
      const size_t first = out.size();
      if (!SphereBox(B, A, out)) return false;
      for (size_t i = first; i < out.size(); ++i) out[i].n = -out[i].n;
      return true;
    }
    return BoxBox(A, B, out);
  }

  static bool SphereSphere(const Shape& A, const Shape& B, std::vector<Pt>& out) {
    const Vec3 d = B.c - A.c;
    const float dist = d.Magnitude(), rr = A.r + B.r;
    if (dist >= rr) return false;
    const Vec3 n = dist > 1e-6f ? d * (1.f / dist) : Vec3{0.f, 1.f, 0.f};
    out.push_back({A.c + n * (A.r - (rr - dist) * 0.5f), n, rr - dist});
    return true;
  }

  static bool SphereBox(const Shape& S, const Shape& X, std::vector<Pt>& out) {
    const Vec3 rel = S.c - X.c;
    const Vec3 p = X.R.Transposed() * rel;
    Vec3 q{std::clamp(p.x, -X.e.x, X.e.x), std::clamp(p.y, -X.e.y, X.e.y), std::clamp(p.z, -X.e.z, X.e.z)};
    Vec3 nLocal;
    float depth;
    const Vec3 d = p - q;
    const float dist = d.Magnitude();
    if (dist > 1e-6f) {
      if (dist >= S.r) return false;
      nLocal = d * (1.f / dist);
      depth = S.r - dist;
    } else {
      const float dx = X.e.x - std::fabs(p.x), dy = X.e.y - std::fabs(p.y), dz = X.e.z - std::fabs(p.z);
      if (dx <= dy && dx <= dz) {
        nLocal = {p.x >= 0.f ? 1.f : -1.f, 0.f, 0.f};
        q.x = nLocal.x * X.e.x;
        depth = S.r + dx;
      } else if (dy <= dz) {
        nLocal = {0.f, p.y >= 0.f ? 1.f : -1.f, 0.f};
        q.y = nLocal.y * X.e.y;
        depth = S.r + dy;
      } else {
        nLocal = {0.f, 0.f, p.z >= 0.f ? 1.f : -1.f};
        q.z = nLocal.z * X.e.z;
        depth = S.r + dz;
      }
    }
    const Vec3 nBoxToSphere = X.R * nLocal;
    out.push_back({X.c + X.R * q, -nBoxToSphere, depth});
    return true;
  }

  static bool BoxBox(const Shape& A, const Shape& B, std::vector<Pt>& out) {
    const Vec3 Aax[3] = {A.R.Col(0), A.R.Col(1), A.R.Col(2)}, Bax[3] = {B.R.Col(0), B.R.Col(1), B.R.Col(2)};
    const float ae[3] = {A.e.x, A.e.y, A.e.z}, be[3] = {B.e.x, B.e.y, B.e.z};
    const Vec3 T = B.c - A.c;
    float best = 1e30f;
    Vec3 bn;
    int kind = 0, ia = 0, ib = 0;
    auto test = [&](Vec3 L, bool edge, int i, int j) {
      const float len = L.Magnitude();
      if (len < 1e-6f) return true;
      L = L * (1.f / len);
      float ra = 0.f, rb = 0.f;
      for (int k = 0; k < 3; ++k) {
        ra += ae[k] * std::fabs(Dot(Aax[k], L));
        rb += be[k] * std::fabs(Dot(Bax[k], L));
      }
      const float dist = std::fabs(Dot(T, L)), ov = ra + rb - dist;
      if (ov < 0.f) return false;
      const float score = edge ? ov * 1.05f + 1e-4f : ov;
      if (score < best) {
        best = score;
        bn = Dot(T, L) >= 0.f ? L : -L;
        kind = edge ? 1 : 0;
        ia = i;
        ib = j;
      }
      return true;
    };
    for (int i = 0; i < 3; ++i)
      if (!test(Aax[i], false, i, 0)) return false;
    for (int i = 0; i < 3; ++i)
      if (!test(Bax[i], false, 0, i)) return false;
    for (int i = 0; i < 3; ++i)
      for (int j = 0; j < 3; ++j)
        if (!test(Cross(Aax[i], Bax[j]), true, i, j)) return false;

    float raN = 0.f, rbN = 0.f;
    for (int k = 0; k < 3; ++k) {
      raN += ae[k] * std::fabs(Dot(Aax[k], bn));
      rbN += be[k] * std::fabs(Dot(Bax[k], bn));
    }
    const size_t first = out.size();
    auto inside = [&](const Shape& S, const Vec3& pt) {
      const Vec3 l = S.R.Transposed() * (pt - S.c);
      return std::fabs(l.x) <= S.e.x + 1e-3f && std::fabs(l.y) <= S.e.y + 1e-3f && std::fabs(l.z) <= S.e.z + 1e-3f;
    };
    for (int s = 0; s < 8; ++s) {
      const Vec3 v =
          B.c + Bax[0] * ((s & 1) ? be[0] : -be[0]) + Bax[1] * ((s & 2) ? be[1] : -be[1]) + Bax[2] * ((s & 4) ? be[2] : -be[2]);
      if (!inside(A, v)) continue;
      const float d = raN - Dot(v - A.c, bn);
      if (d > 0.f) out.push_back({v, bn, d});
    }
    for (int s = 0; s < 8; ++s) {
      const Vec3 v =
          A.c + Aax[0] * ((s & 1) ? ae[0] : -ae[0]) + Aax[1] * ((s & 2) ? ae[1] : -ae[1]) + Aax[2] * ((s & 4) ? ae[2] : -ae[2]);
      if (!inside(B, v)) continue;
      const float d = Dot(v - B.c, bn) + rbN;
      if (d <= 0.f) continue;
      bool dup = false;
      for (size_t q = first; q < out.size(); ++q) {
        if ((v - out[q].p).SqrMagnitude() < 1e-3f) {
          dup = true;
          break;
        }
      }
      if (!dup) out.push_back({v, bn, d});
    }
    if (out.size() == first) {
      Vec3 mid;
      if (kind == 0) {
        auto clampToObb = [](const Shape& S, const Vec3& pt) noexcept {
          const Vec3 l = S.R.Transposed() * (pt - S.c);
          const Vec3 cl{std::clamp(l.x, -S.e.x, S.e.x), std::clamp(l.y, -S.e.y, S.e.y), std::clamp(l.z, -S.e.z, S.e.z)};
          return S.c + S.R * cl;
        };
        if (ae[0] + ae[1] + ae[2] <= be[0] + be[1] + be[2]) {
          const Vec3 pb = clampToObb(B, A.c);
          const Vec3 pa = clampToObb(A, pb);
          mid = (pa + pb) * 0.5f;
        } else {
          const Vec3 pa = clampToObb(A, B.c);
          const Vec3 pb = clampToObb(B, pa);
          mid = (pa + pb) * 0.5f;
        }
      } else {
        Vec3 pa = A.c, pb = B.c;
        for (int k = 0; k < 3; ++k) {
          if (k == ia) continue;
          pa += Aax[k] * (Dot(Aax[k], bn) > 0.f ? ae[k] : -ae[k]);
        }
        for (int k = 0; k < 3; ++k) {
          if (k == ib) continue;
          pb += Bax[k] * (Dot(Bax[k], bn) > 0.f ? -be[k] : be[k]);
        }
        mid = (pa + pb) * 0.5f;
        const Vec3 d1 = Aax[ia], d2 = Bax[ib], r = pa - pb;
        const float a = Dot(d1, d1), e2 = Dot(d2, d2), b2 = Dot(d1, d2), c = Dot(d1, r), f = Dot(d2, r), den = a * e2 - b2 * b2;
        if (std::fabs(den) > 1e-8f) {
          const float s = (b2 * f - c * e2) / den, t = (a * f - b2 * c) / den;
          mid = ((pa + d1 * s) + (pb + d2 * t)) * 0.5f;
        }
      }
      out.push_back({mid, bn, std::max(best, 1e-4f)});
    }
    if (out.size() - first > kMaxManifoldPoints) {
      std::stable_sort(out.begin() + static_cast<long>(first), out.end(), [](const Pt& x, const Pt& y) { return x.depth > y.depth; });
      out.resize(first + kMaxManifoldPoints);
    }
    return true;
  }

  bool RayBody(Entity e, const Vec3& o, const Vec3& d, float maxT, const RaycastFilter& f, float& tOut, Vec3& nOut) const {
    if (e >= cache_.size() || e == f.ignore) return false;
    const Shape& S = cache_[e];
    if (!S.IsValid()) return false;
    if (((f.layerMask >> (S.layer & 31u)) & 1u) == 0u) return false;
    if (S.IsTrigger() && (f.triggers == QueryTriggerInteraction::Ignore ||
                          (f.triggers == QueryTriggerInteraction::UseGlobal && !queryTriggersByDefault)))
      return false;
    bool inside = false;
    if (!RayShape(S, o, d, maxT, tOut, nOut, &inside)) return false;
    return !(f.ignoreBackface && inside);
  }

  static bool RayShape(const Shape& S, const Vec3& o, const Vec3& d, float maxT, float& tOut, Vec3& nOut,
                       bool* startsInside = nullptr) {
    if (S.IsSphere()) {
      const Vec3 oc = o - S.c;
      const float b = Dot(oc, d), c = Dot(oc, oc) - S.r * S.r, disc = b * b - c;
      if (disc < 0.f) return false;
      float t = -b - std::sqrt(disc);
      bool in = false;
      if (t < 0.f) {
        t = -b + std::sqrt(disc);
        in = true;
        if (t < 0.f) return false;
      }
      if (t > maxT) return false;
      tOut = t;
      nOut = Normalized(o + d * t - S.c);
      if (startsInside) *startsInside = in;
      return true;
    }
    if (S.hull) return RayConvex(*S.hull, S.R, S.c, Vec3{S.hs[0], S.hs[1], S.hs[2]}, o, d, maxT, tOut, nOut, startsInside);
    if (S.IsCyl()) return RayCylinder(S.R, S.c, S.r, S.hh, o, d, maxT, tOut, nOut, startsInside);
    const Mat3 Rt = S.R.Transposed();
    const Vec3 lo = Rt * (o - S.c), ld = Rt * d;
    float t0 = 0.f, t1 = maxT;
    int axis = -1;
    float sgn = 1.f;
    for (int i = 0; i < 3; ++i) {
      const float oi = At(lo, i), di = At(ld, i), ei = At(S.e, i);
      if (std::fabs(di) < 1e-9f) {
        if (std::fabs(oi) > ei) return false;
        continue;
      }
      float a = (-ei - oi) / di, b = (ei - oi) / di, s = -1.f;
      if (a > b) {
        std::swap(a, b);
        s = 1.f;
      }
      if (a > t0) {
        t0 = a;
        axis = i;
        sgn = s;
      }
      t1 = std::min(t1, b);
      if (t0 > t1) return false;
    }
    tOut = t0;
    Vec3 nl{};
    if (axis == 0) nl.x = sgn;
    else if (axis == 1) nl.y = sgn;
    else if (axis == 2) nl.z = sgn;
    else nl = {0.f, 1.f, 0.f};
    nOut = S.R * nl;
    if (startsInside) *startsInside = axis < 0;
    return true;
  }

  // ------------------------------------------------------------------ Solver SoA + AoSoA (WS-02)
  void BuildSolverStorage(const std::vector<Rigidbody>& rb, size_t n) {
    if (solverStamp_.size() < n) {
      solverSlot_.resize(n, 0);
      solverStamp_.resize(n, 0);
    }
    solverStorage_.ClearSolverHot();
    solverStorage_.ReserveSolverHot(std::min(n + 1, contacts_.size() * 2 + 1));

    // Slot 0 = corpo fixo/estatico imutavel (velocidade zero, massa infinita)
    solverStorage_.linearVelocity.push_back({0.f, 0.f, 0.f});
    solverStorage_.angularVelocity.push_back({0.f, 0.f, 0.f});
    solverStorage_.inverseMass.push_back(0.f);
    solverStorage_.inverseInertiaWorld.push_back(SymMat3{});
    solverStorage_.entityIndex.push_back(kNoEntity);

    // 1) Corpos cinematicos em movimento que participam de contatos entram em [1 .. firstDynamicSlot_ - 1] (somente leitura no solver)
    for (const Contact& c : contacts_) {
      const Entity ents[2] = {c.a, c.b};
      for (Entity e : ents) {
        if (solverStamp_[e] == frameStamp_) continue;
        const Rigidbody& r = rb[e];
        if (r.IsDynamic()) continue;
        solverStamp_[e] = frameStamp_;
        if (r.isKinematic && (r.velocity.SqrMagnitude() > 0.f || r.angularVelocity.SqrMagnitude() > 0.f)) {
          const uint32_t slot = static_cast<uint32_t>(solverStorage_.linearVelocity.size());
          solverSlot_[e] = slot;
          solverStorage_.linearVelocity.push_back(r.velocity);
          solverStorage_.angularVelocity.push_back(r.angularVelocity);
          solverStorage_.inverseMass.push_back(0.f);
          solverStorage_.inverseInertiaWorld.push_back(SymMat3{});
          solverStorage_.entityIndex.push_back(e);
        } else {
          solverSlot_[e] = 0u;
        }
      }
    }

    firstDynamicSlot_ = static_cast<uint32_t>(solverStorage_.linearVelocity.size());

    // 2) Corpos dinamicos distintos em contato entram em [firstDynamicSlot_ .. solverBodyCount - 1]
    for (Contact& c : contacts_) {
      const Entity ents[2] = {c.a, c.b};
      uint32_t* slots[2] = {&c.sa, &c.sb};
      for (int k = 0; k < 2; ++k) {
        const Entity e = ents[k];
        if (solverStamp_[e] != frameStamp_) {
          solverStamp_[e] = frameStamp_;
          const uint32_t slot = static_cast<uint32_t>(solverStorage_.linearVelocity.size());
          solverSlot_[e] = slot;
          solverStorage_.linearVelocity.emplace_back();
          solverStorage_.angularVelocity.emplace_back();
          solverStorage_.inverseMass.push_back(0.f);
          solverStorage_.inverseInertiaWorld.emplace_back();
          solverStorage_.entityIndex.push_back(e);
        }
        *slots[k] = solverSlot_[e];
      }
    }

    const size_t dynCount = solverStorage_.linearVelocity.size() - firstDynamicSlot_;
    JobSystem::Get().ParallelFor(dynCount, 512, [&](size_t b, size_t e) {
      for (size_t k = b; k < e; ++k) {
        const size_t s = firstDynamicSlot_ + k;
        const Entity id = solverStorage_.entityIndex[s];
        const Rigidbody& r = rb[id];
        solverStorage_.linearVelocity[s] = r.velocity;
        solverStorage_.angularVelocity[s] = r.angularVelocity;
        solverStorage_.inverseMass[s] = r.inverseMass;
        solverStorage_.inverseInertiaWorld[s] = InvInertiaWorldSym(r, cache_[id].R);
      }
    });
  }

  void PreSolveDense(const std::vector<Transform>& tf, float dt) {
    float softMassScale = 1.f, softImpulseScale = 0.f, softBiasRate = baumgarte / dt;
    if (enableSoftConstraints) {
      const float omega = 2.f * 3.14159265f * contactHertz;
      const float a1 = 2.f * contactDampingRatio + omega * dt;
      const float a2 = dt * omega * a1;
      softMassScale = a2 / (1.f + a2);
      softImpulseScale = 1.f / (1.f + a2);
      softBiasRate = omega / a1;
    }

    JobSystem::Get().ParallelFor(contacts_.size(), 256, [&](size_t b, size_t e) {
      for (size_t i = b; i < e; ++i) {
        auto& c = contacts_[i];
        const uint32_t sa = c.sa, sb = c.sb;
        const float ima = solverStorage_.inverseMass[sa];
        const float imb = solverStorage_.inverseMass[sb];
        const SymMat3& IA = solverStorage_.inverseInertiaWorld[sa];
        const SymMat3& IB = solverStorage_.inverseInertiaWorld[sb];
        c.invMassA = ima;
        c.invMassB = imb;

        const Vec3 ra = c.p - tf[c.a].position;
        const Vec3 rbRel = c.p - tf[c.b].position;

        c.jwaN = Cross(ra, c.n);
        c.jwbN = Cross(rbRel, c.n);
        c.wwaN = IA * c.jwaN;
        c.wwbN = IB * c.jwbN;
        const float kn = ima + imb + Dot(c.wwaN, c.jwaN) + Dot(c.wwbN, c.jwbN);
        c.normalMass = (kn > 1e-9f ? 1.f / kn : 0.f) * softMassScale;
        c.impulseSoftScale = softImpulseScale;

        const Vec3& va = solverStorage_.linearVelocity[sa];
        const Vec3& wa = solverStorage_.angularVelocity[sa];
        const Vec3& vb = solverStorage_.linearVelocity[sb];
        const Vec3& wb = solverStorage_.angularVelocity[sb];
        const Vec3 vrel = (vb + Cross(wb, rbRel)) - (va + Cross(wa, ra));
        const float vn = Dot(vrel, c.n);
        const float pen = std::max(c.depth - slop, 0.f);
        c.bias = std::min(4.f, softBiasRate * pen);
        if (vn < -restitutionThreshold) c.bias += -c.e * vn;

        Vec3 t = vrel - c.n * vn;
        t = t.SqrMagnitude() > 1e-8f
                ? Normalized(t)
                : (std::fabs(c.n.x) > 0.9f ? Normalized(Cross(c.n, Vec3{0.f, 1.f, 0.f}))
                                           : Normalized(Cross(c.n, Vec3{1.f, 0.f, 0.f})));
        c.t1 = t;
        c.t2 = Normalized(Cross(c.n, t));

        c.jwaT1 = Cross(ra, c.t1);
        c.jwbT1 = Cross(rbRel, c.t1);
        c.wwaT1 = IA * c.jwaT1;
        c.wwbT1 = IB * c.jwbT1;
        const float kt1 = ima + imb + Dot(c.wwaT1, c.jwaT1) + Dot(c.wwbT1, c.jwbT1);
        c.tangentMass = kt1 > 1e-9f ? 1.f / kt1 : 0.f;

        c.jwaT2 = Cross(ra, c.t2);
        c.jwbT2 = Cross(rbRel, c.t2);
        c.wwaT2 = IA * c.jwaT2;
        c.wwbT2 = IB * c.jwbT2;
        const float kt2 = ima + imb + Dot(c.wwaT2, c.jwaT2) + Dot(c.wwbT2, c.jwbT2);
        c.tangentMass2 = kt2 > 1e-9f ? 1.f / kt2 : 0.f;

        c.jn = c.jt1 = c.jt2 = 0.f;
        if (enableWarmStarting && !warmCache_.empty()) {
          const uint64_t pairKey = Key(c.a, c.b);
          const auto it = std::lower_bound(warmCache_.begin(), warmCache_.end(), pairKey,
                                           [](const WarmEntry& e, uint64_t key) { return e.key < key; });
          if (it != warmCache_.end() && it->key == pairKey) {
            const WarmPoint* wp = warmPts_.data() + it->first;
            float bestD2 = 0.04f;
            int bestM = -1;
            for (uint8_t m = 0; m < it->count; ++m) {
              const float d2 = (c.p - wp[m].p).SqrMagnitude();
              if (d2 < bestD2 && Dot(c.n, wp[m].n) > 0.9f) {
                bestD2 = d2;
                bestM = static_cast<int>(m);
              }
            }
            if (bestM >= 0) {
              c.jn = wp[bestM].jn * warmStartFactor;
              c.jt1 = wp[bestM].jt1 * warmStartFactor;
              c.jt2 = wp[bestM].jt2 * warmStartFactor;
            }
          }
        }
      }
    });
  }

  void ApplyWarmStartDense() {
    int warmCount = 0;
    for (const auto& c : contacts_) {
      if (c.jn <= 0.f && std::fabs(c.jt1) <= 0.f && std::fabs(c.jt2) <= 0.f) continue;
      ++warmCount;
      const Vec3 P = c.n * c.jn + c.t1 * c.jt1 + c.t2 * c.jt2;
      if (c.sa >= firstDynamicSlot_) {
        solverStorage_.linearVelocity[c.sa] -= P * c.invMassA;
        solverStorage_.angularVelocity[c.sa] -= c.wwaN * c.jn + c.wwaT1 * c.jt1 + c.wwaT2 * c.jt2;
      }
      if (c.sb >= firstDynamicSlot_) {
        solverStorage_.linearVelocity[c.sb] += P * c.invMassB;
        solverStorage_.angularVelocity[c.sb] += c.wwbN * c.jn + c.wwbT1 * c.jt1 + c.wwbT2 * c.jt2;
      }
    }
    stats.warmStartedContacts += warmCount;
  }

  void BuildSimdBatches() {
    for (uint32_t colIdx = 0; colIdx < ConstraintColorGraph::kMaxColors - 1; ++colIdx) {
      const auto& bucket = colorGraph_.buckets[colIdx];
      auto& batches = colorBatches_[colIdx];
      const size_t numBatches = (bucket.size() + 3) / 4;
      batches.resize(numBatches);
      if (numBatches == 0) continue;

      JobSystem::Get().ParallelFor(numBatches, 32, [&](size_t bb, size_t be) {
        for (size_t bi = bb; bi < be; ++bi) {
          ContactSimdBatch4& batch = batches[bi];
          const size_t base = bi * 4;
          const uint8_t lanes = static_cast<uint8_t>(std::min<size_t>(4, bucket.size() - base));
          batch.laneCount = lanes;
          for (uint8_t l = 0; l < 4; ++l) {
            if (l < lanes) {
              const uint32_t cIdx = bucket[base + l];
              const Contact& c = contacts_[cIdx];
              batch.bodyA[l] = c.sa;
              batch.bodyB[l] = c.sb;
              batch.contactIdx[l] = cIdx;

              batch.nx[l] = c.n.x;
              batch.ny[l] = c.n.y;
              batch.nz[l] = c.n.z;
              batch.t1x[l] = c.t1.x;
              batch.t1y[l] = c.t1.y;
              batch.t1z[l] = c.t1.z;
              batch.t2x[l] = c.t2.x;
              batch.t2y[l] = c.t2.y;
              batch.t2z[l] = c.t2.z;

              batch.jwaNx[l] = c.jwaN.x;
              batch.jwaNy[l] = c.jwaN.y;
              batch.jwaNz[l] = c.jwaN.z;
              batch.jwbNx[l] = c.jwbN.x;
              batch.jwbNy[l] = c.jwbN.y;
              batch.jwbNz[l] = c.jwbN.z;
              batch.jwaT1x[l] = c.jwaT1.x;
              batch.jwaT1y[l] = c.jwaT1.y;
              batch.jwaT1z[l] = c.jwaT1.z;
              batch.jwbT1x[l] = c.jwbT1.x;
              batch.jwbT1y[l] = c.jwbT1.y;
              batch.jwbT1z[l] = c.jwbT1.z;
              batch.jwaT2x[l] = c.jwaT2.x;
              batch.jwaT2y[l] = c.jwaT2.y;
              batch.jwaT2z[l] = c.jwaT2.z;
              batch.jwbT2x[l] = c.jwbT2.x;
              batch.jwbT2y[l] = c.jwbT2.y;
              batch.jwbT2z[l] = c.jwbT2.z;

              batch.wwaNx[l] = c.wwaN.x;
              batch.wwaNy[l] = c.wwaN.y;
              batch.wwaNz[l] = c.wwaN.z;
              batch.wwbNx[l] = c.wwbN.x;
              batch.wwbNy[l] = c.wwbN.y;
              batch.wwbNz[l] = c.wwbN.z;
              batch.wwaT1x[l] = c.wwaT1.x;
              batch.wwaT1y[l] = c.wwaT1.y;
              batch.wwaT1z[l] = c.wwaT1.z;
              batch.wwbT1x[l] = c.wwbT1.x;
              batch.wwbT1y[l] = c.wwbT1.y;
              batch.wwbT1z[l] = c.wwbT1.z;
              batch.wwaT2x[l] = c.wwaT2.x;
              batch.wwaT2y[l] = c.wwaT2.y;
              batch.wwaT2z[l] = c.wwaT2.z;
              batch.wwbT2x[l] = c.wwbT2.x;
              batch.wwbT2y[l] = c.wwbT2.y;
              batch.wwbT2z[l] = c.wwbT2.z;

              batch.invMassA[l] = c.invMassA;
              batch.invMassB[l] = c.invMassB;
              batch.normalMass[l] = c.normalMass;
              batch.tangentMass1[l] = c.tangentMass;
              batch.tangentMass2[l] = c.tangentMass2;
              batch.bias[l] = c.bias;
              batch.softScale[l] = c.impulseSoftScale;
              batch.mu[l] = c.mu;
              batch.jn[l] = c.jn;
              batch.jt1[l] = c.jt1;
              batch.jt2[l] = c.jt2;
            } else {
              batch.bodyA[l] = 0u;
              batch.bodyB[l] = 0u;
              batch.contactIdx[l] = 0u;
              batch.invMassA[l] = 0.f;
              batch.invMassB[l] = 0.f;
              batch.normalMass[l] = 0.f;
              batch.tangentMass1[l] = 0.f;
              batch.tangentMass2[l] = 0.f;
              batch.bias[l] = 0.f;
              batch.softScale[l] = 0.f;
              batch.mu[l] = 0.f;
              batch.jn[l] = 0.f;
              batch.jt1[l] = 0.f;
              batch.jt2[l] = 0.f;
            }
          }
        }
      });
    }
  }

  void SolveSingleContactDense(Contact& c) {
    Vec3 va = solverStorage_.linearVelocity[c.sa];
    Vec3 wa = solverStorage_.angularVelocity[c.sa];
    Vec3 vb = solverStorage_.linearVelocity[c.sb];
    Vec3 wb = solverStorage_.angularVelocity[c.sb];

    // Resolve atrito (tangentes) ANTES do impulso normal (padrao Box2D v3): usa o estado de velocidades ja equilibrado
    // pelos 4 cantos da iteracao anterior e garante que a nao-penetracao normal seja a ultima projecao satisfeita.
    const float maxF = c.mu * c.jn;
    {
      const float vt1 = Dot(vb - va, c.t1) + Dot(wb, c.jwbT1) - Dot(wa, c.jwaT1);
      float dj = -c.tangentMass * vt1;
      const float old = c.jt1;
      c.jt1 = std::clamp(old + dj, -maxF, maxF);
      dj = c.jt1 - old;
      va -= c.t1 * (c.invMassA * dj);
      wa -= c.wwaT1 * dj;
      vb += c.t1 * (c.invMassB * dj);
      wb += c.wwbT1 * dj;
    }

    {
      const float vt2 = Dot(vb - va, c.t2) + Dot(wb, c.jwbT2) - Dot(wa, c.jwaT2);
      float dj = -c.tangentMass2 * vt2;
      const float old = c.jt2;
      c.jt2 = std::clamp(old + dj, -maxF, maxF);
      dj = c.jt2 - old;
      va -= c.t2 * (c.invMassA * dj);
      wa -= c.wwaT2 * dj;
      vb += c.t2 * (c.invMassB * dj);
      wb += c.wwbT2 * dj;
    }

    {
      const float vn = Dot(vb - va, c.n) + Dot(wb, c.jwbN) - Dot(wa, c.jwaN);
      float dj = c.normalMass * (c.bias - vn) - c.impulseSoftScale * c.jn;
      const float old = c.jn;
      c.jn = std::max(0.f, old + dj);
      dj = c.jn - old;
      va -= c.n * (c.invMassA * dj);
      wa -= c.wwaN * dj;
      vb += c.n * (c.invMassB * dj);
      wb += c.wwbN * dj;
    }

    if (c.sa >= firstDynamicSlot_) {
      solverStorage_.linearVelocity[c.sa] = va;
      solverStorage_.angularVelocity[c.sa] = wa;
    }
    if (c.sb >= firstDynamicSlot_) {
      solverStorage_.linearVelocity[c.sb] = vb;
      solverStorage_.angularVelocity[c.sb] = wb;
    }
  }

#ifdef NEWTOON_SIMD_SSE2
  static inline __m128 LoadVec3x4Component(const Vec3& v0, const Vec3& v1, const Vec3& v2, const Vec3& v3,
                                           __m128& outX, __m128& outY, __m128& outZ) noexcept {
    __m128 r0 = _mm_setr_ps(v0.x, v0.y, v0.z, 0.f);
    __m128 r1 = _mm_setr_ps(v1.x, v1.y, v1.z, 0.f);
    __m128 r2 = _mm_setr_ps(v2.x, v2.y, v2.z, 0.f);
    __m128 r3 = _mm_setr_ps(v3.x, v3.y, v3.z, 0.f);
    _MM_TRANSPOSE4_PS(r0, r1, r2, r3);
    outX = r0;
    outY = r1;
    outZ = r2;
    return r3;
  }

  // Kernel AoSoA 4-wide puro em registradores XMM: carrega velocidades uma vez, resolve Normal + Tangente 1 + Tangente 2
  // inteiramente em SIMD vertical sem tocar na RAM entre eixos e grava de volta apenas nos corpos dinamicos.
  void SolveBatch4AoSoA(ContactSimdBatch4& b) {
    const auto& lv = solverStorage_.linearVelocity;
    const auto& av = solverStorage_.angularVelocity;
    const uint32_t a0 = b.bodyA[0], a1 = b.bodyA[1], a2 = b.bodyA[2], a3 = b.bodyA[3];
    const uint32_t b0 = b.bodyB[0], b1 = b.bodyB[1], b2 = b.bodyB[2], b3 = b.bodyB[3];

    __m128 vax, vay, vaz, wax, way, waz, vbx, vby, vbz, wbx, wby, wbz;
    LoadVec3x4Component(lv[a0], lv[a1], lv[a2], lv[a3], vax, vay, vaz);
    LoadVec3x4Component(av[a0], av[a1], av[a2], av[a3], wax, way, waz);
    LoadVec3x4Component(lv[b0], lv[b1], lv[b2], lv[b3], vbx, vby, vbz);
    LoadVec3x4Component(av[b0], av[b1], av[b2], av[b3], wbx, wby, wbz);

    const __m128 zero = _mm_setzero_ps();
    const __m128 ima = _mm_load_ps(b.invMassA);
    const __m128 imb = _mm_load_ps(b.invMassB);

    auto projectRelVel = [&](const float* dx, const float* dy, const float* dz, const float* jwax, const float* jway,
                             const float* jwaz, const float* jwbx, const float* jwby, const float* jwbz) noexcept {
      const __m128 vx = _mm_sub_ps(vbx, vax);
      const __m128 vy = _mm_sub_ps(vby, vay);
      const __m128 vz = _mm_sub_ps(vbz, vaz);
      const __m128 lin = _mm_add_ps(_mm_add_ps(_mm_mul_ps(vx, _mm_load_ps(dx)), _mm_mul_ps(vy, _mm_load_ps(dy))),
                                    _mm_mul_ps(vz, _mm_load_ps(dz)));
      const __m128 angB = _mm_add_ps(_mm_add_ps(_mm_mul_ps(wbx, _mm_load_ps(jwbx)), _mm_mul_ps(wby, _mm_load_ps(jwby))),
                                     _mm_mul_ps(wbz, _mm_load_ps(jwbz)));
      const __m128 angA = _mm_add_ps(_mm_add_ps(_mm_mul_ps(wax, _mm_load_ps(jwax)), _mm_mul_ps(way, _mm_load_ps(jway))),
                                     _mm_mul_ps(waz, _mm_load_ps(jwaz)));
      return _mm_sub_ps(_mm_add_ps(lin, angB), angA);
    };

    auto applyImpulseReg = [&](__m128 delta, const float* dx, const float* dy, const float* dz, const float* wwax,
                               const float* wway, const float* wwaz, const float* wwbx, const float* wwby,
                               const float* wwbz) noexcept {
      const __m128 dX = _mm_load_ps(dx), dY = _mm_load_ps(dy), dZ = _mm_load_ps(dz);
      const __m128 da = _mm_mul_ps(ima, delta);
      const __m128 db = _mm_mul_ps(imb, delta);
      vax = _mm_sub_ps(vax, _mm_mul_ps(dX, da));
      vay = _mm_sub_ps(vay, _mm_mul_ps(dY, da));
      vaz = _mm_sub_ps(vaz, _mm_mul_ps(dZ, da));
      wax = _mm_sub_ps(wax, _mm_mul_ps(_mm_load_ps(wwax), delta));
      way = _mm_sub_ps(way, _mm_mul_ps(_mm_load_ps(wway), delta));
      waz = _mm_sub_ps(waz, _mm_mul_ps(_mm_load_ps(wwaz), delta));

      vbx = _mm_add_ps(vbx, _mm_mul_ps(dX, db));
      vby = _mm_add_ps(vby, _mm_mul_ps(dY, db));
      vbz = _mm_add_ps(vbz, _mm_mul_ps(dZ, db));
      wbx = _mm_add_ps(wbx, _mm_mul_ps(_mm_load_ps(wwbx), delta));
      wby = _mm_add_ps(wby, _mm_mul_ps(_mm_load_ps(wwby), delta));
      wbz = _mm_add_ps(wbz, _mm_mul_ps(_mm_load_ps(wwbz), delta));
    };

    // 1) Tangentes antes da Normal (padrao Box2D v3: evita chute lateral espurio por inclinacao transiente de um unico canto
    //    e preserva a projecao de nao-penetracao como ultima etapa de cada iteracao).
    const __m128 oldJn0 = _mm_load_ps(b.jn);
    const __m128 maxF = _mm_mul_ps(_mm_load_ps(b.mu), oldJn0);
    const __m128 minF = _mm_sub_ps(zero, maxF);

    // Tangente 1
    {
      const __m128 vt1 = projectRelVel(b.t1x, b.t1y, b.t1z, b.jwaT1x, b.jwaT1y, b.jwaT1z, b.jwbT1x, b.jwbT1y, b.jwbT1z);
      const __m128 oldJt1 = _mm_load_ps(b.jt1);
      const __m128 dj = _mm_sub_ps(zero, _mm_mul_ps(_mm_load_ps(b.tangentMass1), vt1));
      const __m128 newJt1 = _mm_min_ps(maxF, _mm_max_ps(minF, _mm_add_ps(oldJt1, dj)));
      const __m128 delta = _mm_sub_ps(newJt1, oldJt1);
      _mm_store_ps(b.jt1, newJt1);
      applyImpulseReg(delta, b.t1x, b.t1y, b.t1z, b.wwaT1x, b.wwaT1y, b.wwaT1z, b.wwbT1x, b.wwbT1y, b.wwbT1z);
    }

    // Tangente 2
    {
      const __m128 vt2 = projectRelVel(b.t2x, b.t2y, b.t2z, b.jwaT2x, b.jwaT2y, b.jwaT2z, b.jwbT2x, b.jwbT2y, b.jwbT2z);
      const __m128 oldJt2 = _mm_load_ps(b.jt2);
      const __m128 dj = _mm_sub_ps(zero, _mm_mul_ps(_mm_load_ps(b.tangentMass2), vt2));
      const __m128 newJt2 = _mm_min_ps(maxF, _mm_max_ps(minF, _mm_add_ps(oldJt2, dj)));
      const __m128 delta = _mm_sub_ps(newJt2, oldJt2);
      _mm_store_ps(b.jt2, newJt2);
      applyImpulseReg(delta, b.t2x, b.t2y, b.t2z, b.wwaT2x, b.wwaT2y, b.wwaT2z, b.wwbT2x, b.wwbT2y, b.wwbT2z);
    }

    // 2) Normal
    {
      const __m128 vn = projectRelVel(b.nx, b.ny, b.nz, b.jwaNx, b.jwaNy, b.jwaNz, b.jwbNx, b.jwbNy, b.jwbNz);
      const __m128 dj = _mm_sub_ps(_mm_mul_ps(_mm_load_ps(b.normalMass), _mm_sub_ps(_mm_load_ps(b.bias), vn)),
                                   _mm_mul_ps(_mm_load_ps(b.softScale), oldJn0));
      const __m128 newJn = _mm_max_ps(zero, _mm_add_ps(oldJn0, dj));
      const __m128 delta = _mm_sub_ps(newJn, oldJn0);
      _mm_store_ps(b.jn, newJn);
      applyImpulseReg(delta, b.nx, b.ny, b.nz, b.wwaNx, b.wwaNy, b.wwaNz, b.wwbNx, b.wwbNy, b.wwbNz);
    }

    // Transpoe de volta para AoS e escreve exclusivamente nos corpos dinamicos (zero escrita no slot estatico/cinematico)
    __m128 vaPad = zero, waPad = zero, vbPad = zero, wbPad = zero;
    _MM_TRANSPOSE4_PS(vax, vay, vaz, vaPad);
    _MM_TRANSPOSE4_PS(wax, way, waz, waPad);
    _MM_TRANSPOSE4_PS(vbx, vby, vbz, vbPad);
    _MM_TRANSPOSE4_PS(wbx, wby, wbz, wbPad);

    alignas(16) float vaOut[4][4], waOut[4][4], vbOut[4][4], wbOut[4][4];
    _mm_store_ps(vaOut[0], vax);
    _mm_store_ps(vaOut[1], vay);
    _mm_store_ps(vaOut[2], vaz);
    _mm_store_ps(vaOut[3], vaPad);
    _mm_store_ps(waOut[0], wax);
    _mm_store_ps(waOut[1], way);
    _mm_store_ps(waOut[2], waz);
    _mm_store_ps(waOut[3], waPad);
    _mm_store_ps(vbOut[0], vbx);
    _mm_store_ps(vbOut[1], vby);
    _mm_store_ps(vbOut[2], vbz);
    _mm_store_ps(vbOut[3], vbPad);
    _mm_store_ps(wbOut[0], wbx);
    _mm_store_ps(wbOut[1], wby);
    _mm_store_ps(wbOut[2], wbz);
    _mm_store_ps(wbOut[3], wbPad);

    for (uint8_t l = 0; l < b.laneCount; ++l) {
      const uint32_t sa = b.bodyA[l], sb = b.bodyB[l];
      if (sa >= firstDynamicSlot_) {
        solverStorage_.linearVelocity[sa] = {vaOut[l][0], vaOut[l][1], vaOut[l][2]};
        solverStorage_.angularVelocity[sa] = {waOut[l][0], waOut[l][1], waOut[l][2]};
      }
      if (sb >= firstDynamicSlot_) {
        solverStorage_.linearVelocity[sb] = {vbOut[l][0], vbOut[l][1], vbOut[l][2]};
        solverStorage_.angularVelocity[sb] = {wbOut[l][0], wbOut[l][1], wbOut[l][2]};
      }
    }
  }
#endif

  void SolveContactsColoredAoSoA() {
    for (uint32_t colIdx = 0; colIdx < ConstraintColorGraph::kMaxColors - 1; ++colIdx) {
      auto& batches = colorBatches_[colIdx];
      if (batches.empty()) continue;
      // Buckets pequenos (< 16 lotes = < 64 contatos) rodam inline na thread principal sem custo de acordar o pool (WS-05/4.1.D).
      if (batches.size() < 16) {
        for (size_t bi = 0; bi < batches.size(); ++bi) {
#ifdef NEWTOON_SIMD_SSE2
          SolveBatch4AoSoA(batches[bi]);
#else
          for (uint8_t l = 0; l < batches[bi].laneCount; ++l) SolveSingleContactDense(contacts_[batches[bi].contactIdx[l]]);
#endif
        }
      } else {
        JobSystem::Get().ParallelFor(batches.size(), 16, [&](size_t bb, size_t be) {
          for (size_t bi = bb; bi < be; ++bi) {
#ifdef NEWTOON_SIMD_SSE2
            SolveBatch4AoSoA(batches[bi]);
#else
            for (uint8_t l = 0; l < batches[bi].laneCount; ++l) SolveSingleContactDense(contacts_[batches[bi].contactIdx[l]]);
#endif
          }
        });
      }
    }
    for (uint32_t contactIdx : colorGraph_.buckets[ConstraintColorGraph::kMaxColors - 1]) {
      SolveSingleContactDense(contacts_[contactIdx]);
    }
  }

  void FlushSimdImpulsesAndBodies(std::vector<Rigidbody>& rb, bool flushBatches = true) {
#ifdef NEWTOON_SIMD_SSE2
    if (flushBatches) {
      for (uint32_t colIdx = 0; colIdx < ConstraintColorGraph::kMaxColors - 1; ++colIdx) {
        for (const ContactSimdBatch4& b : colorBatches_[colIdx]) {
          for (uint8_t l = 0; l < b.laneCount; ++l) {
            Contact& c = contacts_[b.contactIdx[l]];
            c.jn = b.jn[l];
            c.jt1 = b.jt1[l];
            c.jt2 = b.jt2[l];
          }
        }
      }
    }
#else
    (void)flushBatches;
#endif
    const size_t dynCount = solverStorage_.linearVelocity.size() - firstDynamicSlot_;
    JobSystem::Get().ParallelFor(dynCount, 512, [&](size_t b, size_t e) {
      for (size_t k = b; k < e; ++k) {
        const size_t s = firstDynamicSlot_ + k;
        const Entity id = solverStorage_.entityIndex[s];
        rb[id].velocity = solverStorage_.linearVelocity[s];
        rb[id].angularVelocity = solverStorage_.angularVelocity[s];
      }
    });
  }

  // Solver hibrido por ilhas (WS-05/4.1.D):
  // - Agrupa slots dinamicos em PhysicsIsland via Union-Find (estaticos/cinematicos NUNCA unem ilhas).
  // - Ilhas pequenas (<= kLargeIslandContacts): resolvidas em paralelo numa UNICA barreira para todas as iteracoes,
  //   mantendo corpos e contatos quentes em L1 (elimina dezenas de barreiras de thread-pool por passo).
  // - Ilhas grandes (> kLargeIslandContacts): particionadas via Graph Coloring + ContactSimdBatch4 AoSoA SSE2.
  void SolveIslandsHybrid(std::vector<Rigidbody>& rb) {
    const size_t solverCount = solverStorage_.linearVelocity.size();
    const size_t dynCount = solverCount > firstDynamicSlot_ ? (solverCount - firstDynamicSlot_) : 0;
    if (dynCount == 0) {
      solverIslands_.clear();
      return;
    }

    solverIslParent_.resize(dynCount);
    solverIslRank_.assign(dynCount, 0);
    for (size_t i = 0; i < dynCount; ++i) solverIslParent_[i] = static_cast<uint32_t>(i);

    auto findRoot = [&](uint32_t x) noexcept {
      while (solverIslParent_[x] != x) {
        solverIslParent_[x] = solverIslParent_[solverIslParent_[x]];
        x = solverIslParent_[x];
      }
      return x;
    };
    auto unite = [&](uint32_t a, uint32_t b) noexcept {
      uint32_t ra = findRoot(a), rbRoot = findRoot(b);
      if (ra == rbRoot) return;
      if (solverIslRank_[ra] < solverIslRank_[rbRoot]) std::swap(ra, rbRoot);
      solverIslParent_[rbRoot] = ra;
      if (solverIslRank_[ra] == solverIslRank_[rbRoot]) ++solverIslRank_[ra];
    };

    const size_t contactCount = contacts_.size();
    for (size_t i = 0; i < contactCount; ++i) {
      const uint32_t sa = contacts_[i].sa, sb = contacts_[i].sb;
      if (sa >= firstDynamicSlot_ && sb >= firstDynamicSlot_) {
        unite(sa - firstDynamicSlot_, sb - firstDynamicSlot_);
      }
    }

    // Mapeia cada raiz para um ID denso de ilha [0..islandCount-1] e conta corpos/contatos por ilha.
    solverIslId_.assign(dynCount, kNoEntity);
    solverIslands_.clear();
    for (size_t i = 0; i < dynCount; ++i) {
      const uint32_t r = findRoot(static_cast<uint32_t>(i));
      if (solverIslId_[r] == kNoEntity) {
        const uint32_t id = static_cast<uint32_t>(solverIslands_.size());
        solverIslId_[r] = id;
        PhysicsIsland isl{};
        isl.id = id;
        isl.awake = true;
        solverIslands_.push_back(isl);
      }
      ++solverIslands_[solverIslId_[r]].bodyCount;
    }

    const size_t islandCount = solverIslands_.size();
    contactIslId_.resize(contactCount);
    for (size_t i = 0; i < contactCount; ++i) {
      const uint32_t sa = contacts_[i].sa, sb = contacts_[i].sb;
      const uint32_t dynSlot = sa >= firstDynamicSlot_ ? (sa - firstDynamicSlot_) : (sb - firstDynamicSlot_);
      const uint32_t islId = solverIslId_[findRoot(dynSlot)];
      contactIslId_[i] = islId;
      ++solverIslands_[islId].contactCount;
    }

    uint32_t bOff = 0, cOff = 0;
    for (size_t id = 0; id < islandCount; ++id) {
      solverIslands_[id].bodyBegin = bOff;
      bOff += solverIslands_[id].bodyCount;
      solverIslands_[id].contactBegin = cOff;
      cOff += solverIslands_[id].contactCount;
    }

    // Espalha indices de contato nas fatias contiguas [contactBegin..contactBegin+contactCount) (zero vector por ilha)
    solverIslCursor_.resize(islandCount);
    for (size_t id = 0; id < islandCount; ++id) solverIslCursor_[id] = solverIslands_[id].contactBegin;
    islandContactOrder_.resize(contactCount);
    for (size_t i = 0; i < contactCount; ++i) {
      islandContactOrder_[solverIslCursor_[contactIslId_[i]]++] = static_cast<uint32_t>(i);
    }

    constexpr uint32_t kLargeIslandContacts = 128;
    smallIslands_.clear();
    largeIslandContacts_.clear();
    for (size_t id = 0; id < islandCount; ++id) {
      const PhysicsIsland& isl = solverIslands_[id];
      if (isl.contactCount == 0) continue;
      if (isl.contactCount <= kLargeIslandContacts) {
        smallIslands_.push_back(static_cast<uint32_t>(id));
      } else {
        for (uint32_t k = 0; k < isl.contactCount; ++k) {
          largeIslandContacts_.push_back(islandContactOrder_[isl.contactBegin + k]);
        }
      }
    }

    stats.colorsUsed = 0;
    stats.largestColorBucket = 0;
    stats.fallbackContacts = 0;

    // Cronometro das sub-fases do hibrido (so medicao).
    auto hMark = std::chrono::steady_clock::now();
    auto hLap = [&hMark](float& acc) {
      const auto now = std::chrono::steady_clock::now();
      acc += std::chrono::duration<float, std::milli>(now - hMark).count();
      hMark = now;
    };
    hLap(stats.hybridSetupMs);

    // 1) Ilhas independentes pequenas: 1 UNICA barreira paralela para TODAS as iteracoes (residente em L1!)
    if (!smallIslands_.empty()) {
      stats.colorsUsed = 1;
      stats.largestColorBucket = static_cast<int>(smallIslands_.size());
      const int iters = solverIterations;
      JobSystem::Get().ParallelFor(smallIslands_.size(), 16, [&](size_t b, size_t e) {
        for (size_t k = b; k < e; ++k) {
          const PhysicsIsland& isl = solverIslands_[smallIslands_[k]];
          const uint32_t cb = isl.contactBegin;
          const uint32_t ce = cb + isl.contactCount;
          for (int it = 0; it < iters; ++it) {
            for (uint32_t idx = cb; idx < ce; ++idx) {
              SolveSingleContactDense(contacts_[islandContactOrder_[idx]]);
            }
          }
        }
      });
    }

    hLap(stats.hybridSmallMs);

    // 2) Ilhas grandes (> 128 contatos): Graph Coloring + ContactSimdBatch4 AoSoA SSE2
    const bool hasLarge = !largeIslandContacts_.empty();
    if (hasLarge) {
      colorGraph_.BuildDenseSubset(contacts_, largeIslandContacts_, firstDynamicSlot_, solverCount);
      hLap(stats.hybridColorMs);
      stats.fallbackContacts = static_cast<int>(colorGraph_.buckets[ConstraintColorGraph::kMaxColors - 1].size());
      int largeColors = 0;
      for (const auto& bucket : colorGraph_.buckets) {
        if (bucket.empty()) continue;
        ++largeColors;
        stats.largestColorBucket = std::max(stats.largestColorBucket, static_cast<int>(bucket.size()));
      }
      stats.colorsUsed = std::max(stats.colorsUsed, largeColors);

      BuildSimdBatches();
      hLap(stats.hybridBatchMs);
      for (int it = 0; it < solverIterations; ++it) {
        SolveContactsColoredAoSoA();
      }
      hLap(stats.hybridAoSoAMs);
    }

    FlushSimdImpulsesAndBodies(rb, hasLarge);
    hLap(stats.hybridFlushMs);
  }

  // Union-Find denso sobre activeIndices_ (O(ativos + pares) em memoria e tempo, sem vetores O(N)).
  void UpdateIslandsAndSleepDense(std::vector<Rigidbody>& rb, size_t n, float dt) {
    const size_t activeCount = activeIndices_.size();
    if (activeCount == 0) {
      stats.islands = 0;
      return;
    }
    if (activeMapStamp_.size() < n) {
      entityToActive_.resize(n, 0);
      activeMapStamp_.resize(n, 0);
    }

    islandParent_.resize(activeCount);
    islandRank_.assign(activeCount, 0);
    islandAwake_.assign(activeCount, 0);
    islandSeen_.assign(activeCount, 0);
    islandKeep_.resize(activeCount);

    JobSystem::Get().ParallelFor(activeCount, 1024, [&](size_t b, size_t e) {
      for (size_t k = b; k < e; ++k) {
        const Entity ent = activeIndices_[k];
        entityToActive_[ent] = static_cast<uint32_t>(k);
        activeMapStamp_[ent] = frameStamp_;
        islandParent_[k] = static_cast<uint32_t>(k);

        Rigidbody& r = rb[ent];
        uint8_t keep = 0;
        if (r.IsDynamic() && !r.isSleeping) {
          const float thr2 = r.sleepThreshold * r.sleepThreshold;
          if (r.velocity.SqrMagnitude() < thr2 && r.angularVelocity.SqrMagnitude() < thr2) {
            r.sleepTimer += dt;
            keep = r.sleepTimer <= 0.5f ? 1 : 0;
          } else {
            r.sleepTimer = 0.f;
            keep = 1;
          }
        }
        islandKeep_[k] = keep;
      }
    });

    auto findRoot = [&](uint32_t x) noexcept {
      while (islandParent_[x] != x) {
        islandParent_[x] = islandParent_[islandParent_[x]];
        x = islandParent_[x];
      }
      return x;
    };
    auto unite = [&](uint32_t a, uint32_t b) noexcept {
      uint32_t ra = findRoot(a), rbRoot = findRoot(b);
      if (ra == rbRoot) return;
      if (islandRank_[ra] < islandRank_[rbRoot]) std::swap(ra, rbRoot);
      islandParent_[rbRoot] = ra;
      if (islandRank_[ra] == islandRank_[rbRoot]) ++islandRank_[ra];
    };

    for (const auto& kv : curPairs_) {
      if (kv.info.trigger) continue;
      const Entity a = kv.info.a, b = kv.info.b;
      if (rb[a].IsDynamic() && rb[b].IsDynamic() && activeMapStamp_[a] == frameStamp_ && activeMapStamp_[b] == frameStamp_) {
        unite(entityToActive_[a], entityToActive_[b]);
      }
    }

    int islandCount = 0;
    for (size_t k = 0; k < activeCount; ++k) {
      const Entity i = activeIndices_[k];
      if (!rb[i].IsDynamic()) continue;
      const uint32_t root = findRoot(static_cast<uint32_t>(k));
      if (islandKeep_[k]) islandAwake_[root] = 1;
      if (!islandSeen_[root]) {
        islandSeen_[root] = 1;
        ++islandCount;
      }
    }

    std::atomic<int> awakeTotal{0}, restingTotal{0};
    JobSystem::Get().ParallelFor(activeCount, 1024, [&](size_t b, size_t e) {
      int awake = 0, resting = 0;
      for (size_t k = b; k < e; ++k) {
        const Entity i = activeIndices_[k];
        Rigidbody& r = rb[i];
        if (!r.IsDynamic()) continue;
        uint32_t root = static_cast<uint32_t>(k);
        while (islandParent_[root] != root) root = islandParent_[root];
        if (islandAwake_[root]) {
          r.isSleeping = false;
          ++awake;
          // Acordado mas com timer de sono correndo = repouso antes de dormir (so observa, nao altera a fisica).
          if (r.sleepTimer > 0.f) ++resting;
        } else {
          r.isSleeping = true;
          r.velocity = r.angularVelocity = {};
        }
      }
      awakeTotal.fetch_add(awake, std::memory_order_relaxed);
      restingTotal.fetch_add(resting, std::memory_order_relaxed);
    });
    stats.awake += awakeTotal.load(std::memory_order_relaxed);
    stats.restingBodies = restingTotal.load(std::memory_order_relaxed);
    stats.islands = islandCount;
  }

  struct NarrowResult {
    Pt pts[8];
    uint8_t count = 0;
    uint8_t trig = 0;
  };

  struct PairEntry {
    uint64_t key = 0;
    PairInfo info;
  };

  struct WarmPoint {
    Vec3 p, n;
    float jn = 0.f, jt1 = 0.f, jt2 = 0.f;
  };

  struct WarmEntry {
    uint64_t key = 0;
    uint32_t first = 0;
    uint8_t count = 0;
  };

  enum RegFlags : uint8_t {
    kRegAwake = 1u << 0,
    kRegDirty = 1u << 1,
    kRegKin = 1u << 2,
    kRegLod = 1u << 3,
    kRegNewlyActive = 1u << 4,
  };
  struct BroadOverflowEntry {
    uint32_t chunk = 0;
    std::pair<Entity, Entity> pair{};
  };

  PhysicsBodyStorage solverStorage_;
  uint32_t firstDynamicSlot_ = 1;
  ConstraintColorGraph colorGraph_;
  std::vector<ContactSimdBatch4> colorBatches_[ConstraintColorGraph::kMaxColors - 1];

  PhysicsActivityRegistry activity_;
  std::vector<uint8_t> regMask_;
  std::vector<uint32_t> prepStamp_;
  uint32_t prepEpoch_ = 0;
  bool registryReady_ = false;

  std::vector<Entity> activeIndices_, prepList_, prepChanged_;
  std::vector<size_t> scanActOff_, scanPrepOff_, prepOff_, broadOff_, broadCount_;
  std::vector<uint8_t> prepChangedFlags_;
  std::vector<uint8_t> bodyFlags_, wasActive_;
  std::vector<uint64_t> shapeHashes_;
  uint32_t stepCounter_ = 0;
  int stepScale_ = 1;
  int slowHold_ = 0;
  size_t kinematicCount_ = 0;

  std::vector<uint32_t> solverSlot_, solverStamp_;
  std::vector<uint32_t> entityToActive_, activeMapStamp_;
  uint32_t frameStamp_ = 0;

  std::vector<Shape> cache_;
  std::vector<AABB> boxes_;
  std::vector<char> valid_;
  BVH4 staticBvh_, dynamicBvh_, kinematicBvh_;
  std::vector<Entity> staticEntities_, dynamicEntities_, kinematicEntities_;
  std::vector<Entity> staticChanged_, dynamicChanged_, kinematicChanged_;
  size_t bvhBodyCount_ = 0, dynRefitSteps_ = 0, kinRefitSteps_ = 0;
  bool staticBuilt_ = false;

  std::vector<std::pair<Entity, Entity>> broadLinear_;
  std::vector<BroadOverflowEntry> broadOverflow_;
  size_t broadChunkCap_ = 256;
  std::vector<std::pair<Entity, Entity>> pairs_;
  std::vector<NarrowResult> narrowResults_;
  std::vector<Contact> contacts_;
  std::vector<PairEntry> curPairs_, prevPairs_;
  std::vector<WarmEntry> warmCache_, nextWarmCache_;
  std::vector<WarmPoint> warmPts_, nextWarmPts_;
  std::vector<size_t> consPairs_, consContacts_;

  std::vector<uint32_t> islandParent_;
  std::vector<uint8_t> islandRank_, islandAwake_, islandSeen_, islandKeep_;

  std::vector<PhysicsIsland> solverIslands_;
  std::vector<uint32_t> solverIslParent_, solverIslId_, solverIslCursor_, contactIslId_, islandContactOrder_;
  std::vector<uint32_t> smallIslands_, largeIslandContacts_;
  std::vector<uint8_t> solverIslRank_;
  std::vector<Entity> lodFilteredActive_;
  uint32_t lodTick_ = 0;

  std::vector<Pose> prevPoses_;
  EventRingBuffer events_;
  std::string lastError_;
  float acc_ = 0.f;
  Vec3 collisionFocus_{0.f, 0.f, 0.f};
  bool hasCollisionFocus_ = false;
};

}  // namespace Newtoon
