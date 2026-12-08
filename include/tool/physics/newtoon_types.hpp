// Newtoon Physics - tipos, materiais, handles geracionais, armazenamento SoA/AoSoA e componentes.
// Convencao: "Entity" = indice nos arrays Transform/Rigidbody/Collider que voce passa para PhysicsWorld::Simulate.
#pragma once
#include "newtoon_math.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <type_traits>
#include <vector>

namespace Newtoon {

// Declaracoes antecipadas (definidas em newtoon_hull.hpp): o Collider so guarda ponteiros.
struct ConvexHull;
struct HullLodSet;

using Entity = uint32_t;
constexpr Entity kNoEntity = 0xFFFFFFFFu;

// Handle tipado com geracao para desacoplar referencias do ECS do armazenamento denso da fisica (WS-02 / WS-06).
struct PhysicsBodyHandle {
  uint32_t index = kNoEntity;
  uint32_t generation = 0;

  constexpr bool IsValid() const noexcept { return index != kNoEntity; }
  constexpr bool operator==(const PhysicsBodyHandle& o) const noexcept {
    return index == o.index && generation == o.generation;
  }
  constexpr bool operator!=(const PhysicsBodyHandle& o) const noexcept { return !(*this == o); }
};

// Forma do collider usada na deteccao de colisao.
enum class ShapeType : uint8_t { Box, Sphere, Cylinder, CustomConvex };

// Como combinar dois coeficientes de material (atrito ou quique) de corpos que colidem.
enum class CombineMode : uint8_t { Average, Minimum, Maximum, Multiply };

// Material fisico: atrito e quique (bounciness) e como combina-los com o outro material.
struct PhysicsMaterial {
  float friction = 0.5f;
  float bounciness = 0.0f;
  CombineMode frictionCombine = CombineMode::Average;
  CombineMode bounceCombine = CombineMode::Maximum;
};

// Combina dois valores a e b conforme o modo m (media, minimo, maximo ou produto).
inline float Combine(CombineMode m, float a, float b) noexcept {
  switch (m) {
    case CombineMode::Minimum: return a < b ? a : b;
    case CombineMode::Maximum: return a > b ? a : b;
    case CombineMode::Multiply: return a * b;
    default: return 0.5f * (a + b);
  }
}

// Fase do evento de colisao: inicio (Enter), continuacao (Stay) ou fim (Exit).
enum class CollisionType : uint8_t { Enter, Stay, Exit };

// Evento de colisao entre duas entidades, com ponto, normal e impacto do contato.
struct CollisionEvent {
  Entity entityA = kNoEntity, entityB = kNoEntity;
  Vec3 contactPoint, contactNormal;  // normal aponta de A para B
  float impactForce = 0.f;           // impulso normal total do contato (aprox.)
  CollisionType type = CollisionType::Enter;
  bool trigger = false;              // um dos colliders e gatilho (sem resposta fisica)
};

// Ring buffer de capacidade fixa para eventos de colisao (WS-05/4.1.F): push/clear O(1) sem erase/memmove,
// descartando os mais antigos em overflow e contabilizando dropped.
class EventRingBuffer {
 public:
  explicit EventRingBuffer(size_t cap = 20000) : cap_(cap > 0 ? cap : 1) {}

  void SetCapacity(size_t cap) {
    cap_ = cap > 0 ? cap : 1;
    Clear();
    std::vector<CollisionEvent>().swap(buf_);
  }

  // Retorna true se descartou o evento mais antigo por estouro de capacidade.
  bool Push(const CollisionEvent& ev) {
    if (buf_.size() < cap_) buf_.resize(cap_);
    bool dropped = false;
    if (count_ == cap_) {
      head_ = (head_ + 1) % cap_;
      ++dropped_;
      dropped = true;
    } else {
      ++count_;
    }
    buf_[tail_] = ev;
    tail_ = (tail_ + 1) % cap_;
    return dropped;
  }

  void Clear() noexcept { head_ = tail_ = count_ = 0; }
  size_t size() const noexcept { return count_; }
  bool empty() const noexcept { return count_ == 0; }
  size_t capacity() const noexcept { return cap_; }
  size_t dropped() const noexcept { return dropped_; }
  void ResetDropped() noexcept { dropped_ = 0; }
  size_t AllocatedBytes() const noexcept { return buf_.capacity() * sizeof(CollisionEvent); }

  const CollisionEvent& operator[](size_t i) const noexcept { return buf_[(head_ + i) % cap_]; }

  class Iterator {
   public:
    Iterator(const EventRingBuffer* r, size_t idx) noexcept : ring_(r), idx_(idx) {}
    const CollisionEvent& operator*() const noexcept { return (*ring_)[idx_]; }
    Iterator& operator++() noexcept {
      ++idx_;
      return *this;
    }
    bool operator!=(const Iterator& o) const noexcept { return idx_ != o.idx_; }

   private:
    const EventRingBuffer* ring_;
    size_t idx_;
  };

  Iterator begin() const noexcept { return Iterator(this, 0); }
  Iterator end() const noexcept { return Iterator(this, count_); }

 private:
  std::vector<CollisionEvent> buf_;
  size_t cap_ = 20000;
  size_t head_ = 0, tail_ = 0, count_ = 0;
  size_t dropped_ = 0;
};

// Registro explicito de atividade e mutacoes (WS-03): elimina varreduras O(N) em cenas com centenas de milhares de estaticos.
struct PhysicsActivityRegistry {
  std::vector<Entity> awakeBodies;
  std::vector<Entity> dirtyBodies;
  std::vector<Entity> movingKinematics;
  std::vector<Entity> newlyActivated;
  std::vector<Entity> lodBodies;

  void Clear() noexcept {
    awakeBodies.clear();
    dirtyBodies.clear();
    movingKinematics.clear();
    newlyActivated.clear();
    lodBodies.clear();
  }

  size_t AllocatedBytes() const noexcept {
    return (awakeBodies.capacity() + dirtyBodies.capacity() + movingKinematics.capacity() + newlyActivated.capacity() +
            lodBodies.capacity()) *
           sizeof(Entity);
  }
};

// Resultado de um raycast: se acertou, onde, a normal, a distancia e a entidade atingida.
struct RaycastHit {
  bool hit = false;
  Vec3 point, normal;
  float distance = 0.f;
  Entity entity = kNoEntity;
  int triangleIndex = -1;  // indice do triangulo (reservado para malha estatica; -1 nas formas convexas)
};

// Como a consulta (raycast) trata colliders gatilho (como o QueryTriggerInteraction do Unity).
enum class QueryTriggerInteraction : uint8_t { Collide, Ignore, UseGlobal };

// Filtro de consultas espaciais (Raycast/RaycastAll).
struct RaycastFilter {
  uint32_t layerMask = 0xFFFFFFFFu;
  Entity ignore = kNoEntity;
  QueryTriggerInteraction triggers = QueryTriggerInteraction::UseGlobal;
  bool ignoreBackface = false;
};

// Transformacao espacial compacta (40 bytes exatos: 12 + 16 + 12).
struct Transform {
  Vec3 position{0.f, 0.f, 0.f};
  Quat rotation{0.f, 0.f, 0.f, 1.f};
  Vec3 scale{1.f, 1.f, 1.f};
};

// Corpo rigido compactado (120 bytes exatos vs. 192 B anteriores: -37.5% de pegada por corpo).
struct Rigidbody {
  float mass = 1.f;
  float inverseMass = 1.f;
  Vec3 velocity{0.f, 0.f, 0.f};
  Vec3 angularVelocity{0.f, 0.f, 0.f};
  Vec3 forceAccumulator{0.f, 0.f, 0.f};
  Vec3 torqueAccumulator{0.f, 0.f, 0.f};
  Vec3 inverseInertiaLocal{1.f, 1.f, 1.f};

  float linearDamping = 0.02f;
  float angularDamping = 0.05f;
  float gravityScale = 1.f;
  Vec3 gravity{0.f, -9.81f, 0.f};

  float sleepThreshold = 0.05f;
  float sleepTimer = 0.f;
  Vec3 groundNormal{0.f, 1.f, 0.f};

  bool isKinematic = false;
  bool useGravity = true;
  bool overrideGravity = false;
  bool freezeRotation = false;
  bool useCCD = false;
  bool isSleeping = false;
  bool grounded = false;

  bool IsStatic() const noexcept { return !isKinematic && inverseMass <= 0.f; }
  bool IsDynamic() const noexcept { return !isKinematic && inverseMass > 0.f; }

  void SetMass(float m) noexcept {
    // Massa NaN, infinita ou <= 0 vira corpo estatico (massa 0): `m <= 0` sozinho deixava NaN/inf passarem e
    // envenenavam inverseMass e a inercia (Q-035, teste Physics.MassDegenerate).
    if (!(m > 0.f) || !std::isfinite(m)) m = 0.f;
    mass = m;
    if (m <= 0.f || isKinematic) {
      inverseMass = 0.f;
    } else {
      inverseMass = 1.f / m;
    }
  }

  void WakeUp() noexcept {
    isSleeping = false;
    sleepTimer = 0.f;
  }

  void AddForce(const Vec3& f) noexcept {
    if (!IsDynamic() || !f.IsFinite()) return;
    forceAccumulator += f;
    WakeUp();
  }

  void AddTorque(const Vec3& t) noexcept {
    if (!IsDynamic() || !t.IsFinite()) return;
    torqueAccumulator += t;
    WakeUp();
  }

  void AddImpulse(const Vec3& j) noexcept {
    if (!IsDynamic() || !j.IsFinite()) return;
    velocity += j * inverseMass;
    WakeUp();
  }
};

// Forma de colisao compactada (88 bytes vs. 112 B anteriores, incluindo flag `enabled` para desativacao sem corromper Morton codes).
struct Collider {
  void* customMesh = nullptr;
  const ConvexHull* hull = nullptr;
  const HullLodSet* hullLods = nullptr;
  Vec3 extents{0.5f, 0.5f, 0.5f};
  Vec3 offset{0.f, 0.f, 0.f};
  Vec3 hullScale{1.f, 1.f, 1.f};
  float radius = 0.5f;
  float height = 1.f;
  float halfHeight = -1.f;
  uint32_t layer = 0;
  uint16_t materialId = 0;
  ShapeType type = ShapeType::Box;
  bool isTrigger = false;
  bool enabled = true;  // false = desativado na simulacao/BVH sem teletransportar para longe (preserva precisao espacial)
};

// Dados frios separados do caminho quente do solver/integracao (WS-02).
struct PhysicsBodyColdData {
  Vec3 forceAccumulator{0.f, 0.f, 0.f};
  Vec3 torqueAccumulator{0.f, 0.f, 0.f};
  Vec3 gravity{0.f, -9.81f, 0.f};
  Vec3 groundNormal{0.f, 1.f, 0.f};
  float linearDamping = 0.02f;
  float angularDamping = 0.05f;
  float gravityScale = 1.f;
  float sleepThreshold = 0.05f;
  float sleepTimer = 0.f;
  uint16_t materialId = 0;
};

// Flags compactas de 1 byte por corpo para evitar leitura de estruturas grandes em varreduras.
enum BodyStateFlags : uint8_t {
  kBodyDynamic = 1u << 0,
  kBodyKinematic = 1u << 1,
  kBodySleeping = 1u << 2,
  kBodyEnabled = 1u << 3,
  kBodyHasLod = 1u << 4,
};

// Armazenamento SoA orientado a dados para os caminhos quentes da fisica (WS-02).
// No solver, indexa densamente apenas os corpos participantes do passo (slot 0 = corpo fixo imutavel).
struct PhysicsBodyStorage {
  std::vector<Vec3> position;
  std::vector<Quat> rotation;
  std::vector<Vec3> linearVelocity;
  std::vector<Vec3> angularVelocity;
  std::vector<float> inverseMass;
  std::vector<Vec3> inverseInertia;
  std::vector<SymMat3> inverseInertiaWorld;
  std::vector<uint32_t> flags;
  std::vector<uint32_t> entityIndex;
  std::vector<PhysicsBodyColdData> coldData;

  void ClearSolverHot() noexcept {
    linearVelocity.clear();
    angularVelocity.clear();
    inverseMass.clear();
    inverseInertiaWorld.clear();
    entityIndex.clear();
  }

  void ReserveSolverHot(size_t cap) {
    linearVelocity.reserve(cap);
    angularVelocity.reserve(cap);
    inverseMass.reserve(cap);
    inverseInertiaWorld.reserve(cap);
    entityIndex.reserve(cap);
  }

  size_t AllocatedBytes() const noexcept {
    return position.capacity() * sizeof(Vec3) + rotation.capacity() * sizeof(Quat) +
           linearVelocity.capacity() * sizeof(Vec3) + angularVelocity.capacity() * sizeof(Vec3) +
           inverseMass.capacity() * sizeof(float) + inverseInertia.capacity() * sizeof(Vec3) +
           inverseInertiaWorld.capacity() * sizeof(SymMat3) + flags.capacity() * sizeof(uint32_t) +
           entityIndex.capacity() * sizeof(uint32_t) + coldData.capacity() * sizeof(PhysicsBodyColdData);
  }
};

// Bloco AoSoA de 4 contatos alinhado a 16 bytes para resolucao vetorial direta em SSE2 (WS-02).
// Pre-armazena normais, tangentes e jacobianos angulares ponderados (invI * (r x dir)), eliminando gather escalar,
// produtos vetoriais e multiplicacoes matriz-vetor dentro das iteracoes do solver.
struct alignas(16) ContactSimdBatch4 {
  alignas(16) float nx[4]{}, ny[4]{}, nz[4]{};
  float t1x[4]{}, t1y[4]{}, t1z[4]{};
  float t2x[4]{}, t2y[4]{}, t2z[4]{};

  float jwaNx[4]{}, jwaNy[4]{}, jwaNz[4]{};
  float jwbNx[4]{}, jwbNy[4]{}, jwbNz[4]{};
  float jwaT1x[4]{}, jwaT1y[4]{}, jwaT1z[4]{};
  float jwbT1x[4]{}, jwbT1y[4]{}, jwbT1z[4]{};
  float jwaT2x[4]{}, jwaT2y[4]{}, jwaT2z[4]{};
  float jwbT2x[4]{}, jwbT2y[4]{}, jwbT2z[4]{};

  float wwaNx[4]{}, wwaNy[4]{}, wwaNz[4]{};
  float wwbNx[4]{}, wwbNy[4]{}, wwbNz[4]{};
  float wwaT1x[4]{}, wwaT1y[4]{}, wwaT1z[4]{};
  float wwbT1x[4]{}, wwbT1y[4]{}, wwbT1z[4]{};
  float wwaT2x[4]{}, wwaT2y[4]{}, wwaT2z[4]{};
  float wwbT2x[4]{}, wwbT2y[4]{}, wwbT2z[4]{};

  float invMassA[4]{}, invMassB[4]{};
  float normalMass[4]{}, tangentMass1[4]{}, tangentMass2[4]{};
  float bias[4]{}, softScale[4]{}, mu[4]{};
  float jn[4]{}, jt1[4]{}, jt2[4]{};

  uint32_t bodyA[4]{};
  uint32_t bodyB[4]{};
  uint32_t contactIdx[4]{};
  uint8_t laneCount = 0;
  uint8_t _pad[15]{};
};

// Calcula massa/inercia a partir da forma (caixa, cilindro ou esfera solidas).
inline void SetMassFromShape(Rigidbody& rb, const Collider& c, float mass) noexcept {
  rb.SetMass(mass);
  mass = rb.mass;   // ja saneada (NaN/inf/<=0 -> 0)
  if (mass <= 0.f) {
    rb.inverseInertiaLocal = {0.f, 0.f, 0.f};
    return;
  }
  // Dimensao minima 1e-4; `x > m ? x : m` (e nao std::max) para que NaN tambem caia no minimo.
  const auto dim = [](float x) { return x > 1e-4f ? x : 1e-4f; };
  // Inverso finito: momento que sofreu underflow (massa minuscula * raio minimo) nao vira +inf.
  const auto inv = [](float i) { return i > 1e-30f ? 1.f / i : 1e30f; };
  if (c.type == ShapeType::Sphere) {
    const float r = dim(c.radius);
    const float i = inv(0.4f * mass * r * r);
    rb.inverseInertiaLocal = {i, i, i};
    return;
  }
  if (c.type == ShapeType::Cylinder) {
    const float r = dim(c.radius);
    const float h = 2.f * dim(c.halfHeight >= 0.f ? c.halfHeight : c.extents.y);
    const float iy = 0.5f * mass * r * r;
    const float ixz = mass * (3.f * r * r + h * h) / 12.f;
    rb.inverseInertiaLocal = {inv(ixz), inv(iy), inv(ixz)};
    return;
  }
  const Vec3 e = {dim(c.extents.x), dim(c.extents.y), dim(c.extents.z)};
  const float k = mass / 3.f;
  rb.inverseInertiaLocal = {inv(k * (e.y * e.y + e.z * e.z)), inv(k * (e.x * e.x + e.z * e.z)),
                            inv(k * (e.x * e.x + e.y * e.y))};
}

enum class JointType : uint8_t { Fixed, Hinge, BallAndSocket };
struct Joint {
  JointType type = JointType::Fixed;
  Entity bodyA = kNoEntity, bodyB = kNoEntity;
  Vec3 anchorPointA, anchorPointB, hingeAxis;
};

struct WheelCollider {
  float radius = 0.3f, suspensionRestLength = 0.5f, springStiffness = 30000.f, springDamper = 3000.f;
  bool isGrounded = false;
  float currentSuspensionLength = 0.f;
};

// Caixa alinhada aos eixos compacta (24 bytes exatos vs. 32 B anteriores).
struct AABB {
  Vec3 min, max;
};

// Niveis de Simulation LOD por distancia/ilha (WS-05/4.1.E) com preservacao integral de estado e velocidades.
enum class SimulationLod : uint8_t { Full = 0, Reduced = 1, Proxy = 2, Dormant = 3 };

struct SimulationLodConfig {
  bool enabled = false;
  Vec3 focus{0.f, 0.f, 0.f};
  float fullRadius = 50.f;
  float reducedRadius = 120.f;
  float proxyRadius = 250.f;
  uint32_t reducedDivisor = 2;
  uint32_t proxyDivisor = 4;
};

// Ilha de simulacao (WS-05/4.1.D): fatias [begin, begin+count) em buffers lineares compartilhados (zero std::vector por ilha).
struct PhysicsIsland {
  uint32_t id = 0;
  uint32_t bodyBegin = 0;
  uint32_t bodyCount = 0;
  uint32_t contactBegin = 0;
  uint32_t contactCount = 0;
  AABB bounds{};
  uint8_t activityLevel = 0;
  bool awake = true;
  bool dirty = false;
};

}  // namespace Newtoon
