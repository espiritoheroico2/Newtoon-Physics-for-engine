# Newtoon Physics

Biblioteca de física 2D e 3D somente com cabeçalhos (C++17), sem dependência de engine, de API gráfica ou de bibliotecas externas. O paralelismo é injetado pelo usuário.

## Recursos

- **Corpos rígidos 3D e 2D:** caixas, esferas, cilindros e cascos convexos (`ConvexHull`, com cache e níveis de detalhe).
- **Detecção de colisão:** BVH de 4 filhos por nó (`BVH4`, com SSE2 e fallback escalar), consultas de área e raios com filtro (`RaycastFilter`).
- **Solver:** juntas, contatos com material (`PhysicsMaterial`), warm starting, ilhas e estado de repouso (sleep).
- **Solvers especializados:** XPBD para tecido e cabelo (`XPBDClothAndHairSolver`), ragdoll (`RagdollController`), veículos com rodas (`VehicleSolver`, `WheelCollider`), física esquelética (`SkeletalPhysicsSolver`) e ossos dinâmicos (`DynamicBone`).
- **Simulação por nível de detalhe:** `SimulationLodConfig` e `ColliderLodConfig` reduzem o custo de corpos distantes ou lentos.
- **Eventos:** `CollisionEvent` e `CollisionEvent2D` por fila circular (`EventRingBuffer`).
- **Paralelismo:** `JobSystem` com `ConstraintColorGraph` (coloração de restrições para o solver rodar em paralelo sem conflito de escrita). O executor é trocado com `SetParallelBackend`; sem executor instalado tudo roda em série e continua correto.

## Uso mínimo

```cpp
#include "tool/physics/newtoon.hpp"
using namespace Newtoon;

// Opcional: usar o pool de threads do seu programa (o contrato está em newtoon_jobs.hpp).
// SetParallelBackend({&MeuForBlocks, &MeusWorkers, meuEstado});

std::vector<Transform> tf(2);
std::vector<Rigidbody> rb(2);
std::vector<Collider> col(2);

tf[0].position = {0.f, 0.f, 0.f};          // chão estático
col[0].type = ShapeType::Box;
col[0].extents = {50.f, 0.5f, 50.f};
rb[0].SetMass(0.f);

tf[1].position = {0.f, 5.f, 0.f};          // caixa dinâmica
col[1].type = ShapeType::Box;
col[1].extents = {0.5f, 0.5f, 0.5f};
SetMassFromShape(rb[1], col[1], 1.f);

PhysicsWorld world;
for (int i = 0; i < 600; ++i) world.Simulate(tf, rb, col, 1.f / 60.f);
// tf[1].position.y agora está em repouso sobre o chão.
```

## Paralelismo

```cpp
struct ParallelBackend {
  void (*forBlocks)(void* state, size_t n, size_t grain, void (*body)(void*, size_t, size_t), void* ctx);
  size_t (*workers)(void* state);
  void* state;
};
Newtoon::SetParallelBackend({&MeuForBlocks, &MeusWorkers, meuEstado});
```

`forBlocks` executa `body(ctx, b, e)` em blocos disjuntos de `[0, n)`, com blocos de tamanho ao menos `grain`, e propaga exceções para quem chamou. A engine ToolEngine instala o próprio pool persistente (`engine/physics/src/newtoon_engine.cpp`).

## Imagens

A biblioteca não tem renderizador e não gera imagens. Para ver a física rodando, use o modo Play do editor da ToolEngine. Testes e benchmarks da engine ficam em `tests/` e `tests/physics_boxes_bench.cpp` do repositório principal.

## Build e testes

```
cmake -S third_party/Newtoon -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release
ctest --test-dir build --output-on-failure
```

`newtoon_standalone_tests` cobre a cobertura exata de `[0, n)` com executores serial e dividido, a rejeição de `grain = 0` e uma caixa caindo sobre o chão. Os testes de determinismo multi-thread, de pool e de regressão de física continuam na engine (`tool_physics_tests`, 65 testes).

## Estrutura

```
third_party/Newtoon/
├── CMakeLists.txt          # alvo INTERFACE Newtoon::Newtoon (C++17)
├── include/tool/physics/   # newtoon.hpp (cabeçalho único) e os módulos
└── tests/                  # testes independentes da engine
```

## Licença

Os cabeçalhos declaram licença MIT (© 2026 João Vitor Dias da Silva). Ainda falta um arquivo `LICENSE` nesta pasta.

Nota: ao atingir `maxStepsPerFrame` ou `stepBudgetMs`, `Simulate` descarta so os passos inteiros atrasados e mantem a fracao do acumulador (`Alpha()` nao zera). `lastStepCount()` informa os passos do ultimo quadro.
