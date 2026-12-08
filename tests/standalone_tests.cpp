// Testes independentes da engine: exercitam so a API publica da Newtoon.
// Cobrem o hook de paralelismo (cobertura exata de [0, n) com executor serial e com um executor que divide em blocos)
// e uma caixa caindo sobre o chao.
#include "tool/physics/newtoon.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <cstdio>
#include <vector>

namespace {

int gFailures = 0;
void Check(bool ok, const char* what) {
  if (!ok) { std::printf("FALHA: %s\n", what); ++gFailures; }
}

// Executor de teste: divide [0, n) em blocos de no maximo `maxBlock` itens, sequencialmente.
struct SplitState { size_t maxBlock; };
void SplitForBlocks(void* state, size_t n, size_t grain, void (*body)(void*, size_t, size_t), void* ctx) {
  const size_t block = std::max(grain, static_cast<SplitState*>(state)->maxBlock);
  for (size_t b = 0; b < n; b += block) body(ctx, b, std::min(n, b + block));
}
size_t NoWorkers(void*) { return 0; }

// Conta quantas vezes cada indice e visitado: tem de ser exatamente 1.
bool CoversExactlyOnce(size_t n, size_t grain) {
  std::vector<int> hits(n, 0);
  Newtoon::JobSystem::Get().ParallelFor(n, grain, [&](size_t b, size_t e) {
    for (size_t i = b; i < e; ++i) hits[i]++;
  });
  for (int h : hits) if (h != 1) return false;
  return true;
}

}  // namespace

int main() {
  // 1) Executor serial padrao: uma unica chamada cobrindo [0, n).
  Newtoon::SetParallelBackend({&Newtoon::detail::SerialForBlocks, &Newtoon::detail::SerialWorkers, nullptr});
  Check(Newtoon::JobSystem::Get().WorkerCount() == 0, "serial padrao nao tem workers");
  Check(CoversExactlyOnce(1000, 1), "serial cobre [0,n) uma vez");
  Check(CoversExactlyOnce(7, 64), "serial com grain maior que n cobre uma vez");

  // 2) Executor que divide em blocos: a cobertura continua exata.
  SplitState split{37};
  Newtoon::SetParallelBackend({&SplitForBlocks, &NoWorkers, &split});
  Check(CoversExactlyOnce(1000, 1), "executor dividido cobre [0,n) uma vez");
  Check(CoversExactlyOnce(100, 200), "executor dividido respeita grain");

  // 3) Grain zero e rejeitado.
  bool threw = false;
  try { Newtoon::JobSystem::Get().ParallelFor(10, 0, [](size_t, size_t) {}); }
  catch (const std::invalid_argument&) { threw = true; }
  Check(threw, "grain 0 lanca invalid_argument");

  // 4) Caixa caindo sobre o chao estatico, com o executor serial.
  Newtoon::SetParallelBackend({&Newtoon::detail::SerialForBlocks, &Newtoon::detail::SerialWorkers, nullptr});
  std::vector<Newtoon::Transform> tf(2);
  std::vector<Newtoon::Rigidbody> rb(2);
  std::vector<Newtoon::Collider> col(2);
  tf[0].position = {0.f, 0.f, 0.f};
  col[0].type = Newtoon::ShapeType::Box;
  col[0].extents = {50.f, 0.5f, 50.f};
  rb[0].SetMass(0.f);
  tf[1].position = {0.f, 5.f, 0.f};
  col[1].type = Newtoon::ShapeType::Box;
  col[1].extents = {0.5f, 0.5f, 0.5f};
  Newtoon::SetMassFromShape(rb[1], col[1], 1.f);
  Newtoon::PhysicsWorld world;
  for (int i = 0; i < 600; ++i) world.Simulate(tf, rb, col, 1.f / 60.f);
  Check(std::isfinite(tf[1].position.y), "posicao final finita");
  Check(tf[1].position.y > 0.f && tf[1].position.y < 2.f, "caixa repousa sobre o chao");

  // 5) Limite de passos por quadro (F5): quadro longo nao dispara rajada de passos e o alpha nao zera apos o corte.
  {
    auto mk = [](Newtoon::PhysicsWorld& w, std::vector<Newtoon::Transform>& t, std::vector<Newtoon::Rigidbody>& r,
                 std::vector<Newtoon::Collider>& c) {
      t.assign(1, {}); r.assign(1, {}); c.assign(1, {});
      c[0].type = Newtoon::ShapeType::Box; c[0].extents = {0.5f, 0.5f, 0.5f};
      Newtoon::SetMassFromShape(r[0], c[0], 1.f);
      w.maxStepsPerFrame = 3;
    };
    std::vector<Newtoon::Transform> t; std::vector<Newtoon::Rigidbody> r; std::vector<Newtoon::Collider> c;
    // (a) quadro de 55 ms: no maximo 3 passos
    Newtoon::PhysicsWorld wa; mk(wa, t, r, c);
    wa.Simulate(t, r, c, 0.055f);
    Check(wa.lastStepCount() <= 3 && wa.lastStepCount() == 3, "55 ms: 3 passos no maximo");
    // (b) alpha continua em [0,1] e o resto fracionario sobra (nao zera) apos atingir o limite
    Check(wa.Alpha() > 0.05f && wa.Alpha() <= 1.f, "alpha nao zera apos o corte por maxSteps");
    Newtoon::PhysicsWorld wb; mk(wb, t, r, c);
    wb.Simulate(t, r, c, 0.25f);  // 15 passos pedidos, so 3 rodam
    Check(wb.stats.hitStepLimit && wb.lastStepCount() == 3, "0.25 s: corta em 3 passos");
    Check(wb.Alpha() >= 0.f && wb.Alpha() <= 1.f, "alpha em [0,1] apos corte forte");
    // orcamento de tempo: 1e-6 ms estoura apos o primeiro passo e o alpha tambem sobrevive
    Newtoon::PhysicsWorld wc; mk(wc, t, r, c);
    wc.stepBudgetMs = 1e-6f;
    wc.Simulate(t, r, c, 0.055f);
    Check(wc.lastStepCount() == 1 && wc.stats.hitStepLimit, "orcamento de ms interrompe os passos");
    Check(wc.Alpha() >= 0.f && wc.Alpha() <= 1.f, "alpha em [0,1] apos corte por orcamento");
    // (c) quadro normal: exatamente 1 passo
    Newtoon::PhysicsWorld wd; mk(wd, t, r, c);
    wd.Simulate(t, r, c, wd.fixedDt);
    Check(wd.lastStepCount() == 1 && !wd.stats.hitStepLimit, "quadro normal: 1 passo");
  }

  std::printf("%s (%d falha(s))\n", gFailures ? "FALHOU" : "OK", gFailures);
  return gFailures ? 1 : 0;
}
