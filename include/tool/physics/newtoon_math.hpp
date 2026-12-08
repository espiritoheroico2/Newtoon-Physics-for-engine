// Newtoon Physics (c) 2026 Joao Vitor Dias da Silva - MIT. Repositorio original: github.com/espiritoheroico2/Newtoon-Physics-for-engine
// Integrado ao ToolEngine com autorizacao do autor. Esta versao completa o esqueleto original (colisoes, solver, raycast, eventos).
//
// Matematica minima e compacta: Vec3 (12 B), Quat (16 B), Mat3 (36 B), SymMat3 (24 B).
// Sem padding oculto por vetor (economiza 25%+ de banda de cache); o SIMD opera verticalmente em blocos AoSoA (BVH4 / Solver).
#pragma once
#include <cmath>

#if defined(__SSE2__) || defined(_M_X64) || (defined(_M_IX86_FP) && _M_IX86_FP >= 2)
#define NEWTOON_SIMD_SSE2 1
#include <immintrin.h>
#endif

namespace Newtoon {

// Vetor 3D compacto em float (12 bytes exatos, alinhamento natural de 4 bytes).
struct Vec3 {
  float x = 0.f, y = 0.f, z = 0.f;

  bool IsFinite() const noexcept { return std::isfinite(x) && std::isfinite(y) && std::isfinite(z); }
  float Magnitude() const noexcept { return std::sqrt(x * x + y * y + z * z); }
  float SqrMagnitude() const noexcept { return x * x + y * y + z * z; }

  Vec3 operator+(const Vec3& o) const noexcept { return {x + o.x, y + o.y, z + o.z}; }
  Vec3 operator-(const Vec3& o) const noexcept { return {x - o.x, y - o.y, z - o.z}; }
  Vec3 operator-() const noexcept { return {-x, -y, -z}; }
  Vec3 operator*(float s) const noexcept { return {x * s, y * s, z * s}; }

  Vec3& operator+=(const Vec3& o) noexcept {
    x += o.x;
    y += o.y;
    z += o.z;
    return *this;
  }
  Vec3& operator-=(const Vec3& o) noexcept {
    x -= o.x;
    y -= o.y;
    z -= o.z;
    return *this;
  }
  Vec3& operator*=(float s) noexcept {
    x *= s;
    y *= s;
    z *= s;
    return *this;
  }
};

inline Vec3 operator*(float s, const Vec3& v) noexcept { return v * s; }
inline float Dot(const Vec3& a, const Vec3& b) noexcept { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline Vec3 Cross(const Vec3& a, const Vec3& b) noexcept {
  return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
inline Vec3 Lerp(const Vec3& a, const Vec3& b, float t) noexcept { return a + (b - a) * t; }
inline Vec3 Normalized(const Vec3& v) noexcept {
  const float m2 = v.SqrMagnitude();
  return m2 > 1e-24f ? v * (1.f / std::sqrt(m2)) : Vec3{0.f, 0.f, 0.f};
}
inline Vec3 Min(const Vec3& a, const Vec3& b) noexcept {
  return {a.x < b.x ? a.x : b.x, a.y < b.y ? a.y : b.y, a.z < b.z ? a.z : b.z};
}
inline Vec3 Max(const Vec3& a, const Vec3& b) noexcept {
  return {a.x > b.x ? a.x : b.x, a.y > b.y ? a.y : b.y, a.z > b.z ? a.z : b.z};
}
inline float At(const Vec3& v, int i) noexcept { return i == 0 ? v.x : (i == 1 ? v.y : v.z); }

// Vetor 2D em float: evita o 3o eixo (Z) para simulacoes 2D mais leves.
struct Vec2 {
  float x = 0.f, y = 0.f;
  bool IsFinite() const noexcept { return std::isfinite(x) && std::isfinite(y); }
  float Magnitude() const noexcept { return std::sqrt(x * x + y * y); }
  float SqrMagnitude() const noexcept { return x * x + y * y; }
  Vec2 operator+(const Vec2& o) const noexcept { return {x + o.x, y + o.y}; }
  Vec2 operator-(const Vec2& o) const noexcept { return {x - o.x, y - o.y}; }
  Vec2 operator-() const noexcept { return {-x, -y}; }
  Vec2 operator*(float s) const noexcept { return {x * s, y * s}; }
  Vec2& operator+=(const Vec2& o) noexcept {
    x += o.x;
    y += o.y;
    return *this;
  }
  Vec2& operator-=(const Vec2& o) noexcept {
    x -= o.x;
    y -= o.y;
    return *this;
  }
  Vec2& operator*=(float s) noexcept {
    x *= s;
    y *= s;
    return *this;
  }
};
inline Vec2 operator*(float s, const Vec2& v) noexcept { return v * s; }
inline float Dot(const Vec2& a, const Vec2& b) noexcept { return a.x * b.x + a.y * b.y; }
inline float Cross(const Vec2& a, const Vec2& b) noexcept { return a.x * b.y - a.y * b.x; }
inline Vec2 Cross(float s, const Vec2& v) noexcept { return {-s * v.y, s * v.x}; }
inline Vec2 Cross(const Vec2& v, float s) noexcept { return {s * v.y, -s * v.x}; }
inline Vec2 Perp(const Vec2& v) noexcept { return {-v.y, v.x}; }
inline Vec2 Normalized(const Vec2& v) noexcept {
  const float m = v.Magnitude();
  return m > 1e-12f ? v * (1.f / m) : Vec2{0.f, 0.f};
}
inline Vec2 Lerp(const Vec2& a, const Vec2& b, float t) noexcept { return a + (b - a) * t; }
inline Vec2 Min(const Vec2& a, const Vec2& b) noexcept { return {a.x < b.x ? a.x : b.x, a.y < b.y ? a.y : b.y}; }
inline Vec2 Max(const Vec2& a, const Vec2& b) noexcept { return {a.x > b.x ? a.x : b.x, a.y > b.y ? a.y : b.y}; }

// Rotacao 2D pre-calculada (cos, sin): evita chamar std::cos/std::sin repetidamente no solver/narrow-phase.
struct Rot2 {
  float c = 1.f, s = 0.f;
  static Rot2 FromAngle(float rad) noexcept { return {std::cos(rad), std::sin(rad)}; }
  float Angle() const noexcept { return std::atan2(s, c); }
  Vec2 Rotate(const Vec2& v) const noexcept { return {c * v.x - s * v.y, s * v.x + c * v.y}; }
  Vec2 InvRotate(const Vec2& v) const noexcept { return {c * v.x + s * v.y, -s * v.x + c * v.y}; }
  Rot2 operator*(const Rot2& o) const noexcept { return {c * o.c - s * o.s, s * o.c + c * o.s}; }
  static float LerpAngle(float a, float b, float t) noexcept {
    float diff = std::fmod(b - a, 6.28318530718f);
    if (diff > 3.14159265359f) diff -= 6.28318530718f;
    if (diff < -3.14159265359f) diff += 6.28318530718f;
    return a + diff * t;
  }
};

// Matriz 3x3 compacta (36 bytes, linhas). Usada para rotacoes de formas na narrow-phase.
struct Mat3 {
  Vec3 r[3] = {{1.f, 0.f, 0.f}, {0.f, 1.f, 0.f}, {0.f, 0.f, 1.f}};
  Vec3 operator*(const Vec3& v) const noexcept { return {Dot(r[0], v), Dot(r[1], v), Dot(r[2], v)}; }
  Vec3 Col(int c) const noexcept { return {At(r[0], c), At(r[1], c), At(r[2], c)}; }
  Mat3 Transposed() const noexcept {
    Mat3 m;
    for (int i = 0; i < 3; ++i) m.r[i] = Col(i);
    return m;
  }
};

// Matriz 3x3 simetrica compacta (6 floats = 24 bytes, metade dos 48 B antigos) para tensor de inercia inversa no mundo.
struct SymMat3 {
  float m00 = 0.f, m01 = 0.f, m02 = 0.f;
  float m11 = 0.f, m12 = 0.f, m22 = 0.f;

  Vec3 operator*(const Vec3& v) const noexcept {
    return {
        m00 * v.x + m01 * v.y + m02 * v.z,
        m01 * v.x + m11 * v.y + m12 * v.z,
        m02 * v.x + m12 * v.y + m22 * v.z,
    };
  }
};

// Quaternion (x, y, z, w) compacto (16 bytes, alinhamento 4 B para que Transform ocupe exatos 40 B sem buracos).
struct Quat {
  float x = 0.f, y = 0.f, z = 0.f, w = 1.f;

  bool IsFinite() const noexcept {
    return std::isfinite(x) && std::isfinite(y) && std::isfinite(z) && std::isfinite(w);
  }
  static Quat FromAxisAngle(Vec3 axis, float rad) noexcept {
    const Vec3 a = ::Newtoon::Normalized(axis);
    const float s = std::sin(rad * 0.5f);
    return {a.x * s, a.y * s, a.z * s, std::cos(rad * 0.5f)};
  }
  Quat operator*(const Quat& o) const noexcept {
    return {w * o.x + x * o.w + y * o.z - z * o.y, w * o.y - x * o.z + y * o.w + z * o.x,
            w * o.z + x * o.y - y * o.x + z * o.w, w * o.w - x * o.x - y * o.y - z * o.z};
  }
  Quat Normalized() const noexcept {
    const float m = std::sqrt(x * x + y * y + z * z + w * w);
    return m > 1e-12f ? Quat{x / m, y / m, z / m, w / m} : Quat{};
  }
  Mat3 ToMat3() const noexcept {
    const float xx = x * x, yy = y * y, zz = z * z, xy = x * y, xz = x * z, yz = y * z;
    const float wx = w * x, wy = w * y, wz = w * z;
    Mat3 m;
    m.r[0] = {1.f - 2.f * (yy + zz), 2.f * (xy - wz), 2.f * (xz + wy)};
    m.r[1] = {2.f * (xy + wz), 1.f - 2.f * (xx + zz), 2.f * (yz - wx)};
    m.r[2] = {2.f * (xz - wy), 2.f * (yz + wx), 1.f - 2.f * (xx + yy)};
    return m;
  }
  Vec3 Rotate(const Vec3& v) const noexcept { return ToMat3() * v; }
  static Quat Nlerp(const Quat& a, const Quat& b, float t) noexcept {
    const float dot = a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
    const float s = dot < 0.f ? -1.f : 1.f;
    return Quat{
        a.x + (b.x * s - a.x) * t,
        a.y + (b.y * s - a.y) * t,
        a.z + (b.z * s - a.z) * t,
        a.w + (b.w * s - a.w) * t,
    }
        .Normalized();
  }
  static Quat Slerp(const Quat& a, const Quat& b, float t) noexcept {
    float dot = a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
    float s = 1.f;
    if (dot < 0.f) {
      dot = -dot;
      s = -1.f;
    }
    if (dot > 0.9995f) return Nlerp(a, b, t);
    const float theta = std::acos(dot > 1.f ? 1.f : dot);
    const float sinTheta = std::sin(theta);
    const float w1 = std::sin((1.f - t) * theta) / sinTheta;
    const float w2 = std::sin(t * theta) / sinTheta * s;
    return {w1 * a.x + w2 * b.x, w1 * a.y + w2 * b.y, w1 * a.z + w2 * b.z, w1 * a.w + w2 * b.w};
  }
};

}  // namespace Newtoon
